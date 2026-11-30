#pragma once

#include "contested_pdlp.h"
#include "fpr_core.h"
#include "fpr_strategies.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "util/HighsInt.h"
#include "worker_base.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <vector>

class FjWorker;
class SolutionSink;
struct ExecutionContext;

// Per-worker default cap on consecutive stale-snapshot rounds before the
// worker must force a blocking `solve()` to refresh its view.  Stale
// rounds are cheap (no PDLP work, reuses the latest completed snapshot)
// but a worker that has done too many in a row risks living forever on
// a degenerate cached primal; this nudges it back to the lock at a
// bounded rate.  Issue #76.
//
// The cap is tunable per-worker via `compute_max_stale_rounds(nnz_lp)` —
// on small LPs each PDLP solve is fast so we don't want to stall many
// rounds (any one peer will refresh soon anyway); on large LPs the
// inverse holds because a blocking solve may take seconds.  Reviewer
// R3 flagged the old unconditional `4` as a tuning hole.
inline constexpr int kMaxStaleRoundsDefault = 4;
inline constexpr int kMaxStaleRoundsMin = 2;
inline constexpr int kMaxStaleRoundsMax = 16;

// Size threshold for scaling up the stale cap.  Tuned so a 10k-nnz LP
// (tiny) sticks with the default 4, a 1M-nnz LP (multi-second PDLP
// solve) scales to ~16 (= 4 + 12 extras at 83k each), and the
// `kMaxStaleRoundsMax = 16` ceiling caps anything bigger.  The exact
// ramp is less important than avoiding the one-size-fits-all 4.
// (R2-4 round-3 review: previous 250'000 reached only ~8 at 1M nnz,
// not the documented ~16.)
inline constexpr size_t kNnzPerExtraStaleRound = 83'000;

inline int compute_max_stale_rounds(size_t nnz_lp) {
    const int extra = static_cast<int>(nnz_lp / kNnzPerExtraStaleRound);
    const int cap = kMaxStaleRoundsDefault + extra;
    return std::clamp(cap, kMaxStaleRoundsMin, kMaxStaleRoundsMax);
}

// Compatibility alias for callers that don't have `nnz_lp_` in scope.
inline constexpr int kMaxStaleRounds = kMaxStaleRoundsDefault;

// FPR strategy assignment for Scylla workers.  Workers `0..kNumFprConfigs-1`
// receive `kFprConfigs[w]` (deterministic round-robin, guaranteeing each
// strategy is covered once when N >= kNumFprConfigs).  Additional workers
// receive a seed-driven pseudo-random choice so redundant workers do not
// cluster on the same strategy — still deterministic per (seed, worker_idx).
//
// Issue #121 collapsed value-strategy diversity across the four entries to
// a single choice: every one is now `ValStrategy::kLp` (pre-#121 they were
// badobj / loosedyn / loosedyn / loosedyn), because Algorithm 1.1 line 12
// (`x_hat = fix-and-propagate(x_bar)`) requires every chain's rounding to
// read the pump's PDLP iterate `x_bar`, which `ScyllaWorker::run_attempt`
// points `FprConfig::lp_ref` at, and only an LP-consuming value strategy
// reads `lp_ref`.  What remains diverse per chain: variable strategy
// (`kTypecl` / `kLocks` / `kLocks` / `kLR` — three distinct choices, kept
// from the pre-#121 assignment via the Scylla-specific `kStratLocksLp` /
// `kStratLRLp` combinations in fpr_strategies.h, since Table 3 has no
// kLocks-or-kLR-plus-kLp row), framework mode (kDfs / kDfs / kDive /
// kDfsrep), and each chain's own RNG stream, which still randomizes
// `val_lp_based`'s fractional rounding independently per chain.
inline constexpr auto kFprConfigs = std::to_array<NamedConfig>({
    {kStratLp, FrameworkMode::kDfs},
    {kStratLocksLp, FrameworkMode::kDfs},
    {kStratLocksLp, FrameworkMode::kDive},
    {kStratLRLp, FrameworkMode::kDfsrep},
});
inline constexpr int kNumFprConfigs = static_cast<int>(std::size(kFprConfigs));

// The objective cut as a row of the pump's rounding step (#415): `problem`'s
// rows plus `col_cost . x <= level` over the columns with a cost, the row
// `ContestedPdlp` appends to its LP, row-wise and column-wise, with the row's
// locks counted (a cost above zero is an uplock, one below a downlock, as for
// any row with only an upper bound) and its row-wise entries in the order
// `PropEngine::set_sorted_row` asks for.  The row is free here; a worker rounds on
// a copy of `view` whose `row_upper` is its own, the last entry at the round's
// level (`ScyllaWorker::round_x_bar`).  Built once per setup on the dispatching
// thread and read-only after.  `view` is for the rounding only: it names no
// model, points its rows and locks at `storage`, so this neither copies nor
// moves, and its columns at `problem`'s, which must outlive it.
struct ObjectiveCutRows {
    explicit ObjectiveCutRows(const ProblemView& problem);
    ObjectiveCutRows(const ObjectiveCutRows&) = delete;
    ObjectiveCutRows& operator=(const ObjectiveCutRows&) = delete;
    ObjectiveCutRows(ObjectiveCutRows&&) = delete;
    ObjectiveCutRows& operator=(ObjectiveCutRows&&) = delete;
    ~ObjectiveCutRows() = default;

    // Whether `view` was built over `problem`'s arrays: the same column
    // arrays and one row more.  It tells another view apart, not a model
    // re-presolved in place to the same sizes, which the caller rules out
    // by building the setup again.
    [[nodiscard]] bool built_over(const ProblemView& problem) const;

    // The rows, the matrix both ways and the locks; the column fields stay
    // empty.
    ProblemStorage storage;
    ProblemView view;
};

// One worker of the Scylla feasibility-pump heuristic (Mexi et al.
// 2023, Algorithm 1.1).  Each worker owns its per-worker state
// (warm-start, α_K decay, ε schedule, cycle history, modified-cost
// buffer, RNG) but shares a single `ContestedPdlp` instance with its
// peers.  The shared solver serializes PDLP runs via a mutex so at
// most one LP solve is in flight at a time; workers parallelize over
// `fpr_attempt` rounding, cycling detection, and objective updates.
//
// FPR rounding uses a single strategy per worker, assigned at
// construction time by `select_fpr_config(worker_idx, seed)`.
//
class ScyllaWorker {
public:
    // `problem` carries the dispatch's `isBinary` snapshot
    // (`ProblemView::binary`, issue #99) and `var_orders` holds one
    // precomputed variable order per `kFprConfigs` entry.  Both are built
    // on the dispatching thread and must outlive the worker: this constructor also runs on a task
    // thread when `scylla::run` rebuilds a retired worker, and computing a var order there would
    // read the live root domain and mutate the clique table under a concurrent `addIncumbent`.
    // `cuopt` is `mip_heuristic_scylla_cuopt_pump`, read by the caller.  The worker names no
    // solver (#411): everything it reads of the model during a step is `problem`'s, so it may
    // step on a thread that must not read `model_` or `mipdata`.  `cut_rows`
    // (#415), the setup's, built over `problem`, puts the objective cut in the
    // rounding step; null, the rounding never sees it.
    ScyllaWorker(bool cuopt, const ProblemView& problem, const ExecutionContext& exec,
                 ContestedPdlp& pdlp, SolutionSink& sink,
                 const std::vector<std::vector<HighsInt>>& var_orders, size_t total_budget,
                 size_t stale_budget, uint32_t seed, int worker_idx, int pdlp_sharers,
                 WorkerTrace trace, std::atomic<uint64_t>* improvement_gen = nullptr,
                 const ObjectiveCutRows* cut_rows = nullptr);
    ~ScyllaWorker();

    // A start point for the pump (#411), `ncol` long, in the view's bounds:
    // it stands in for the first fresh round's rounding, so the plain
    // relaxation is solved and the pump then advances with `x_hat = point`
    // against that solve's `x_bar`.  The point is not offered: it came from
    // a pool.  Call before the first `run_attempt`.
    void start_from(std::vector<double> point) { start_point_ = std::move(point); }

    // The pump's FJ (#323): this worker takes `retired`'s, model and all,
    // when `scylla::run` rebuilds its slot.  Both must share the problem,
    // exec and sink, as one slot's workers do.
    void take_fj(ScyllaWorker& retired);
    // Test hook (#323): drop the pump's FJ, so its next run builds one, as
    // every run did before #323.
    void drop_fj_for_test();

    // Run iterations until attempt_budget effort is consumed.  Sets
    // base_.finished when the worker cannot make further progress.
    AttemptResult run_attempt(size_t attempt_budget);

    [[nodiscard]] bool finished() const { return base_.finished; }
    [[nodiscard]] size_t total_effort() const { return base_.total_effort; }

    // Monotone charged effort for the `[HeurSol]` trace (#106): this
    // worker's own counter plus what the slot's retired occupants spent.
    // The counter is Scylla's *amortised* one — a PDLP solve enters it
    // divided by the worker count, exactly as it enters the staleness gate
    // this trace exists to calibrate — so a gap between two `effort_at`
    // values is directly comparable with `HeuristicBudget::stale`, which is
    // what a Scylla worker's gate is armed with.
    [[nodiscard]] size_t traced_effort() const { return trace_.at(base_.total_effort); }

    // Observability for issue #76: how many iterations used a fresh
    // solve (held the mutex) vs rounded against a stale snapshot.
    [[nodiscard]] uint64_t fresh_solves() const { return fresh_solves_; }
    [[nodiscard]] uint64_t stale_rounds() const { return stale_rounds_; }
    // The objective cut (#412): offers that improved the incumbent while
    // this worker's cut was finite, and the level its last round passed
    // (`+inf`: no cut).  Dispatching-thread-only, like the two above.
    [[nodiscard]] uint64_t cut_improvements() const { return cut_improvements_; }
    [[nodiscard]] double cut_level_for_test() const { return cut_level_; }
    // Test hook (#413): the level the pump's FJ runs under until the next
    // round reads it again.
    void set_cut_level_for_test(double level) { cut_level_ = level; }
    // Test hook (#415): one rounding of `x_bar`, under the level held.
    HeuristicResult round_for_test(const std::vector<double>& x_bar, size_t budget) {
        return round_x_bar(x_bar, budget);
    }
    // Test hook (#155): the cycling half of Algorithm 1.1 line 14 has to
    // see a *failed* rounding too -- Sect. 2.3's fix-and-propagate
    // "always produces an integer-feasible, but not necessarily
    // LP-feasible, solution", and line 13 is the only branch between the
    // rounding and lines 14-16.  A test on the modified cost alone cannot
    // tell the objective blend from the cycling record, so this exposes
    // the one the blend does not move.  Dispatching-thread-only, like the
    // two above.
    [[nodiscard]] size_t cycle_history_size_for_test() const { return cycle_history_.size(); }
    // The cuOpt projection's alpha and the fresh pump rounds so far (#290).
    [[nodiscard]] double cuopt_alpha_for_test() const { return cuopt_alpha_; }
    [[nodiscard]] int pump_rounds_for_test() const { return K_; }
    [[nodiscard]] size_t cuopt_warm_primal_size_for_test() const {
        return cuopt_warm_primal_.size();
    }
    // The cuOpt variant's cycle rings (#295).
    [[nodiscard]] size_t cuopt_assignments_size_for_test() const {
        return cuopt_assignments_.size();
    }
    [[nodiscard]] size_t cuopt_distances_size_for_test() const { return cuopt_distances_.size(); }
    void set_cuopt_alpha_for_test(double alpha) { cuopt_alpha_ = alpha; }

    // The cuOpt variant's cycle handling for one fresh round (#295, helpers
    // in `pump::cuopt`): unless the round's offer `improved` the incumbent,
    // record the distance from `x_bar` to the last rounding, run the two
    // detectors on `x_hat`; on a cycle run the FJ escape from it, then
    // perturb it if the cycle persists; then make it the next round's last
    // rounding.  Replaces Mexi's `cycle_history_` in the variant.  The
    // escape is bounded by `cap`, what is left of the attempt, plus FJ's
    // setup and one FJ step (`FjWorker::hold_to_budget`, #309).  Returns
    // the escape's effort, already charged to the worker's counters, and
    // whether it improved the incumbent.  Public so a test can drive it
    // with constructed points.
    AttemptResult handle_cuopt_cycles(std::vector<double>& x_hat, const std::vector<double>& x_bar,
                                      bool improved, size_t cap);

    // cuOpt's `test_fj_feasible` for a failed rounding `x_hat` whose round
    // (projection and rounding) cost `round_effort` (#298): adds
    // `kFailedRoundingFjRatio` of it to the FJ credit and, once the credit
    // reaches `kFjCallbackEffort`, runs FJ from `x_hat` on the credit (at
    // most `cap`); `x_hat` becomes the feasible point FJ found, if any.
    // Returns FJ's effort, already charged to the worker's counters.
    // Public so a test can drive it with constructed points.
    AttemptResult run_cuopt_failed_rounding_fj(std::vector<double>& x_hat, size_t round_effort,
                                               size_t cap);
    [[nodiscard]] size_t cuopt_fj_credit_for_test() const { return cuopt_fj_credit_; }

private:
    // Shared handling of a completed PDLP solve result used by both the
    // blocking (`must_force_fresh`) branch and the non-blocking
    // `try_solve_or_snapshot` fresh branch of `run_attempt`.  Moves from
    // `result.col_value` / `result.row_dual` into warm-start state and
    // updates `pdlp_stall_count_`.  Returns true when the worker must
    // break out of the run loop (error / infeasible / stall cap /
    // empty primal), false to continue with `iters_out` set and
    // `x_bar_ptr` pointing at `warm_start_col_value_`.  Kept on the
    // header so tests can call it independently if needed.
    bool absorb_fresh_solve(ContestedPdlp::SolveResult& result, HighsInt& iters_out,
                            const std::vector<double>*& x_bar_ptr);

    // Algorithm 1.1 line 12: fix-and-propagate `x_bar` with this chain's FPR
    // config, within `budget`, under the objective cut at `cut_level_` while
    // that is finite and the worker has `cut_rows`.  Charges nothing itself.
    HeuristicResult round_x_bar(const std::vector<double>& x_bar, size_t budget);

    // One fresh round of the cuOpt projection (#290): decay `cuopt_alpha_`,
    // rebuild the objective and aux row lowers around `x_hat`, the warm
    // primal from `x_hat` and `x_bar`, and the next tolerance from how
    // integral `x_bar` is.
    void advance_cuopt_projection(const std::vector<double>& x_hat,
                                  const std::vector<double>& x_bar);

    // The cuOpt variant's start of a new descent (cuOpt's `reset()`), on an
    // offer that improved the incumbent: alpha back to `kAlphaInit` and the
    // distance window cleared.
    void restart_cuopt_descent();

    // An offer that improved the incumbent: reset the staleness gate, bump
    // the improvement generation, restart the cuOpt descent, and count it
    // against the objective cut when one is in effect.
    void note_improvement();

    // One fresh solve's `iters` PDLP iterations, charged to `attempt` and
    // the worker's counters; returns the full cost.
    size_t charge_pdlp(HighsInt iters, AttemptResult& attempt);

    // The objective cut's level for the next solve (#412), in the LP's
    // costs (no offset): cuOpt's `best - max(|kCutRelativeMargin best|,
    // kCutAbsoluteMargin)` over the sink's best, `+inf` before an incumbent
    // or without the cut row.
    double objective_cut_level();

    // cuOpt's `run_fj_cycle_escape` (#297): FJ from `x_hat`, which becomes
    // the feasible point FJ found, if any; at most `cap` effort plus FJ's
    // setup and one FJ step.
    AttemptResult run_cuopt_fj_escape(std::vector<double>& x_hat, size_t cap);

    // FJ from `x_hat` for `budget`, charged to the worker; `x_hat` becomes
    // FJ's feasible point, if any, and an improvement restarts the descent.
    // Shared by the cycle escape, held to its budget
    // (`FjWorker::hold_to_budget`), and the failed-rounding FJ, which keeps
    // upstream's callback period so each run searches at least one.
    AttemptResult run_cuopt_fj(std::vector<double>& x_hat, size_t budget, bool hold_to_budget);

    // Must outlive the worker.
    const ProblemView& problem_;
    // The dispatch's deadline, one source of truth with the other three
    // heuristics (issue #114).  Polled through `past_deadline()` like
    // theirs: the pump loop used to want the *scalar* remaining time to
    // hand PDLP, and no longer does — `ContestedPdlp` reads that itself,
    // inside the lock, because a value computed out here is stale by the
    // length of any peer solve this worker blocks behind (issue #117).
    const ExecutionContext& exec_;
    ContestedPdlp& pdlp_;
    SolutionSink& sink_;

    HighsInt ncol_ = 0;
    HighsInt nrow_ = 0;
    double cost_scale_ = 1.0;
    size_t nnz_lp_ = 0;

    // Effort / staleness / finished bookkeeping.  Both budgets are set in
    // the constructor.  Since issue #111 `stale_budget` is the caller's
    // absolute, instance-scaled ceiling rather than `total_budget >> 2`;
    // Scylla takes the *dispatch-level* value (`HeuristicBudget::stale`)
    // where FJ and LocalMIP take their `worker_stale` share of it,
    // because the per-worker counters below are charged the PDLP cost
    // divided by the worker count.  Dividing the ceiling by N as well
    // would apply the same factor twice and retire a chain after a single
    // pump round.
    WorkerBudgetState base_;
    // Trace-only slot identity; see `WorkerTrace` in worker_base.h.
    const WorkerTrace trace_;

    // Number of concurrent ScyllaWorkers sharing this worker's PDLP: the
    // dispatch's worker count with the shared instance, 1 with one instance
    // per worker (`mip_heuristic_scylla_pdlp_per_worker`, #410).  Used to
    // amortize per-iteration effort so each worker charges its fair share of
    // the (serialized) PDLP work rather than the full cost.
    int pdlp_sharers_ = 1;

    int pdlp_stall_count_ = 0;

    // Stale-snapshot overlap bookkeeping (issue #76).  `stale_snapshot_`
    // keeps a `shared_ptr` to the most-recent Snapshot we rounded
    // against (purely for ownership / lifetime — the upstream may
    // replace its atomic slot underneath us at any time).
    // `last_seen_snapshot_gen_` is the *identity* token: we compare
    // generations, not shared_ptr addresses, because freed-and-recycled
    // heap slots can give two distinct Snapshots the same `.get()`
    // value, while monotonic generations cannot collide.  Generation 0
    // is the "have not seen any snapshot yet" sentinel; the first
    // published snapshot is generation 1 (see ContestedPdlp::Snapshot).
    // `consecutive_stale_rounds_` is reset whenever we manage a fresh
    // solve or observe a higher generation; when it hits
    // `max_stale_rounds_` we issue a blocking `solve()` on the next
    // iteration to guarantee forward progress.  The cap is sized at
    // construction from `nnz_lp_` (see `compute_max_stale_rounds`)
    // rather than the historical flat `kMaxStaleRounds = 4`, because
    // PDLP latency scales with LP size and flat-4 is too eager to
    // force-fresh on large MIPs (R3).
    std::shared_ptr<const ContestedPdlp::Snapshot> stale_snapshot_;
    uint64_t last_seen_snapshot_gen_ = 0;
    int consecutive_stale_rounds_ = 0;
    int max_stale_rounds_ = kMaxStaleRoundsDefault;
    // Counters exposed for tests / observability.
    uint64_t fresh_solves_ = 0;
    uint64_t stale_rounds_ = 0;
    double cut_level_ = kHighsInf;
    uint64_t cut_improvements_ = 0;
    // Whether the last round was a cheap stale skip (no new snapshot), after
    // which the cut level is not read again until a round is forced fresh.
    bool skipped_last_round_ = false;

    // The initialiser `pump::kEpsilonInit` lives in pump_common.h, which
    // this header deliberately does not include (cpp.md: minimise includes
    // in headers).  It is set in the constructor's init list instead.
    // NOLINTNEXTLINE(modernize-use-default-member-init)
    double epsilon_;
    double alpha_K_ = 1.0;
    int K_ = 0;

    // Per-worker state.
    std::vector<double> warm_start_col_value_;
    std::vector<double> warm_start_row_dual_;
    bool warm_start_valid_ = false;

    // The cuOpt projection (#290, `mip_heuristic_scylla_cuopt_pump`; the
    // helpers are `pump::cuopt`).  `cuopt_alpha_` stands in for `alpha_K_`
    // and `epsilon_` follows `pump::cuopt::lp_tolerance`; a solve takes
    // `cuopt_warm_primal_` (model and aux columns) instead of
    // `warm_start_col_value_`, which stays the `ncol_`-long `x_bar`, and
    // `aux_row_lower_` for the shared LP's aux rows.  The warm primal is
    // the last LP optimum after a solve and the rounding after a
    // projection; it is empty before the first solve, and
    // `aux_row_lower_` before the first projection.
    bool cuopt_ = false;
    double cuopt_alpha_ = 0.0;
    std::vector<double> cuopt_warm_primal_;
    std::vector<double> aux_row_lower_;
    // Its cycle state (#295): hashes of the last roundings, the last L1
    // distances, each a ring with its next write slot, and the rounding the
    // next projection is pulled toward (empty before the first rounding).
    std::vector<uint64_t> cuopt_assignments_;
    size_t cuopt_assignment_next_ = 0;
    std::vector<double> cuopt_distances_;
    size_t cuopt_distance_next_ = 0;
    std::vector<double> cuopt_last_rounding_;
    // Effort owed to FJ on failed roundings (#298), not yet spent.
    size_t cuopt_fj_credit_ = 0;
    // The FJ both of those run (#323), built by the first and reset by every
    // later one: FJ's model once per slot, not once per run.
    std::unique_ptr<FjWorker> fj_;

    // `start_from`'s point until the first fresh round takes it; else empty.
    std::vector<double> start_point_;

    // Mexi's cycle window; unused in the cuOpt variant.
    std::vector<std::vector<double>> cycle_history_;
    std::vector<double> modified_cost_;
    Rng rng_;

    // FPR strategy assignment (static, one per worker).
    int fpr_config_index_ = 0;
    // Points into the caller's dispatch-time table; never owned.
    const std::vector<HighsInt>* var_order_ = nullptr;

    // Persistent scratch reused across fpr_attempt calls inside run_attempt
    // to avoid per-iteration malloc/free churn on the DFS + WalkSAT path.
    FprScratch fpr_scratch_;

    // The rounding's view under the objective cut (#415): a copy of the
    // setup's `ObjectiveCutRows::view` with `row_upper` at `cut_row_upper_`,
    // whose last entry `round_x_bar` sets to the round's level.  The cached
    // propagation engine reads row bounds through that pointer, so the moved
    // entry reaches it; the one switch from `problem_`, when the level first
    // becomes finite, rebuilds the engine, and the level never goes back to
    // `+inf`.  Both empty without `cut_rows`.
    ProblemView cut_view_;
    std::vector<double> cut_row_upper_;

    // Cross-worker improvement broadcast.  When any worker bumps the
    // generation, peers reset their local staleness on the next loop
    // iteration — prevents workers from dying on `base_.stale_budget` while a
    // peer just improved.  Plumbed by every path that can run multiple
    // Scylla workers concurrently.  Null only in single-worker contexts
    // (LpFprWorker).
    std::atomic<uint64_t>* improvement_gen_ = nullptr;
    uint64_t last_seen_gen_ = 0;
};
