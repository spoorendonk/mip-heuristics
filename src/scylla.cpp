#include "scylla.h"

#include "contested_pdlp.h"
#include "fpr_var_order.h"
#include "HConfig.h"  // CUPDLP_GPU
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "highs_context.h"
#include "io/HighsIO.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "opportunistic_runner.h"
#include "scylla_worker.h"
#include "solution_sink.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace scylla {

namespace {

// Variable orders for every entry of `kFprConfigs`, computed on the
// dispatching thread before any parallel region.
//
// `ScyllaWorker`'s constructor used to compute its own, which was fine for
// the initial workers (built sequentially below) but not for the rebuild
// in `run_opportunistic_loop`'s callback: that runs on a task thread, so a
// rebuilt worker read the live root domain through `bucket_by_type` while
// a peer's accepted solution was propagating it (issue #99), and for the
// `kTypecl` strategies also read `HighsCliqueTable`'s own clique list,
// which `addIncumbent`'s `extractObjCliques` reallocates at the same time.  `fpr::run` has always
// precomputed for exactly this reason; Scylla now does too.
//
// Behaviour-identical: the per-config seed is `base_seed + config_index`,
// independent of the worker seed, so a worker rebuilt with a fresh seed
// computed the same order it now looks up.  It also drops N redundant
// computations of the same `kNumFprConfigs` orders at construction.
//
// Returns false when the wall-clock deadline passed part-way through,
// leaving `orders` incomplete and the dispatch with nothing to do — the
// same contract, and the same reasoning, as `fpr::precompute_var_orders`
// (issue #117).
bool precompute_config_var_orders(HighsMipSolver& mipsolver, const Deadline& deadline,
                                  std::vector<std::vector<HighsInt>>& orders) {
    orders.assign(kNumFprConfigs, {});
    const uint32_t base = heuristic_base_seed(mipsolver.options_mip_->random_seed);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        if (deadline.expired()) {
            return false;
        }
        Rng rng(base + static_cast<uint32_t>(i));
        // `nullptr` lp_ref here is deliberate, not a leftover: the order is
        // computed once, sequentially, before any worker exists, so it
        // cannot see a per-iteration `x_bar` without reintroducing the
        // #99 race this function exists to avoid. See the `cfg.lp_ref`
        // assignment in `ScyllaWorker::run_attempt` (issue #121) for the
        // full reasoning — value selection reads `x_bar`, variable order
        // does not.
        orders[i] = compute_var_order(mipsolver, kFprConfigs[i].strat.var_strategy, rng, nullptr);
    }
    return true;
}

// Emit the PDLP/FPR overlap metrics that issue #76 asks for as the
// acceptance signal.  Sum per-worker fresh / stale counters before
// the workers are destroyed so operators running with log_dev_level=3
// can see whether the stale-snapshot path actually kept peer workers
// busy during a held mutex.  `pdlps` is how many PDLP instances the
// workers ran on: 1 shared, or one each (#410).
void log_overlap_ratio(const HighsLogOptions& log_options,
                       const std::vector<std::unique_ptr<ScyllaWorker>>& workers,
                       std::uint64_t extra_fresh, std::uint64_t extra_stale, int pdlps) {
    std::uint64_t fresh = extra_fresh;
    std::uint64_t stale = extra_stale;
    for (const auto& w : workers) {
        if (!w) {
            continue;
        }
        fresh += w->fresh_solves();
        stale += w->stale_rounds();
    }
    const std::uint64_t total = fresh + stale;
    const double ratio = total == 0 ? 0.0 : static_cast<double>(stale) / static_cast<double>(total);
    // `kVerbose` matches the existing `[Sequential]` lines emitted from
    // `EffortLedger::book` (src/effort_ledger.cpp); operators setting
    // `log_dev_level=3` expect to see this alongside them.
    highsLogDev(log_options, HighsLogType::kVerbose,
                "[ScyllaOverlap] fresh=%llu stale=%llu ratio=%.3f pdlps=%d\n",
                static_cast<unsigned long long>(fresh), static_cast<unsigned long long>(stale),
                ratio, pdlps);
}

// The objective cut's record (#412), on the dispatching thread with every
// worker joined: one line per level each LP copy took, in order, then a
// summary.  `improvements` counts the offers that improved the incumbent
// while a worker's cut was finite (`extra_improvements` from retired
// workers); `infeasible_at` is the highest level a copy proved infeasible.
void log_objective_cut(const HighsLogOptions& log_options, const Setup& setup,
                       const std::vector<std::unique_ptr<ScyllaWorker>>& workers,
                       std::uint64_t extra_improvements) {
    if (!setup.objective_cut) {
        return;
    }
    size_t moves = 0;
    double infeasible_at = -kHighsInf;
    for (size_t i = 0; i < setup.pdlps.size(); ++i) {
        const ContestedPdlp& pdlp = *setup.pdlps[i];
        for (const double level : pdlp.cut_moves()) {
            highsLogDev(log_options, HighsLogType::kVerbose, "[ScyllaCut] pdlp=%zu level=%.10g\n",
                        i, level);
        }
        moves += pdlp.cut_moves().size();
        infeasible_at = std::max(infeasible_at, pdlp.cut_infeasible_at());
    }
    std::uint64_t improvements = extra_improvements;
    for (const auto& w : workers) {
        if (w) {
            improvements += w->cut_improvements();
        }
    }
    if (infeasible_at > -kHighsInf) {
        highsLogDev(log_options, HighsLogType::kVerbose,
                    "[ScyllaCut] moves=%zu improvements=%llu infeasible_at=%.10g\n", moves,
                    static_cast<unsigned long long>(improvements), infeasible_at);
    } else {
        highsLogDev(log_options, HighsLogType::kVerbose,
                    "[ScyllaCut] moves=%zu improvements=%llu infeasible_at=none\n", moves,
                    static_cast<unsigned long long>(improvements));
    }
}

// The PDLP iterations `effort` buys at `iters x nnz`, saturated at
// `HighsInt`'s range and floored at `kMinPdlpIterCap`.
HighsInt iter_cap_for(size_t effort, size_t nnz_lp) {
    if (nnz_lp == 0) {
        return kMinPdlpIterCap;
    }
    const size_t cap = std::min<size_t>(effort / nnz_lp, std::numeric_limits<HighsInt>::max());
    return std::max(static_cast<HighsInt>(cap), kMinPdlpIterCap);
}

HighsInt compute_pdlp_iter_cap(size_t max_effort, size_t nnz_lp) {
    return iter_cap_for(max_effort >> 2, nnz_lp);
}

}  // namespace

Setup::Setup() = default;
Setup::Setup(Setup&&) noexcept = default;
Setup& Setup::operator=(Setup&&) noexcept = default;
Setup::~Setup() = default;

std::expected<Setup, DispatchOutcome> build_setup(HighsMipSolver& mipsolver,
                                                  const ProblemView& problem,
                                                  const ExecutionContext& exec,
                                                  HighsInt pdlp_iter_cap, int num_pdlps) {
    Setup setup;
    setup.cuopt = mipsolver.options_mip_->mip_heuristic_scylla_cuopt_pump;
    setup.objective_cut = mipsolver.options_mip_->mip_heuristic_scylla_objective_cut;
    // Built here, on the dispatching thread, as the shared instance always
    // was: the LP copy reads `model_` and `mipdata`.  Each instance builds
    // its own copy, so the setup is N times the shared one's, uncharged as
    // effort like it.  `mip_heuristic_scylla_cuopt_pump` (#290): the
    // cuOpt-style projection, whose exact L1 distance needs the auxiliary
    // columns built with the copy.
    setup.pdlps.reserve(static_cast<size_t>(num_pdlps));
    for (int i = 0; i < num_pdlps; ++i) {
        // Each further copy is another unbounded, effort-independent setup,
        // so it is deadline-gated as the var orders below are (#117, #119).
        // The copies built so far are dropped rather than run shared: past
        // the deadline, the var orders' own gate abandons the dispatch next.
        if (i > 0 && exec.past_deadline()) {
            return std::unexpected(DispatchOutcome::abandoned());
        }
        setup.pdlps.push_back(std::make_unique<ContestedPdlp>(mipsolver, pdlp_iter_cap, setup.cuopt,
                                                              setup.objective_cut));
        // A plain zero, not an abandoned setup: an LP copy failed to build,
        // which is a Scylla-specific declination and not the clock cutting a
        // dispatch short.  Only the deadline bails report one (issue #119).
        if (!setup.pdlps.back()->initialized()) {
            return std::unexpected(DispatchOutcome{});
        }
    }

    // Sequential: `compute_var_order` reaches the clique table and the live
    // root domain, neither of which is safe from a worker thread (#99).
    //
    // Deadline-gated for the reason `fpr::run`'s is (issue #117): a Scylla
    // dispatch's setup is unbounded and effort-independent — building the
    // shared LP copy plus these five orders measured 20.7 s on `rail02`,
    // during which nothing in the dispatch was watching the clock.  The
    // pump loop below is where the deadline was already polled, and it
    // never got to run.
    //
    // Reported as an abandoned setup rather than a plain zero (issue
    // #119), for the reason `fpr::run`'s is: nothing downstream can
    // otherwise distinguish this from a dispatch that pumped and found
    // nothing.
    if (!precompute_config_var_orders(mipsolver, exec.deadline, setup.var_orders)) {
        return std::unexpected(DispatchOutcome::abandoned());
    }
    // One O(nnz) copy, shared read-only by every worker; every LP copy has
    // the cut row or none does.
    if (!setup.pdlps.empty() && setup.pdlps.front()->has_objective_cut()) {
        setup.cut_rows = std::make_unique<ObjectiveCutRows>(problem);
    }
    return setup;
}

HighsInt until_stopped_pdlp_iter_cap(size_t attempt_cap, size_t nnz) {
    return iter_cap_for(attempt_cap / 2, nnz);
}

HeuristicBudget until_stopped_rounding_budget(HeuristicBudget budget, size_t nnz_lp) {
    budget.attempt_cap =
        std::max(budget.attempt_cap, 2 * static_cast<size_t>(kMinPdlpIterCap) * nnz_lp);
    budget.worker_stale = std::max(budget.worker_stale, 2 * budget.attempt_cap);
    return budget;
}

size_t run_until_stopped(const Setup& setup, const ProblemView& problem,
                         const HeuristicBudget& budget, const ExecutionContext& exec, int worker,
                         const RestartSource& source, SolutionSink& sink) {
    if (problem.degenerate() || setup.pdlps.empty()) {
        return 0;
    }
    ContestedPdlp& pdlp = *setup.pdlps[static_cast<size_t>(worker) % setup.pdlps.size()];
    // The caller guarantees that `setup` and `problem` come from one model;
    // this catches only the mismatches that would index out of bounds: a
    // setup over another column count (say, one kept across a restart's
    // re-presolve), or one with too few var orders.  The cut rows borrow
    // the columns of the view they were built over, so they must be
    // `problem`'s own (#415).
    if (pdlp.num_col() != problem.ncol || std::cmp_less(setup.var_orders.size(), kNumFprConfigs) ||
        (setup.cut_rows != nullptr && !setup.cut_rows->built_over(problem))) {
        return 0;
    }
    struct SlotState {
        std::unique_ptr<ScyllaWorker> worker;
        WorkerTrace trace;
    };
    const auto build = [&](uint32_t seed, WorkerTrace trace) {
        return std::make_unique<ScyllaWorker>(setup.cuopt, problem, exec, pdlp, sink,
                                              setup.var_orders, budget.per_worker,
                                              budget.worker_stale, seed, worker,
                                              /*pdlp_sharers=*/1, trace,
                                              /*improvement_gen=*/nullptr, setup.cut_rows.get());
    };
    return run_on_caller_thread(
        exec, budget, worker,
        [&](int worker_idx, Rng& rng) -> SlotState {
            SlotState state{build(static_cast<uint32_t>(rng()), WorkerTrace{worker_idx, 0}),
                            WorkerTrace{worker_idx, 0}};
            std::vector<double> start;
            if (take_restart(source, rng, start, problem)) {
                state.worker->start_from(std::move(start));
            }
            return state;
        },
        [&](SlotState& state, Rng& rng, size_t run_cap) -> AttemptResult {
            const auto rebuild = [&] {
                state.trace.effort_base = state.worker->traced_effort();
                auto fresh = build(static_cast<uint32_t>(rng()), state.trace);
                fresh->take_fj(*state.worker);
                // As FJ's rebuild: the policy's point (`kHybrid` perturbs the
                // source's), and the source's own only under `kDefault`, so a
                // source that just declined is not asked twice.
                std::vector<double> start;
                if (rebuild_restart_point(budget.restart, source, sink, rng, start, problem) ||
                    (budget.restart == RestartPoint::kDefault &&
                     take_restart(source, rng, start, problem))) {
                    fresh->start_from(std::move(start));
                }
                state.worker = std::move(fresh);
            };
            // Spending `per_worker` is a rebuild, as a stall is: a worker
            // past its budget runs no round and would not retire by itself.
            if ((exec.restart_now && exec.restart_now()) ||
                state.worker->total_effort() >= budget.per_worker) {
                rebuild();
            }
            AttemptResult attempt = attempt_with_rebuild(state.worker, run_cap, rebuild);
            // As in the chain: a live chain whose attempt charged nothing
            // reports a nominal unit, so the slot does not retire on it.
            if (attempt.effort == 0 && !state.worker->finished()) {
                attempt.effort = 1;
            }
            return attempt;
        });
}

DispatchOutcome run(HighsMipSolver& mipsolver, const ProblemView& problem,
                    const HeuristicBudget& budget, ExecutionContext& exec, SolutionSink& sink) {
    if (problem.degenerate() || budget.disabled()) {
        return {};
    }

    const int n = static_cast<int>(exec.num_workers);
    // `mip_heuristic_scylla_pdlp_per_worker` (#410): one PDLP per worker, so
    // no worker waits on the mutex or rounds a peer's snapshot.  CPU PDLP
    // builds only: cuPDLP-C's CPU path is single-threaded and keeps no
    // global state, so its instances run side by side, while several GPU
    // instances would contend for the one device the FJ race may hold (#311).
#ifdef CUPDLP_GPU
    const int num_pdlps = 1;
#else
    const int num_pdlps = mipsolver.options_mip_->mip_heuristic_scylla_pdlp_per_worker ? n : 1;
#endif
    // Each worker's effort split: how many workers share its instance.
    const int pdlp_sharers = num_pdlps == 1 ? n : 1;
    // Each instance's cap is sized from its share of the budget.  A solve
    // is not stopped mid-way by the attempt's budget, so with N instances
    // solving at once, a whole-budget cap (a quarter of the total per solve)
    // could overshoot the dispatch N/4 times, and one capped solve would
    // cross the stall ceiling on its own.  With one instance this is the
    // shared cap, unchanged.  `compute_pdlp_iter_cap`'s floor of 100
    // iterations still wins over a small share: at effort 1 and 16 workers
    // the share is 16 iterations, so N capped solves at once can spend about
    // 1.6x the dispatch's budget.  The floor is kept so every solve can
    // still move the iterate, as the shared cap's floor is.
    const HighsInt pdlp_iter_cap =
        compute_pdlp_iter_cap(budget.total / static_cast<size_t>(num_pdlps), problem.nnz);
    auto built = build_setup(mipsolver, problem, exec, pdlp_iter_cap, num_pdlps);
    if (!built) {
        return built.error();
    }
    const Setup& setup = *built;
    const auto& var_orders = setup.var_orders;
    const auto pdlp_of = [&](int worker_idx) -> ContestedPdlp& {
        return *setup.pdlps[num_pdlps == 1 ? 0 : static_cast<size_t>(worker_idx)];
    };

    std::atomic<uint64_t> improvement_gen{0};

    // Pre-construct workers outside the parallel region so MakeState
    // can hand them back by index without racing on std::make_unique.
    std::vector<std::unique_ptr<ScyllaWorker>> workers;
    workers.reserve(exec.num_workers);
    for (int w = 0; w < n; ++w) {
        uint32_t seed = exec.worker_seed(w);
        // `budget.stale`, not `budget.worker_stale`: with the shared PDLP a
        // Scylla worker's own counter is charged the amortised (÷N) PDLP
        // cost, which is where its share of the pool is already taken
        // (issue #111).  With a PDLP per worker (#410) the counter is
        // charged in full and the ceiling stays the dispatch's: a recorded
        // reading, since #111 only priced the shared instance.  A worker
        // then retires after the dispatch's patience in unproductive PDLP
        // effort of its own, where dividing the ceiling by N as well would
        // retire a chain after about one pump round.
        workers.push_back(std::make_unique<ScyllaWorker>(
            setup.cuopt, problem, exec, pdlp_of(w), sink, var_orders, budget.total, budget.stale,
            seed, w, pdlp_sharers, WorkerTrace{w, 0}, &improvement_gen, setup.cut_rows.get()));
    }

    struct ScyllaOppState {
        int worker_idx;
        // Trace-only slot identity, carried across rebuilds (#106).
        WorkerTrace trace;
    };

    // Retired-worker counters so `log_overlap_ratio` can include the
    // contributions of workers that finished and were replaced mid-run
    // — flagged by R3 in the round-2 review.  `std::atomic` because
    // workers are rebuilt from the runner's worker-pinned callback,
    // which may run on different task threads.
    std::atomic<std::uint64_t> retired_fresh{0};
    std::atomic<std::uint64_t> retired_stale{0};
    std::atomic<std::uint64_t> retired_cut_improvements{0};

    const DispatchOutcome outcome = run_opportunistic_loop(
        exec, budget,
        [](int worker_idx, Rng& /*rng*/) -> ScyllaOppState {
            return ScyllaOppState{worker_idx, WorkerTrace{worker_idx, 0}};
        },
        [&](ScyllaOppState& state, Rng& rng, size_t run_cap) -> AttemptResult {
            auto& worker = workers[state.worker_idx];
            auto attempt = attempt_with_rebuild(worker, run_cap, [&]() {
                // Harvest the retired worker's overlap counters before
                // the rebuild drops its destructor on the floor.
                retired_fresh.fetch_add(worker->fresh_solves(), std::memory_order_relaxed);
                retired_stale.fetch_add(worker->stale_rounds(), std::memory_order_relaxed);
                retired_cut_improvements.fetch_add(worker->cut_improvements(),
                                                   std::memory_order_relaxed);
                // Same harvest for the trace: the outgoing worker's charge
                // becomes the replacement's `effort_base`, so this slot's
                // `[HeurSol] effort_at` keeps rising across the rebuild
                // instead of restarting at the fresh `WorkerBudgetState`
                // (#106).
                state.trace.effort_base = worker->traced_effort();
                // Rebuild stale worker with a fresh seed so the runner
                // doesn't lose parallelism over time (mirrors the fpr_lp
                // path).  The slot's PDLP (shared or its own) stays, so
                // warm-start etc. are reinitialized from scratch but the
                // underlying LP stays.
                auto new_seed = static_cast<uint32_t>(rng());
                auto fresh = std::make_unique<ScyllaWorker>(
                    setup.cuopt, problem, exec, pdlp_of(state.worker_idx), sink, var_orders,
                    budget.total, budget.stale, new_seed, state.worker_idx, pdlp_sharers,
                    state.trace, &improvement_gen, setup.cut_rows.get());
                // The pump's FJ model stays with the slot (#323).
                fresh->take_fj(*worker);
                worker = std::move(fresh);
            });
            // Report a nominal 1 unit when the chain is still alive but the
            // attempt produced no measurable effort (e.g. a PDLP stall that has
            // not yet hit kMaxPdlpStalls). Prevents run_opportunistic_loop's
            // zero-effort guard from retiring a live chain.
            if (attempt.effort == 0 && !worker->finished()) {
                attempt.effort = 1;
            }
            return attempt;
        });

    log_overlap_ratio(mipsolver.options_mip_->log_options, workers,
                      retired_fresh.load(std::memory_order_relaxed),
                      retired_stale.load(std::memory_order_relaxed), num_pdlps);
    log_objective_cut(mipsolver.options_mip_->log_options, setup, workers,
                      retired_cut_improvements.load(std::memory_order_relaxed));
    return outcome;
}

}  // namespace scylla
