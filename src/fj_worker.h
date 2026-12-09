#pragma once

#include "fj_personas.h"
#include "fj_start_weights.h"
#include "heuristic_context.h"
#include "structure.h"
#include "worker_base.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <vector>

class SolutionSink;
struct EqualityReduction;

// Upstream FJ's `CALLBACK_EFFORT` (`feasibilityjump.hh`): FjWorker reads
// its budgets, its stall counter and the clock only at FJ's callback, so
// an attempt stops no sooner than this many effort units, unless its caller
// holds it to its budget with `FjWorker::hold_to_budget` (#309).
constexpr size_t kFjCallbackEffort = 500000;

// What `FjWorker` handed FJ's solver as its starting weights, read back from
// the solver right after (#376): per FJ constraint, the cutoff row left out,
// its model row and side as `2 * row + side` (0 the lower side or a whole
// equality row, 1 the upper) and its weight, the objective weight, whether
// the worker kept exact equality rows whole (`fj_native_equal`), and its
// slot (`WorkerTrace::worker`).  For the tests.
struct FjAppliedWeightsForTest {
    std::span<const std::int32_t> constraint_side;
    bool native_equal = false;
    int slot = -1;
    std::vector<double> weights;
    double objective_weight = 0.0;
};

// FeasibilityJump worker.  Owns a FeasibilityJumpSolver
// and supports pause/resume across attempt boundaries via the `resume`
// parameter on FJ's solve() method.
//
// First call to run_attempt() builds the solver, adds vars/constraints,
// and calls solve(initial, callback, /*resume=*/false).
// Subsequent calls resume via solve(nullptr, callback, /*resume=*/true).
// `reset` starts a new search on the model already built (#316).
//
// Finished when FJ stalls (effortSinceLastImprovement exceeds threshold)
// or spends its total budget.
class FjWorker {
public:
    // `start` seeds the initial assignment: the best solution known when
    // this worker was created, or empty for a bound-based start.  Taken by
    // value because the caller resolves it per worker (pool first, then the
    // dispatch's incumbent snapshot) — a reference to the live
    // `mipdata->incumbent` is what issue #98 was about, and a reference to
    // a caller local would dangle.
    // `problem` must outlive the worker.
    //
    // `cutoff`, when finite, adds one row to FJ's model,
    // `col_cost . x <= cutoff - offset`, so FJ counts a point
    // feasible only if its objective (offset included) is at most the
    // cutoff, up to FJ's absolute violation tolerance `feastol`.  The ruin
    // and repair LNS (#207) repairs under its incumbent's objective this
    // way.  No row when every cost is zero: no point could improve.
    //
    // `exchange_rows`, when not empty, are the exact-k rows (#206's
    // `detect_structure`) whose binary columns FJ may exchange (#218): one
    // from 1 to 0 and another from 0 to 1 in one step (the patched
    // `FeasibilityJumpSolver::setExchangeGroups`).  They must outlive the
    // worker's first attempt.
    FjWorker(const ProblemView& problem, const ExecutionContext& exec, SolutionSink& sink,
             size_t total_budget, size_t stale_budget, uint32_t seed, std::vector<double> start,
             WorkerTrace trace, double cutoff = std::numeric_limits<double>::infinity(),
             std::span<const ExactKRow> exchange_rows = {});
    ~FjWorker();

    // A new search on this worker's model, as a worker constructed with the
    // same problem, exec, sink, cutoff's finiteness and exchange rows and
    // with these arguments would run it, budgets and effort counted afresh
    // (#316): ruin's repair and recombine's local search keep one worker
    // per slot instead of building FJ's model for every attempt, and so do
    // FJ's own slots, fpr_lp's FJ lane and the Scylla pump (#323).  FJ's
    // constraint weights go back to 1 too.  `test_fj_reuse.cpp` checks this
    // with and without exchange rows; start weights (`set_start_weights`)
    // replace the 1s.  The cutoff row is in the model or not
    // from construction on, so `cutoff` must be finite exactly when the
    // constructor's was, else the reset is refused and the worker finishes;
    // a finite one moves the row's RHS.  `hold_to_budget` stays as it was.
    // `start` is copied into the worker's own buffer, so a reset allocates
    // nothing once that has grown.
    void reset(std::span<const double> start, uint32_t seed, size_t total_budget,
               size_t stale_budget, WorkerTrace trace,
               double cutoff = std::numeric_limits<double>::infinity());
    // Whether the constructor's `cutoff` was finite: the cutoffs a `reset`
    // accepts are exactly those of the same finiteness.
    [[nodiscard]] bool has_finite_cutoff() const { return std::isfinite(cutoff_); }

    // Run FJ for up to attempt_budget effort, then pause via callback.
    AttemptResult run_attempt(size_t attempt_budget);

    // Holds each attempt to its budget (#309): FJ's callback period is set
    // to what is left of it, at most `kFjCallbackEffort`, and set again at
    // every callback that lets FJ continue, so an attempt stops within one
    // FJ step of `attempt_budget` past FJ's setup.  The setup, two passes
    // over FJ's nonzeros that its `init()` charges, is added to the first
    // attempt's budget and to the total, so a budget below it still
    // searches; a held attempt spends at most setup + budget + one step.
    // For the one-shot callers (ruin's repair, recombine's local search,
    // Scylla's cycle escape); FJ's own dispatch keeps upstream's period.
    // `false` lets go again: the next attempt takes upstream's period back,
    // as the Scylla pump's failed-rounding FJ does on the worker its escape
    // holds (#323).
    void hold_to_budget(bool hold = true) { hold_to_budget_ = hold; }

    // The weight policy of this worker's searches (#366; the lane table's
    // `lane_weight_policy`), taken when FJ's model is built, at the first
    // attempt, and at every `reset`.  The default, which a worker starts
    // with, is upstream FJ's.
    void set_weight_policy(const FjWeightPolicy& policy);
    // The move policy, likewise (#367; `lane_move_policy`).
    void set_move_policy(const FjMovePolicy& policy);
    // The GPU climber's weights this worker's next search starts from
    // (#376), copied out of `shared` into the worker's own buffer; null, or
    // nothing published, means none.  Taken when FJ's model is built and at
    // the next `reset`, so set it before the `reset` it is for.  With
    // weights for the model's `nrow` rows, FJ's constraint from row `i`'s
    // lower side starts at `left[i]`, one from its upper side at `right[i]`,
    // one from a whole equality row (`fj_native_equal`) at the larger of
    // the two, the cutoff row at 1, and the objective weight is the weight policy's
    // initial one replaced by `objective`; with any other count, none.  Each
    // model build or reset that applies them counts once on `shared`
    // (`SharedFjWeights::count_applied`), so `shared` must outlive the
    // worker's last build or reset.
    void set_start_weights(const SharedFjWeights* shared);
    // Test hook (#376): called on the worker's thread each time FJ's
    // weights are set, at the model's build and at every `reset`; empty for
    // none.  Set it before any worker runs.
    static void set_weights_observer_for_test(
        std::function<void(const FjAppliedWeightsForTest&)> observer);
    // cuOpt's fundamental-cycle pivot on `basis`, a kept network start's
    // tree (#384; `lane_pivots`), annealing at `temperature` above 0: handed
    // to FJ when its model is built, or at once if it is.  A `reset`, which
    // is a new search, drops it, as cuOpt's new climber has none.
    void set_network_basis(FjNetworkBasis basis, double temperature);
    // Pivots the current search applied, for the tests.
    [[nodiscard]] size_t network_pivots() const;
    // Whether the current search's restarts are soft (#381, #385), as the
    // move policy FJ was handed has it: an even seed is cuOpt's soft
    // restart, an odd one its hard restart.  False before FJ's model is
    // built, at the first attempt.  For the tests.
    [[nodiscard]] bool soft_restart() const;
    // Whether the move policy FJ was handed pair-lifts (#398), on the same
    // terms.  For the tests.
    [[nodiscard]] bool pair_lift() const;
    // Whether it compound-repairs (#399), on the same terms.  For the tests.
    [[nodiscard]] bool compound_repair() const;
    // Whether it tight-row-exchanges (#400), on the same terms.  For the
    // tests.
    [[nodiscard]] bool tight_row_exchange() const;
    // The magnitude it holds every move to (#405), 0 for none, on the same
    // terms.  For the tests.
    [[nodiscard]] double magnitude_limit() const;

    // A substituted slot's worker (#387): this worker's model is
    // `reduction`'s, and each find is lifted into `parent`, the slot's
    // model, and checked there (`lift_solution`) before it is offered, at
    // `parent`'s objective; `best_found` holds the lifted point.  A find
    // that fails the check is not offered and retires the worker
    // (`lift_rejected`); `lifted_find` says one was offered since the last
    // `reset`.  Both must outlive the worker; set before its first attempt,
    // and kept across `reset`.
    void set_reduction(const EqualityReduction* reduction, const ProblemView* parent) {
        reduction_ = reduction;
        parent_ = parent;
    }
    [[nodiscard]] bool lift_rejected() const { return lift_rejected_; }
    [[nodiscard]] bool lifted_find() const { return lifted_find_; }

    // Test hook (#323): FJ models built in this process so far, so a test
    // can tell a reset worker from a rebuilt one.
    [[nodiscard]] static size_t models_built();
    // Test hook (#387): the `nth` lift from now (1-based; 0: none) is
    // refused as if it failed `lift_solution`'s check.  Returns the count
    // the previous call left, 0 once its lift was refused.
    static size_t reject_lift_for_test(size_t nth);

    [[nodiscard]] bool finished() const { return base_.finished; }

    // The best feasible point this worker's FJ reported over its lifetime
    // and its objective (offset included), or empty and +infinity.  FJ
    // reports a point only when it beats its own previous one, so this is
    // the last one reported.
    [[nodiscard]] const std::vector<double>& best_found() const { return best_found_; }
    [[nodiscard]] double best_found_objective() const { return best_found_objective_; }

    // Monotone charged effort for the `[HeurSol]` trace (#106): this
    // worker's own counter plus what the slot's retired occupants spent.
    // `fj::run` reads it off the outgoing worker to seed the replacement's
    // `WorkerTrace`, which is what keeps the emitted `effort_at` rising
    // across a rebuild.
    [[nodiscard]] size_t traced_effort() const { return trace_.at(base_.total_effort); }

private:
    struct Impl;
    // Builds FJ's model into `impl_`, or leaves it null when a column's
    // bounds are unusable.  Its parts, in the order FJ needs them.
    void build_model();
    [[nodiscard]] bool add_columns();
    void add_rows();
    // Whether FJ takes `row` as one `Equal` constraint, recorded as side 0
    // (`ExecutionContext::fj_native_equal`, #462).
    [[nodiscard]] bool whole_equality(HighsInt row) const;
    void add_cutoff_row();
    void add_exchange_groups();
    // FJ's start, `start_` clamped into FJ's bounds, into `impl_->col_value`.
    void fill_start();
    // The weight policy, then `start_weights_` if they fit the model, into
    // FJ's solver (`set_start_weights`); `reset` restores FJ's own weights
    // in between.
    void apply_weights(bool reset_weights);

    std::unique_ptr<Impl> impl_;

    const ProblemView& problem_;
    // Read only for `past_deadline()`, from inside upstream FJ's callback:
    // one attempt at a large effort option runs far past the solve's
    // `time_limit` otherwise (issue #114).
    const ExecutionContext& exec_;
    SolutionSink& sink_;
    std::vector<double> start_;
    uint32_t seed_;
    double cutoff_;
    const std::span<const ExactKRow> exchange_rows_;
    FjWeightPolicy weight_policy_;
    FjMovePolicy move_policy_;
    // Empty `left` for none (`set_start_weights`); `start_source_`, where
    // they came from, is told each time they are applied.
    FjStartWeights start_weights_;
    const SharedFjWeights* start_source_ = nullptr;
    // Per FJ constraint from a model row, in FJ's order, `2 * row + side`,
    // a whole equality row's one constraint side 0; the cutoff row, added
    // last, has none.
    std::vector<std::int32_t> constraint_side_;
    // Held until FJ's model is built, then handed over and dropped.
    FjNetworkBasis network_basis_;
    double network_temperature_ = 0.0;
    std::vector<double> best_found_;
    double best_found_objective_ = std::numeric_limits<double>::infinity();
    const EqualityReduction* reduction_ = nullptr;
    const ProblemView* parent_ = nullptr;
    std::vector<double> lifted_;
    bool lift_rejected_ = false;
    bool lifted_find_ = false;

    // Effort / finished bookkeeping.  Both budgets come from the caller:
    // FJ's patience has always been an absolute `nnz << 8` rather than a
    // fraction of the allowance, and since issue #111 the other three
    // heuristics derive theirs the same way, so it is sized once in
    // `mode_dispatch` (`HeuristicBudget::worker_stale`) instead of
    // re-derived from the FJ solver's own copy of the matrix.
    // `stale_budget` is read against upstream FJ's own
    // `effortSinceLastImprovement` only (#191), so
    // `effort_since_improvement` is never charged.
    WorkerBudgetState base_;
    // Trace-only slot identity; see `WorkerTrace` in worker_base.h.
    WorkerTrace trace_;
    // The nonzeros handed to FJ's model, cutoff row included.
    size_t fj_nonzeros_ = 0;
    // The cutoff row's index in FJ's model, or -1 for none.
    int cutoff_row_ = -1;
    bool hold_to_budget_ = false;
    // The model was built (or its build refused): `impl_` is final.
    bool initialized_ = false;
    // This search has run, so the next attempt resumes it.
    bool first_solve_done_ = false;
};
