#include "fj_worker.h"

#include "fj_personas.h"
#include "fj_substitution.h"
#include "heuristic_context.h"
#include "io/HighsIO.h"
#include "lp_data/HighsLp.h"
#include "mip/feasibilityjump.hh"
#include "solution_sink.h"
#include "structure.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

using external_feasibilityjump::CallbackControlFlow;
using external_feasibilityjump::FeasibilityJumpSolver;
using external_feasibilityjump::FJStatus;
using external_feasibilityjump::RowType;
using external_feasibilityjump::VarType;

namespace {

FeasibilityJumpSolver::WeightPolicy to_solver_policy(const FjWeightPolicy& p) {
    FeasibilityJumpSolver::WeightPolicy out;
    out.smoothingProbability = p.smoothing;
    out.sapsMultiplier = p.saps;
    out.donation = p.donation;
    out.objectiveFloor = p.objective_floor;
    out.objectiveWeightFloor = p.floor;
    out.initialObjectiveWeight = p.initial_objective_weight;
    return out;
}

// `seed` is the solver's: cuOpt's soft restart is an even lane seed (its
// `settings.seed`, drawn per lane by cuOpt's caller), read here as the FJ
// solver seed this worker searches with, so a slot's first worker
// (`random_seed + slot`) restarts soft on every other slot.
FeasibilityJumpSolver::MovePolicy to_solver_policy(const FjMovePolicy& p, uint32_t seed) {
    FeasibilityJumpSolver::MovePolicy out;
    out.tabuTenureMin = p.tabu_min;
    out.tabuTenureMax = p.tabu_max;
    out.violatedSamples = p.violated_samples;
    out.satisfiedSamples = p.satisfied_samples;
    out.nnzSamples = p.nnz_samples;
    out.degreeBalance = p.degree_balance;
    out.kickInterval = p.kick_interval;
    out.kickVars = p.kick_vars;
    out.directedKick = p.directed_kick;
    out.restoreWindow = p.restore_window;
    out.restoreDegrade = p.restore_degrade;
    out.softRestart = seed % 2 == 0;
    out.perturbInterval = p.perturb_interval;
    out.pairLift = p.pair_lift;
    out.compoundRepair = p.compound_repair;
    out.tightRowExchange = p.tight_row_exchange;
    out.magnitudeLimit = p.magnitude_limit;
    return out;
}

FeasibilityJumpSolver::NetworkBasis to_solver_basis(const FjNetworkBasis& b) {
    FeasibilityJumpSolver::NetworkBasis out;
    out.arcs.reserve(b.arcs.size());
    for (const FjNetworkArc& a : b.arcs) {
        out.arcs.push_back({.binary = static_cast<uint32_t>(a.binary),
                            .flow = static_cast<uint32_t>(a.flow),
                            .source = static_cast<int>(a.source),
                            .target = static_cast<int>(a.target),
                            .capacity = a.capacity,
                            .fix = a.fix,
                            .unit = a.unit});
    }
    out.inTree = b.in_tree;
    out.adjacencyStart.assign(b.adjacency_start.begin(), b.adjacency_start.end());
    out.adjacency.assign(b.adjacency.begin(), b.adjacency.end());
    out.closedArcs.assign(b.closed_arcs.begin(), b.closed_arcs.end());
    return out;
}

}  // namespace

struct FjWorker::Impl {
    FeasibilityJumpSolver solver;
    std::vector<double> col_value;

    Impl(const HighsLogOptions& log_options, int seed, double epsilon, double feastol)
        : solver(log_options, seed, epsilon, feastol) {}
};

FjWorker::FjWorker(const ProblemView& problem, const ExecutionContext& exec, SolutionSink& sink,
                   size_t total_budget, size_t stale_budget, uint32_t seed,
                   std::vector<double> start, WorkerTrace trace, double cutoff,
                   std::span<const ExactKRow> exchange_rows)
    : problem_(problem),
      exec_(exec),
      sink_(sink),
      start_(std::move(start)),
      seed_(seed),
      cutoff_(cutoff),
      exchange_rows_(exchange_rows),
      trace_(trace) {
    base_.total_budget = total_budget;
    base_.stale_budget = stale_budget;
    // A model with no columns or no rows has nothing to search, and an
    // attempt on one would charge no effort, so nothing would ever end it
    // but the deadline.  The HiGHS runners never build a worker for one
    // (`ProblemView::degenerate()`); a caller of the core might.
    base_.finished = problem.degenerate();
}

FjWorker::~FjWorker() = default;

void FjWorker::reset(std::span<const double> start, uint32_t seed, size_t total_budget,
                     size_t stale_budget, WorkerTrace trace, double cutoff) {
    // Whether the model has a cutoff row is fixed at construction, so a reset
    // that would add or drop one is refused: the worker finishes.
    const bool cutoff_kind_changed = std::isfinite(cutoff) != std::isfinite(cutoff_);
    assert(!cutoff_kind_changed);
    start_.assign(start.begin(), start.end());
    seed_ = seed;
    if (!cutoff_kind_changed) {
        cutoff_ = cutoff;
    }
    trace_ = trace;
    best_found_.clear();
    best_found_objective_ = std::numeric_limits<double>::infinity();
    lift_rejected_ = false;
    lifted_find_ = false;
    base_ = WorkerBudgetState{.total_budget = total_budget, .stale_budget = stale_budget};
    // A model whose build was refused stays refused.
    base_.finished = problem_.degenerate() || (initialized_ && !impl_) || cutoff_kind_changed;
    first_solve_done_ = false;
    network_basis_ = {};
    if (impl_) {
        apply_weights(true);
        impl_->solver.setMovePolicy(to_solver_policy(move_policy_, seed_));
        impl_->solver.clearNetworkBasis();
        impl_->solver.resetSearch(static_cast<int>(seed_));
    }
}

namespace {

// Column `col`'s bounds as FJ takes them: an integer column's rounded
// inward within `feastol`.
std::pair<double, double> fj_bounds(const ProblemView& problem, HighsInt col) {
    double lower = (*problem.col_lower)[col];
    double upper = (*problem.col_upper)[col];
    if ((*problem.integrality)[col] != HighsVarType::kContinuous) {
        lower = std::ceil(lower - problem.feastol);
        upper = std::floor(upper + problem.feastol);
    }
    return {lower, upper};
}

std::atomic<size_t> g_models_built{0};
std::function<void(const FjAppliedWeightsForTest&)> g_weights_observer;
// Lifts left until one is refused (`reject_lift_for_test`); 0: none.
std::atomic<size_t> g_lifts_until_reject{0};

bool forced_lift_reject() {
    size_t left = g_lifts_until_reject.load(std::memory_order_relaxed);
    while (left != 0 &&
           !g_lifts_until_reject.compare_exchange_weak(left, left - 1, std::memory_order_relaxed)) {
    }
    return left == 1;
}

}  // namespace

size_t FjWorker::models_built() {
    return g_models_built.load(std::memory_order_relaxed);
}

size_t FjWorker::reject_lift_for_test(size_t nth) {
    return g_lifts_until_reject.exchange(nth, std::memory_order_relaxed);
}

void FjWorker::build_model() {
    g_models_built.fetch_add(1, std::memory_order_relaxed);
    impl_ = std::make_unique<Impl>(exec_.log_options, static_cast<int>(seed_), problem_.epsilon,
                                   problem_.feastol);
    impl_->col_value.resize(problem_.ncol, 0.0);
    if (!add_columns()) {
        impl_.reset();
        return;
    }
    add_rows();
    // The cutoff row goes in before the exchange groups, which size their
    // per-row scratch from the rows present.
    add_cutoff_row();
    add_exchange_groups();
    apply_weights(false);
    impl_->solver.setMovePolicy(to_solver_policy(move_policy_, seed_));
    // After the columns and rows: the pivot's scratch is sized from them.
    set_network_basis(std::move(network_basis_), network_temperature_);
}

void FjWorker::set_weight_policy(const FjWeightPolicy& policy) {
    weight_policy_ = policy;
}

void FjWorker::set_move_policy(const FjMovePolicy& policy) {
    move_policy_ = policy;
}

void FjWorker::set_start_weights(const SharedFjWeights* shared) {
    start_source_ = shared;
    if (shared == nullptr || !shared->copy(start_weights_)) {
        start_weights_.left.clear();
        start_weights_.right.clear();
    }
}

void FjWorker::set_weights_observer_for_test(
    std::function<void(const FjAppliedWeightsForTest&)> observer) {
    g_weights_observer = std::move(observer);
}

void FjWorker::apply_weights(bool reset_weights) {
    // cuOpt's CPU climber beside the GPU FJ takes the GPU's objective weight
    // in place of its lane's (`do_fj_solve`'s `h_objective_weight`, the
    // field its portfolio otherwise sets per lane): here the policy's
    // initial objective weight, which FJ scales as it does a lane's own.
    const auto nrow = static_cast<size_t>(problem_.nrow);
    const bool from_gpu = start_weights_.left.size() == nrow && start_weights_.right.size() == nrow;
    FjWeightPolicy policy = weight_policy_;
    if (from_gpu) {
        policy.initial_objective_weight = static_cast<double>(start_weights_.objective);
    }
    impl_->solver.setWeightPolicy(to_solver_policy(policy));
    if (reset_weights) {
        impl_->solver.resetWeights();
    }
    if (from_gpu) {
        // A whole equality row's one constraint takes the larger of its two
        // sides' weights: the climber exports both as that already
        // (`GridClimber::export_weights`), so this is its weight exactly.
        for (size_t k = 0; k < constraint_side_.size(); ++k) {
            const std::int32_t row = constraint_side_[k] / 2;
            const auto r = static_cast<size_t>(row);
            std::int32_t weight = start_weights_.left[r];
            if (constraint_side_[k] % 2 != 0) {
                weight = start_weights_.right[r];
            } else if (whole_equality(row)) {
                weight = std::max(weight, start_weights_.right[r]);
            }
            impl_->solver.setConstraintWeight(static_cast<int>(k), static_cast<double>(weight));
        }
        if (start_source_ != nullptr) {
            start_source_->count_applied();
        }
    }
    if (g_weights_observer) {
        FjAppliedWeightsForTest applied{.constraint_side = constraint_side_,
                                        .native_equal = exec_.fj_native_equal,
                                        .slot = trace_.worker,
                                        .weights = std::vector<double>(constraint_side_.size()),
                                        .objective_weight = impl_->solver.currentObjectiveWeight()};
        for (size_t k = 0; k < constraint_side_.size(); ++k) {
            applied.weights[k] = impl_->solver.constraintWeight(static_cast<int>(k));
        }
        g_weights_observer(applied);
    }
}

void FjWorker::set_network_basis(FjNetworkBasis basis, double temperature) {
    network_basis_ = std::move(basis);
    network_temperature_ = temperature;
    if (impl_ && !network_basis_.arcs.empty()) {
        impl_->solver.setNetworkBasis(to_solver_basis(network_basis_), network_temperature_);
        network_basis_ = {};
    }
}

size_t FjWorker::network_pivots() const {
    return impl_ ? impl_->solver.numPivots() : 0;
}

bool FjWorker::soft_restart() const {
    return impl_ && impl_->solver.movePolicyInUse().softRestart;
}

bool FjWorker::pair_lift() const {
    return impl_ && impl_->solver.movePolicyInUse().pairLift;
}

bool FjWorker::compound_repair() const {
    return impl_ && impl_->solver.movePolicyInUse().compoundRepair;
}

bool FjWorker::tight_row_exchange() const {
    return impl_ && impl_->solver.movePolicyInUse().tightRowExchange;
}

double FjWorker::magnitude_limit() const {
    return impl_ ? impl_->solver.movePolicyInUse().magnitudeLimit : 0.0;
}

bool FjWorker::add_columns() {
    // The view's minimisation form (#170), so FJ's own minimised objective
    // is the view's up to the offset, with no sense to correct for.
    const std::vector<double>& col_cost = *problem_.col_cost;
    const std::vector<HighsVarType>& integrality = *problem_.integrality;
    for (HighsInt col = 0; col < problem_.ncol; ++col) {
        const auto [lower, upper] = fj_bounds(problem_, col);
        const bool legal_bounds = lower <= upper && lower < kHighsInf && upper > -kHighsInf &&
                                  !std::isnan(lower) && !std::isnan(upper);
        if (!legal_bounds) {
            return false;
        }
        const VarType fj_var_type =
            integrality[col] == HighsVarType::kContinuous ? VarType::Continuous : VarType::Integer;
        impl_->solver.addVar(fj_var_type, lower, upper, col_cost[col]);
    }
    return true;
}

void FjWorker::add_rows() {
    // The view's row-wise matrix, not a transpose of its own (#316): both
    // are the same column-order counting sort of the column-wise matrix
    // (`highsSparseTranspose`, `HighsSparseMatrix::createRowwise`), so each
    // row's coefficients reach FJ in the same order (`test_fj_reuse.cpp`).
    const std::vector<double>& row_lower = *problem_.row_lower;
    const std::vector<double>& row_upper = *problem_.row_upper;
    const std::vector<HighsInt>& ar_start = *problem_.ar_start;
    const HighsInt* ar_index = problem_.ar_index->data();
    const double* ar_value = problem_.ar_value->data();
    // FJ's constraint indices run from 0 in the order added; a row with no
    // coefficients adds none, and `addConstraint` returns `INT_MAX` or
    // `INT_MIN` for it instead of an index.
    constraint_side_.clear();
    const auto add = [&](HighsInt row, int side, RowType sense, double rhs) {
        const HighsInt row_num_nz = ar_start[row + 1] - ar_start[row];
        const int added = impl_->solver.addConstraint(
            sense, rhs, row_num_nz, ar_index + ar_start[row], ar_value + ar_start[row], 0);
        fj_nonzeros_ += static_cast<size_t>(row_num_nz);
        if (std::cmp_equal(added, constraint_side_.size())) {
            constraint_side_.push_back(static_cast<std::int32_t>((2 * row) + side));
        }
    };
    for (HighsInt row = 0; row < problem_.nrow; ++row) {
        if (whole_equality(row)) {
            add(row, 0, RowType::Equal, row_lower[row]);
            continue;
        }
        if (std::isfinite(row_lower[row])) {
            add(row, 0, RowType::Gte, row_lower[row]);
        }
        if (std::isfinite(row_upper[row])) {
            add(row, 1, RowType::Lte, row_upper[row]);
        }
    }
}

bool FjWorker::whole_equality(HighsInt row) const {
    // Exact equality, as presolve leaves an equality row's two bounds; a
    // ranged row, however narrow, keeps its two sides.
    const double lower = (*problem_.row_lower)[row];
    return exec_.fj_native_equal && std::isfinite(lower) && lower == (*problem_.row_upper)[row];
}

void FjWorker::add_cutoff_row() {
    // Its RHS is set before every search that does not resume.
    if (!std::isfinite(cutoff_)) {
        return;
    }
    const std::vector<double>& col_cost = *problem_.col_cost;
    std::vector<HighsInt> cost_index;
    std::vector<double> cost_value;
    cost_index.reserve(static_cast<size_t>(problem_.ncol));
    cost_value.reserve(static_cast<size_t>(problem_.ncol));
    for (HighsInt col = 0; col < problem_.ncol; ++col) {
        if (col_cost[col] != 0.0) {
            cost_index.push_back(col);
            cost_value.push_back(col_cost[col]);
        }
    }
    if (!cost_index.empty()) {
        cutoff_row_ = impl_->solver.addConstraint(RowType::Lte, cutoff_ - problem_.offset,
                                                  static_cast<int>(cost_index.size()),
                                                  cost_index.data(), cost_value.data(), 0);
        fj_nonzeros_ += cost_index.size();
    }
}

void FjWorker::add_exchange_groups() {
    // The exchange groups (#218): each exact-k row's columns, all binary.
    // A row with `k = 0` or `k = width` has every column fixed by it, so
    // no pair: it would only take a draw.
    if (exchange_rows_.empty()) {
        return;
    }
    const std::vector<HighsInt>& ar_start = *problem_.ar_start;
    const std::vector<HighsInt>& index = *problem_.ar_index;
    const auto exchangeable = [&](const ExactKRow& r) {
        return r.k >= 1 && r.k < ar_start[r.row + 1] - ar_start[r.row];
    };
    size_t num_rows = 0;
    size_t num_members = 0;
    for (const ExactKRow& r : exchange_rows_) {
        if (exchangeable(r)) {
            ++num_rows;
            num_members += static_cast<size_t>(ar_start[r.row + 1] - ar_start[r.row]);
        }
    }
    std::vector<uint32_t> offsets{0};
    std::vector<uint32_t> members;
    offsets.reserve(num_rows + 1);
    members.reserve(num_members);
    for (const ExactKRow& r : exchange_rows_) {
        if (!exchangeable(r)) {
            continue;
        }
        for (HighsInt p = ar_start[r.row]; p < ar_start[r.row + 1]; ++p) {
            members.push_back(static_cast<uint32_t>(index[p]));
        }
        offsets.push_back(static_cast<uint32_t>(members.size()));
    }
    impl_->solver.setExchangeGroups(std::move(offsets), std::move(members));
}

void FjWorker::fill_start() {
    // The caller's resolved start, not `mipdata->incumbent`: a peer
    // worker's accepted solution rewrites the live vector while this loop
    // indexes it (issue #98).
    const bool use_start = !start_.empty();
    for (HighsInt col = 0; col < problem_.ncol; ++col) {
        const auto [lower, upper] = fj_bounds(problem_, col);
        impl_->col_value[col] = fj_clamped_start(lower, upper, use_start ? start_[col] : kHighsInf);
    }
}

// Cognitive complexity 29 (threshold 25).  Kept whole: one FeasibilityJump
// attempt, whose budget slicing and staleness detection are interleaved with
// upstream FJ's callback contract, which resumes the solver mid-run.  The
// model build is split out (`build_model`); what is left is one callback.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
AttemptResult FjWorker::run_attempt(size_t attempt_budget) {
    if (base_.finished) {
        return {};
    }

    // First attempt: build the solver.
    if (!initialized_) {
        initialized_ = true;
#ifdef HIGHSINT64
        base_.finished = true;
        return {};
#endif
        build_model();
    }

    if (!impl_) {
        base_.finished = true;
        return {};
    }

    // Capture state for the callback closure.
    const bool resume = first_solve_done_;
    if (!resume) {
        fill_start();
        if (cutoff_row_ >= 0) {
            impl_->solver.setConstraintRhs(cutoff_row_, cutoff_ - problem_.offset);
        }
    }
    size_t attempt_effort_consumed = 0;
    bool improved_incumbent = false;
    bool stalled = false;

    // A held worker's limits (`hold_to_budget`, #309): its budgets count
    // search past FJ's setup, which `init()` charges as two passes over the
    // model's nonzeros (with no continuous relaxation, FJ keeps every
    // coefficient it is given).  Unheld, the setup counts against them and
    // FJ keeps upstream's period, as before.
    const auto saturating_add = [](size_t a, size_t b) {
        return a > std::numeric_limits<size_t>::max() - b ? std::numeric_limits<size_t>::max()
                                                          : a + b;
    };
    const size_t setup = hold_to_budget_ ? 2 * fj_nonzeros_ : 0;
    const size_t attempt_limit = saturating_add(attempt_budget, resume ? 0 : setup);
    const size_t total_limit = saturating_add(base_.total_budget, setup);
    const auto hold_period = [&](size_t consumed) {
        if (hold_to_budget_) {
            impl_->solver.setCallbackEffort(std::min(kFjCallbackEffort, attempt_limit - consumed));
        }
    };
    // An unheld attempt takes upstream's period back from a held one before
    // it on this model (#323); a fresh solver starts with it.
    if (!hold_to_budget_) {
        impl_->solver.setCallbackEffort(kFjCallbackEffort);
    }
    hold_period(0);

    auto callback = [&](FJStatus status) -> CallbackControlFlow {
        attempt_effort_consumed = status.totalEffort - base_.total_effort;

        // Publish as the solution arrives, not once the attempt ends (#163).
        //
        // Upstream FJ's callback carries a solution exactly when it has
        // strictly improved on its own best, so this offers on improvement
        // and not on the callback's `CALLBACK_EFFORT` cadence.  It used to
        // overwrite a `best_sol` here and offer it once, after
        // `solver.solve` returned — which made FJ the only worker of the
        // four whose publication cadence depends on a *gate* rather than on
        // its own search: LocalMIP offers from inside its step loop and
        // Scylla from inside its pump loop, while FPR's inner attempts end
        // on their own node limit regardless of budget.
        //
        // Two consequences, and the second is the reason this is a fix
        // rather than a tidy-up. It made FJ's own finds invisible to its
        // peers and to `fj::run`'s staleness rebuild (which seeds from the
        // pool) for the length of an attempt. And it made FJ's yield curve
        // unmeasurable whenever an attempt is long: #113's probe disables
        // every effort gate on purpose, so one attempt is the whole 30 s
        // dispatch, all 16 workers published within a millisecond of the
        // cap, and only 1 of 220 dispatches could be classified as having
        // finished improving. `status.totalEffort` is this worker's
        // cumulative charge, which is exactly what the trailing offer used
        // to reconstruct as `base_.total_effort + attempt_effort_consumed`.
        if (status.solution != nullptr) {
            double obj = problem_.offset + status.solutionObjectiveValue;
            // A substituted slot's find is lifted into the slot's model and
            // offered there, at its objective (#387); one that fails the
            // check retires the worker, as cuOpt halts its child, and leaves
            // the last lifted find as the worker's best.
            if (reduction_ != nullptr) {
                if (forced_lift_reject() ||
                    !lift_solution(*reduction_, *parent_,
                                   std::span<const double>(status.solution,
                                                           static_cast<size_t>(status.numVars)),
                                   lifted_)) {
                    lift_rejected_ = true;
                    stalled = true;
                    return CallbackControlFlow::Terminate;
                }
                lifted_find_ = true;
                best_found_.swap(lifted_);
                obj = parent_->objective(best_found_);
            } else {
                best_found_.assign(status.solution, status.solution + status.numVars);
            }
            best_found_objective_ = obj;
            if (sink_.offer(obj, best_found_, trace_, trace_.at(status.totalEffort))
                    .improved_incumbent) {
                improved_incumbent = true;
            }
        }

        // The solve's wall-clock deadline (issue #114).  Every other gate
        // here is denominated in effort units, and the runner checks the
        // clock only between attempts — where one attempt is
        // `attempt_cap` = `total / (10N)`, which scales with
        // `mip_heuristic_fj_effort`.  At the pre-#113 default of one vanilla
        // FJ budget per worker that is `nnz * 102` and the between-attempts
        // check is tight; at 80 of them it is `nnz * 8192` and FJ was
        // measured 1.4-2.0x past the limit, twice to an external SIGKILL.
        //
        // This costs one clock read per callback period (upstream's 500000
        // unless `hold_to_budget` lowered it), FJ's own cadence — not a
        // per-iteration read.  `past_deadline()` is the write-free half of
        // `ExecutionContext::terminated()` and needs no poller seat.
        //
        // Deliberately does *not* set `base_.finished`: `fj::run` rebuilds
        // a worker that reports `finished()`, and constructing a fresh
        // FeasibilityJumpSolver is the last thing to do at the deadline.
        // Returning is enough — the runner polls the same predicate on
        // every iteration and stops the loop.
        if (exec_.past_deadline()) {
            return CallbackControlFlow::Terminate;
        }
        // Stall detection, and FJ's only patience (#191): FJ's own counter,
        // which restarts at a new fewest violated rows as well as at a
        // better feasible objective.  Ahead of the pause: an attempt is
        // usually shorter than `CALLBACK_EFFORT`, so the pause would
        // otherwise end every callback and the stall would never be seen.
        //
        // The counter is read only here, so the patience has a floor of one
        // callback period, 500000 effort units: a `stale_budget` below that
        // (`128 x nnz` under ~3900 nnz) stalls at the first callback at
        // which effort since the last improvement exceeds it, never sooner
        // than the first callback (#194).  Accepted, not fixed: HiGHS's own FJ
        // (`HighsFeasibilityJump.cpp`, `fjControlCallback`) reads its
        // `nnz << 8` patience at the same callback and has the same floor,
        // and for FJ HiGHS is the reference ahead of SCIP, whose feasjump
        // checks every move.
        size_t esi = status.effortSinceLastImprovement;
        if (esi > base_.stale_budget) {
            stalled = true;
            return CallbackControlFlow::Terminate;
        }

        // Pause at the attempt boundary.
        if (attempt_effort_consumed >= attempt_limit) {
            return CallbackControlFlow::Terminate;
        }
        // Total budget exceeded.
        if (status.totalEffort > total_limit) {
            return CallbackControlFlow::Terminate;
        }
        // Upstream restarts its period at every callback, a solution's too,
        // so a held worker's next one is set to what is left of the attempt.
        hold_period(attempt_effort_consumed);
        return CallbackControlFlow::Continue;
    };

    // A return the callback did not ask for is FJ ending its own search:
    // since v1.16.0 `solve()` breaks when `selectVariable()` finds no move
    // (every sampled score `-inf`).  That can be the luck of one draw — the
    // local-minimum branch samples a single violated row — but upstream
    // ends its FJ run there, and so does this worker: it retires like a
    // stall, for `fj::run` to rebuild.  The attempt is charged from the
    // solver's own effort, since no callback may have fired in it.
    bool callback_stopped = false;
    const std::function<CallbackControlFlow(FJStatus)> observed = [&](FJStatus status) {
        const CallbackControlFlow flow = callback(status);
        callback_stopped = flow == CallbackControlFlow::Terminate;
        return flow;
    };
    impl_->solver.solve(resume ? nullptr : impl_->col_value.data(), observed, resume);
    first_solve_done_ = true;
    attempt_effort_consumed = impl_->solver.effort() - base_.total_effort;
    if (!callback_stopped) {
        base_.finished = true;
    }

    AttemptResult result{};
    result.effort = attempt_effort_consumed;

    // An attempt counts as productive when it moved the incumbent, not
    // when upstream FJ hands back any solution at all, and not when the
    // pool merely kept one (#116).  That is the dispatch's signal, for the
    // runner-level gate, and since #163 it is the disjunction over the
    // offers the callback made: an attempt was productive if *any* of its
    // solutions moved the incumbent.  Every solution reaches the sink
    // through the callback — the discarded return of `solver.solve`
    // carries none — so there is nothing left to offer here.
    result.found_improvement = improved_incumbent;

    // The worker itself retires on FJ's own stall, not on effort since the
    // incumbent moved (#191): before a first feasible solution the latter
    // grows however fast the violations fall, and retired FJ at
    // `worker_stale` on every bundled MIP at SCIP's `128 x nnz`.  So only
    // the total half of `WorkerBudgetState` is charged here.
    base_.total_effort += attempt_effort_consumed;
    if (stalled || base_.total_effort >= total_limit) {
        base_.finished = true;
    }

    return result;
}
