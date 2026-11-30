#include "scylla_worker.h"

#include "contested_pdlp.h"
#include "fj_worker.h"
#include "fpr_core.h"
#include "fpr_strategies.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "pump_common.h"
#include "ruin_repair.h"
#include "solution_sink.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <utility>

namespace {

// Workers 0..kNumFprConfigs-1 cover every FPR config exactly once
// (deterministic round-robin, preserving strategy diversity when
// N >= kNumFprConfigs).  Additional workers draw a pseudo-random
// config from their own seed, avoiding the "16 workers, 4 copies of
// each config" pathology while keeping assignment deterministic per
// (seed, worker_idx).
int select_fpr_config(int worker_idx, uint32_t seed) {
    if (worker_idx >= 0 && worker_idx < kNumFprConfigs) {
        return worker_idx;
    }
    if (worker_idx < 0) {
        return ((worker_idx % kNumFprConfigs) + kNumFprConfigs) % kNumFprConfigs;
    }
    Rng cfg_rng(seed);
    return static_cast<int>(cfg_rng() % static_cast<uint32_t>(kNumFprConfigs));
}

}  // namespace

ObjectiveCutRows::ObjectiveCutRows(const ProblemView& problem) : view(problem) {
    const HighsInt ncol = problem.ncol;
    const HighsInt nrow = problem.nrow;
    const auto& cost = *problem.col_cost;
    const HighsInt nnz = (*problem.ar_start)[nrow];
    ProblemStorage& s = storage;
    s.ar_start.assign(problem.ar_start->begin(), problem.ar_start->begin() + nrow + 1);
    s.ar_index.assign(problem.ar_index->begin(), problem.ar_index->begin() + nnz);
    s.ar_value.assign(problem.ar_value->begin(), problem.ar_value->begin() + nnz);
    s.uplocks = *problem.uplocks;
    s.downlocks = *problem.downlocks;
    for (HighsInt j = 0; j < ncol; ++j) {
        if (cost[j] != 0.0) {
            s.ar_index.push_back(j);
            ++(cost[j] > 0.0 ? s.uplocks : s.downlocks)[j];
        }
    }
    // The order `PropEngine::set_sorted_row` asks for.
    const auto weight = [&](HighsInt j) {
        return std::abs(cost[j]) * ((*problem.col_upper)[j] - (*problem.col_lower)[j]);
    };
    std::ranges::stable_sort(s.ar_index.begin() + nnz, s.ar_index.end(), std::greater<>{}, weight);
    s.ar_value.reserve(s.ar_index.size());
    std::ranges::transform(s.ar_index.begin() + nnz, s.ar_index.end(),
                           std::back_inserter(s.ar_value), [&](HighsInt j) { return cost[j]; });
    s.ar_start.push_back(static_cast<HighsInt>(s.ar_index.size()));
    s.csc = build_csc(ncol, nrow + 1, s.ar_start, s.ar_index, s.ar_value);
    s.row_lower.assign(problem.row_lower->begin(), problem.row_lower->begin() + nrow);
    s.row_lower.push_back(-kHighsInf);
    s.row_upper.assign(problem.row_upper->begin(), problem.row_upper->begin() + nrow);
    s.row_upper.push_back(kHighsInf);

    // The rounding reads no incumbent and no model.
    view.model = nullptr;
    view.incumbent.clear();
    view.row_lower = &s.row_lower;
    view.row_upper = &s.row_upper;
    view.ar_start = &s.ar_start;
    view.ar_index = &s.ar_index;
    view.ar_value = &s.ar_value;
    view.csc = &s.csc;
    view.uplocks = &s.uplocks;
    view.downlocks = &s.downlocks;
    view.nrow = nrow + 1;
    view.nnz = s.ar_index.size();
}

bool ObjectiveCutRows::built_over(const ProblemView& problem) const {
    return view.ncol == problem.ncol && view.nrow == problem.nrow + 1 &&
           view.col_cost == problem.col_cost && view.col_lower == problem.col_lower &&
           view.col_upper == problem.col_upper && view.integrality == problem.integrality;
}

ScyllaWorker::ScyllaWorker(bool cuopt, const ProblemView& problem, const ExecutionContext& exec,
                           ContestedPdlp& pdlp, SolutionSink& sink,
                           const std::vector<std::vector<HighsInt>>& var_orders,
                           size_t total_budget, size_t stale_budget, uint32_t seed, int worker_idx,
                           int pdlp_sharers, WorkerTrace trace,
                           std::atomic<uint64_t>* improvement_gen, const ObjectiveCutRows* cut_rows)
    : problem_(problem),
      exec_(exec),
      pdlp_(pdlp),
      sink_(sink),
      pdlp_sharers_(std::max(pdlp_sharers, 1)),
      epsilon_(pump::kEpsilonInit),
      rng_(seed),
      fpr_config_index_(select_fpr_config(worker_idx, seed)),
      trace_(trace),
      improvement_gen_(improvement_gen) {
    base_.total_budget = total_budget;
    base_.stale_budget = stale_budget;
    if (!pdlp_.initialized()) {
        base_.finished = true;
        return;
    }
    ncol_ = problem_.ncol;
    nrow_ = problem_.nrow;
    // Release-safe guard against a 0-column model reaching this
    // worker.  The `pdlp_.initialized()` short-circuit above already
    // catches LPs with `ncol_==0` (ContestedPdlp's constructor refuses
    // to build them), but if a future refactor decouples those checks
    // — or wires Scylla directly to a model whose columns were all
    // fixed out by presolve — the downstream loops `for (j; j < ncol_)`
    // become no-ops while later index ops on `warm_start_col_value_`
    // / `modified_cost_` would be UB.  An `assert` would be a no-op
    // under `NDEBUG` (default for Release builds), so abort
    // unconditionally: corrupt rounding from an undersized model is
    // far worse than a loud crash.
    if (ncol_ == 0) {
        std::fprintf(stderr,
                     "ScyllaWorker: model has 0 columns; refusing to construct (would yield "
                     "UB on later index ops).\n");
        std::abort();
    }

    const auto& orig_cost = *problem_.col_cost;
    const auto& integrality = *problem_.integrality;
    HighsInt num_integers = 0;
    double norm_c_sq = 0.0;
    for (HighsInt j = 0; j < ncol_; ++j) {
        if (is_integer(integrality, j)) {
            ++num_integers;
        }
        norm_c_sq += orig_cost[j] * orig_cost[j];
    }
    // `ncol_ == 0` was already aborted above, so `num_integers` is the
    // only remaining graceful-exit condition (a continuous LP with no
    // integer variables — Scylla rounding has nothing to do).
    if (num_integers == 0) {
        base_.finished = true;
        return;
    }

    double norm_c = std::sqrt(norm_c_sq);
    cost_scale_ = (norm_c > 1e-15) ? std::sqrt(num_integers) / norm_c : 1.0;

    nnz_lp_ = pdlp_.nnz_lp();
    if (nnz_lp_ == 0) {
        base_.finished = true;
        return;
    }
    // Size the per-worker stale-rounds cap from the LP (R3): small
    // LPs → tight cap (PDLP is fast, forcing fresh doesn't cost much);
    // large LPs → longer cap (blocking solve is expensive, stay on the
    // snapshot longer).
    max_stale_rounds_ = compute_max_stale_rounds(nnz_lp_);

    modified_cost_ = orig_cost;
    // One cost per LP column, aux columns at 0, whatever the mode: a solve
    // writes `ncol + naux` costs, so this length is the LP's, not the
    // option's (#290 review).
    modified_cost_.resize(ncol_ + pdlp_.aux_cols().size(), 0.0);
    cuopt_ = cuopt;
    if (cuopt_) {
        // The first solve is the plain relaxation (aux costs 0, aux rows
        // relaxed) at the loose tolerance; the projections start after it.
        epsilon_ = pump::cuopt::kTolFirst;
        cuopt_alpha_ = pump::cuopt::kAlphaInit;
        cuopt_assignments_.reserve(pump::cuopt::kAssignmentRing);
        cuopt_distances_.reserve(pump::cuopt::kDistanceWindow);
        cuopt_last_rounding_.reserve(ncol_);
    } else {
        cycle_history_.reserve(pump::kCycleWindow);
    }

    // Look up this worker's variable order from the dispatch-time table.
    // Computing it here would read the live root domain and clique table —
    // see the constructor's contract (issue #99).
    assert(fpr_config_index_ >= 0 && fpr_config_index_ < static_cast<int>(var_orders.size()));
    var_order_ = &var_orders[fpr_config_index_];

    if (cut_rows != nullptr) {
        assert(cut_rows->built_over(problem));
        cut_view_ = cut_rows->view;
        cut_row_upper_ = cut_rows->storage.row_upper;
        cut_view_.row_upper = &cut_row_upper_;
    }
}

ScyllaWorker::~ScyllaWorker() = default;

void ScyllaWorker::take_fj(ScyllaWorker& retired) {
    assert(&retired.problem_ == &problem_ && &retired.exec_ == &exec_ && &retired.sink_ == &sink_);
    fj_ = std::move(retired.fj_);
}

void ScyllaWorker::drop_fj_for_test() {
    fj_.reset();
}

bool ScyllaWorker::absorb_fresh_solve(ContestedPdlp::SolveResult& result, HighsInt& iters_out,
                                      const std::vector<double>*& x_bar_ptr) {
    // Set before any early return: the solve that ends a chain (an
    // infeasible cut, #412, chiefly) is still charged.
    iters_out = result.pdlp_iters;
    if (result.status == HighsStatus::kError) {
        base_.finished = true;
        return true;
    }
    if (result.model_status == HighsModelStatus::kInfeasible) {
        base_.finished = true;
        return true;
    }
    if (iters_out == 0) {
        ++pdlp_stall_count_;
        if (pdlp_stall_count_ >= pump::kMaxPdlpStalls) {
            base_.finished = true;
            return true;
        }
    } else {
        pdlp_stall_count_ = 0;
    }
    // `value_valid`, not just non-empty: `ContestedPdlp::publish_snapshot_locked`
    // and the stale-snapshot path below both gate on it, and `x_bar` now
    // feeds value selection for every integer column (issue #121), not just
    // `cont_fallback` — an unusable-but-non-empty primal used to be a
    // cosmetic difference from `cont_fallback`'s perspective and no longer
    // is. Symmetric with those two gates rather than a new rule.
    if (result.col_value.empty() || !result.value_valid) {
        base_.finished = true;
        return true;
    }
    if (cuopt_) {
        // Until the next projection replaces it with the rounding, the
        // cuOpt warm start is this LP optimum, its aux columns at the
        // distance their current rows measure (0 on relaxed rows, where any
        // value fits).  A round that skips the projection (fast path, empty
        // rounding) then re-solves an unchanged LP from its own optimum,
        // as Mexi's pump does, so `kMaxPdlpStalls` can still retire the
        // chain; and the primal is full-length from the first solve on, so
        // `solve_locked` never drops the row duals with it.
        const std::vector<HighsInt>& aux = pdlp_.aux_cols();
        cuopt_warm_primal_.assign(result.col_value.begin(), result.col_value.end());
        for (size_t k = 0; k < aux.size(); ++k) {
            const double target = aux_row_lower_.empty() ? -kHighsInf : aux_row_lower_[(2 * k) + 1];
            cuopt_warm_primal_.push_back(
                std::isfinite(target) ? std::abs(result.col_value[aux[k]] - target) : 0.0);
        }
    }
    warm_start_col_value_ = std::move(result.col_value);
    warm_start_row_dual_ = std::move(result.row_dual);
    warm_start_valid_ = result.value_valid && result.dual_valid;
    x_bar_ptr = &warm_start_col_value_;
    return false;
}

void ScyllaWorker::advance_cuopt_projection(const std::vector<double>& x_hat,
                                            const std::vector<double>& x_bar) {
    const double feastol = problem_.feastol;
    cuopt_alpha_ *= pump::cuopt::kAlphaDecay;
    pump::cuopt::build_projection(*problem_.col_cost, x_hat, *problem_.integrality,
                                  *problem_.col_lower, *problem_.col_upper, pdlp_.aux_cols(),
                                  cuopt_alpha_, feastol, modified_cost_, aux_row_lower_);
    pump::cuopt::build_warm_primal(x_hat, x_bar, pdlp_.aux_cols(), cuopt_warm_primal_);
    epsilon_ = pump::cuopt::lp_tolerance(
        pump::cuopt::integral_fraction(x_bar, *problem_.integrality, feastol));
}

void ScyllaWorker::restart_cuopt_descent() {
    cuopt_alpha_ = pump::cuopt::kAlphaInit;
    cuopt_distances_.clear();
    cuopt_distance_next_ = 0;
}

// cuOpt's `run_fj_cycle_escape`.  Deviations (#297): effort in place of
// 3 s (`pump::cuopt::kFjEscapeSeconds`), capped by what is left of the
// worker's budget; FJ's patience is that budget, as in ruin-and-repair's
// repair, where cuOpt exits after 5000 non-improving local minima; and
// `FjWorker` reports only feasible points, so an escape that finds none
// leaves the rounding as it was, where cuOpt takes FJ's last assignment when
// the rounding is still in the ring, and the cycle check that follows then
// perturbs it.  FJ runs with its objective, as cuOpt's escape does
// (`feasibility_run = false`), under no cutoff unless the objective cut is
// finite (#413, `run_cuopt_fj`).  Like cuOpt's pump, the
// worker keeps one FJ (#323), but each escape resets it to a fresh search,
// so its constraint weights start fresh, where cuOpt's carry over between
// escapes and are damped to `max(10, round(w / 10))` after each
// (`restart_fp`).  The escape is also
// bounded by the attempt's slice (`cap`), as the rounding is: FJ is held to
// the escape's budget (#309, `FjWorker::hold_to_budget`), so it searches
// that much past its setup (two passes over FJ's nonzeros) and stops within
// one FJ step of it; an empty slice skips it.  Its effort counts toward Scylla's
// staleness like the pump's own: with a patience option set, a fruitless
// escape on a small model can retire the chain.
AttemptResult ScyllaWorker::run_cuopt_fj_escape(std::vector<double>& x_hat, size_t cap) {
    return run_cuopt_fj(x_hat,
                        std::min(cap, static_cast<size_t>(pump::cuopt::kFjEscapeSeconds *
                                                          ruin_repair::kRepairEffortPerSecond)),
                        /*hold_to_budget=*/true);
}

// cuOpt's `test_fj_feasible`.  Deviations (#298): cuOpt runs FJ on every
// failed rounding for 0.2 of the round's time; here FJ keeps upstream's
// callback period (it is not held to its budget, #309), so it cannot stop
// before `kFjCallbackEffort`, which on a small model is many rounds' worth;
// the share accrues as a credit and one FJ run spends it once it reaches
// that floor, from the failed rounding at hand.  FJ runs with its objective
// (`FjWorker` has no feasibility-only mode), where cuOpt sets
// `feasibility_run`; its constraint weights start fresh each run, as in the
// escape.  A failed FJ leaves the rounding, as cuOpt restores it.
AttemptResult ScyllaWorker::run_cuopt_failed_rounding_fj(std::vector<double>& x_hat,
                                                         size_t round_effort, size_t cap) {
    cuopt_fj_credit_ += static_cast<size_t>(pump::cuopt::kFailedRoundingFjRatio *
                                            static_cast<double>(round_effort));
    if (cuopt_fj_credit_ < kFjCallbackEffort) {
        return {};
    }
    const AttemptResult result =
        run_cuopt_fj(x_hat, std::min(cap, cuopt_fj_credit_), /*hold_to_budget=*/false);
    cuopt_fj_credit_ -= std::min(cuopt_fj_credit_, result.effort);
    return result;
}

AttemptResult ScyllaWorker::run_cuopt_fj(std::vector<double>& x_hat, size_t budget,
                                         bool hold_to_budget) {
    budget =
        std::min(budget, base_.total_budget - std::min(base_.total_budget, base_.total_effort));
    if (budget == 0) {
        return {};
    }
    WorkerTrace trace = trace_;
    trace.effort_base = trace_.at(base_.total_effort);
    const auto seed = static_cast<uint32_t>(rng_());
    // The objective cut (#413): FJ's cutoff row at this round's level, so a
    // point FJ reports, and offers, meets the cut.  FJ takes a row as met
    // within `feastol`, which near a zero objective is wider than the cut's
    // margin and would admit the incumbent's own value, so the row sits
    // `feastol` below the level: what FJ accepts is at most the level.  FJ's
    // cutoff carries the offset and the level does not; `+inf` without a
    // cut, as before, which covers a model with no cost: its LP has no cut
    // row, so the level is never finite and FJ, which would add no row
    // either, gets no cutoff.  The level is the one the round read before its solve,
    // so a peer's improvement since reaches FJ next round.  FJ's
    // model has its cutoff row from construction or never, so the model is
    // built once more when the cut first becomes finite, a recorded reading:
    // the best only falls, so the cut stays finite after that and every
    // later run moves the row's bound in place.
    const double cutoff = cut_level_ - problem_.feastol + problem_.offset;
    if (fj_ && fj_->has_finite_cutoff() == std::isfinite(cutoff)) {
        fj_->reset(x_hat, seed, budget, std::numeric_limits<size_t>::max(), trace, cutoff);
    } else {
        fj_ = std::make_unique<FjWorker>(problem_, exec_, sink_, budget,
                                         std::numeric_limits<size_t>::max(), seed, x_hat, trace,
                                         cutoff);
    }
    fj_->hold_to_budget(hold_to_budget);
    const AttemptResult result = fj_->run_attempt(budget);
    base_.total_effort += result.effort;
    base_.effort_since_improvement += result.effort;
    if (!fj_->best_found().empty()) {
        x_hat = fj_->best_found();
    }
    if (result.found_improvement) {
        note_improvement();
    }
    return result;
}

// The full cost (iters x nnz) to the attempt, so the runner's budget sees
// the aggregate work; the amortised cost (÷ pdlp_sharers) to the worker's own
// counters, its fair share of a shared PDLP (in full with one of its own,
// #410).
size_t ScyllaWorker::charge_pdlp(HighsInt iters, AttemptResult& attempt) {
    const size_t actual_effort = static_cast<size_t>(iters) * nnz_lp_;
    const size_t local_effort = actual_effort / static_cast<size_t>(pdlp_sharers_);
    base_.total_effort += local_effort;
    base_.effort_since_improvement += local_effort;
    attempt.effort += actual_effort;
    return actual_effort;
}

void ScyllaWorker::note_improvement() {
    base_.reset_staleness();
    if (improvement_gen_ != nullptr) {
        improvement_gen_->fetch_add(1, std::memory_order_relaxed);
    }
    restart_cuopt_descent();
    if (cut_level_ < kHighsInf) {
        ++cut_improvements_;
    }
}

double ScyllaWorker::objective_cut_level() {
    if (!pdlp_.has_objective_cut()) {
        return kHighsInf;
    }
    // cuOpt's `save_solution_and_add_cutting_plane`: the objective less
    // `max(|0.001 obj|, OBJECTIVE_EPSILON)`, on the solver objective `c.x`,
    // which `add_cutting_plane_at_objective` puts on the row's right-hand
    // side.  The pool's best carries the view's offset and the row does not,
    // so the offset comes off before the margin is taken.
    const double best = sink_.best_objective();
    if (!std::isfinite(best)) {
        return kHighsInf;
    }
    const double obj = best - problem_.offset;
    return obj - std::max(std::abs(pump::cuopt::kCutRelativeMargin * obj),
                          pump::cuopt::kCutAbsoluteMargin);
}

// cuOpt's order within a descent (`run_single_fp_descent`, `restart_fp`):
// the projection's distance is recorded before the rounding; an infeasible
// rounding enters the ring, checked first when alpha has settled.  On either
// cycle the restart runs the FJ escape from the rounding, perturbs the
// result if it is in the ring, records it there and clears the distances.
// A feasible rounding ends cuOpt's
// descent, and its next one starts from `reset()`: alpha back to its start,
// the distances cleared.  Here the pump goes on instead, so the round that
// improved the incumbent has already restarted the descent
// (`restart_cuopt_descent`) and skips the detectors; a feasible rounding
// that improved nothing could be pulled back to forever, so it is handled
// as an infeasible one (#295 review).  Recorded readings: a fresh round
// only (stale rounds advance no pump state); the integral-LP fast path ends
// the round before this, as it does for Mexi's cycle window; the first
// projection has no rounding to measure against, so its distance is not
// recorded.
AttemptResult ScyllaWorker::handle_cuopt_cycles(std::vector<double>& x_hat,
                                                const std::vector<double>& x_bar, bool improved,
                                                size_t cap) {
    namespace cu = pump::cuopt;
    const auto& integrality = *problem_.integrality;
    AttemptResult escape{};
    if (!improved) {
        bool distance_cycle = false;
        if (!cuopt_last_rounding_.empty()) {
            const double d = cu::int_l1_distance(x_bar, cuopt_last_rounding_, integrality);
            distance_cycle = cu::distance_cycle(cuopt_distances_, d);
            cu::ring_push(cuopt_distances_, cuopt_distance_next_, cu::kDistanceWindow, d);
        }
        uint64_t h = cu::assignment_hash(x_hat, integrality);
        bool assignment_cycle = false;
        if (!distance_cycle) {
            assignment_cycle =
                cu::assignment_check_due(cuopt_alpha_) && cu::in_ring(cuopt_assignments_, h);
            cu::ring_push(cuopt_assignments_, cuopt_assignment_next_, cu::kAssignmentRing, h);
        }
        if (distance_cycle || assignment_cycle) {
            escape = run_cuopt_fj_escape(x_hat, cap);
            // The cycle persists when the escape's result is in the ring:
            // always when it left an assignment cycle's rounding as it was,
            // which has just been pushed.
            h = cu::assignment_hash(x_hat, integrality);
            if (cu::in_ring(cuopt_assignments_, h)) {
                cu::perturb(x_hat, integrality, *problem_.col_lower, *problem_.col_upper, rng_);
                h = cu::assignment_hash(x_hat, integrality);
            }
            cu::ring_push(cuopt_assignments_, cuopt_assignment_next_, cu::kAssignmentRing, h);
            cuopt_distances_.clear();
            cuopt_distance_next_ = 0;
        }
    }
    cuopt_last_rounding_.assign(x_hat.begin(), x_hat.end());
    return escape;
}

HeuristicResult ScyllaWorker::round_x_bar(const std::vector<double>& x_bar, size_t budget) {
    const auto& named = kFprConfigs[fpr_config_index_];
    FprConfig cfg{};
    cfg.max_effort = budget;
    cfg.cont_fallback = x_bar.data();
    // The cuOpt projection rounds with repair on every chain; the
    // variable strategy stays the chain's own.
    cfg.mode = cuopt_ ? FrameworkMode::kDfsrep : named.mode;
    cfg.strategy = &named.strat;
    // Algorithm 1.1 line 12 (issue #121): x_hat = fix-and-propagate(x_bar).
    // Every `kFprConfigs` entry now uses an LP-consuming value strategy
    // (ValStrategy::kLp) that reads this. The variable *order* stays
    // x_bar-free — `var_order_` is precomputed once per dispatch on the
    // dispatching thread (`scylla::build_setup`,
    // `compute_var_order(..., nullptr)`), because a per-iteration
    // fractionality order would call back into var-order computation
    // from inside the parallel pump loop, reintroducing the
    // clique-table-vs-addIncumbent race issue #99 fixed. A deliberate
    // deviation from the paper's ideal (line 11's variable ranking is,
    // in principle, also a function of x_bar), not an oversight.
    //
    // `fpr_core` indexes `lp_ref[j]` up to `ncol_` with no bounds check
    // of its own (issue #121 review): both `x_bar_ptr` sources in
    // `run_attempt` — `warm_start_col_value_` from a fresh PDLP solve and a
    // peer's published `Snapshot::col_value` on the stale path — are built
    // from the same LP as `ncol_`, so this should never fire, but a
    // short vector here would otherwise read out of bounds silently in
    // a Release build.
    assert(x_bar.size() == static_cast<size_t>(ncol_) &&
           "x_bar must be exactly ncol_ long — every fpr_core column read is unguarded");
    cfg.lp_ref = x_bar.data();
    cfg.precomputed_var_order = var_order_->data();
    cfg.precomputed_var_order_size = static_cast<HighsInt>(var_order_->size());
    cfg.scratch = &fpr_scratch_;

    // No pool restart is pulled here: `fpr_attempt` has no seed
    // parameter to feed one to (issue #122 removed it — the propagation
    // engine's own state is never read before Phase 2/2.5 overwrite it,
    // on every path). Before that removal, this call already avoided
    // pulling one deliberately (issue #121), since a restart would have
    // overridden `cfg.lp_ref`'s reference point and silently re-severed
    // line 12 above whenever the pool was non-empty. Either way, the
    // removed `sink_.get_restart(rng_, restart_buf_)` call also drew
    // from `rng_` whenever the pool was non-empty (a roll, two parent
    // indices, up to `ncol` crossover coin flips — see
    // `SolutionPool::get_restart`), so this chain's RNG stream moves
    // from the point of removal onward, independent of and in addition
    // to the shift from #122's seeding-block deletion.
    //
    // The objective cut (#415): with a finite level the rounding's
    // constraint set carries it, so a rounding FPR calls feasible (its
    // closing re-check, and `greedy_1opt` after it, run over every row of
    // the view) meets the cut, and one the cut excludes comes back failed,
    // which the pump advances on as any failed rounding.  The row sits
    // `feastol` below the level, as FJ's cutoff does (`run_cuopt_fj`): FPR
    // takes a row as met within `feastol`, which near a zero objective is
    // wider than the cut's margin and would admit the incumbent's own value.
    // At `+inf` the model's view, so the draws are as without the cut.
    const ProblemView* view = &problem_;
    if (cut_level_ < kHighsInf && !cut_row_upper_.empty()) {
        cut_row_upper_.back() = cut_level_ - problem_.feastol;
        view = &cut_view_;
        cfg.sorted_row = cut_view_.nrow - 1;
    }
    return fpr_attempt(*view, exec_.deadline, cfg, rng_, 0);
}

// Cognitive complexity above the threshold of 25 even with `round_x_bar` split out (#411).  Kept
// whole otherwise: one feasibility-pump chain iteration (Mexi
// et al. Alg 1.1) plus the stale-snapshot fallback that keeps N-1 workers productive. Decomposing
// it would move work across a worker's inner loop, and the closeout takes no unmeasured performance
// risk; the standards also rank fidelity to the reference algorithm above mechanical extraction.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
AttemptResult ScyllaWorker::run_attempt(size_t attempt_budget) {
    if (base_.finished) {
        return {};
    }

    const std::vector<HighsInt>& ar_start = *problem_.ar_start;
    const std::vector<HighsInt>& ar_index = *problem_.ar_index;
    const std::vector<double>& ar_value = *problem_.ar_value;
    const auto& integrality = *problem_.integrality;
    const auto& orig_cost = *problem_.col_cost;
    const auto& row_lower = *problem_.row_lower;
    const auto& row_upper = *problem_.row_upper;

    AttemptResult attempt{};

    while (attempt.effort < attempt_budget && !base_.exhausted()) {
        // The wall-clock deadline is enforced by the outer loop between
        // attempts and by the `past_deadline()` guard below (issue #114).
        // The PDLP solve's own limit is no longer derived from that read:
        // it is taken inside `ContestedPdlp`'s lock, because a value
        // computed here is stale by the length of the peer solve this
        // worker may then block behind (issue #117).
        if (improvement_gen_ != nullptr) {
            uint64_t gen = improvement_gen_->load(std::memory_order_relaxed);
            if (gen != last_seen_gen_) {
                last_seen_gen_ = gen;
                base_.reset_staleness();
            }
        }
        if (base_.stale()) {
            base_.finished = true;
            break;
        }

        // `K_` was historically bumped here (before the solve path).  A
        // stale round uses a peer's x_bar and does not correspond to
        // this worker's paper-defined pump iteration, so we now advance
        // `K_` only on fresh rounds — see the guarded block near the
        // end of this loop where cycle_history_, alpha_K_, and
        // modified_cost_ are also only updated when `fresh`.

        if (exec_.past_deadline()) {
            base_.finished = true;
            break;
        }

        // Issue #76: overlap FPR rounding with PDLP solves.  Try to grab
        // the PDLP mutex non-blockingly.  If successful, run a fresh
        // solve (publishes the snapshot on the way out).  If contended,
        // fall back to the most-recent published snapshot so the worker
        // still produces useful FPR work while another chain holds the
        // mutex.  After kMaxStaleRounds consecutive stale iterations we
        // force a blocking solve() to guarantee forward progress.
        bool fresh = false;
        HighsInt iters_this_round = 0;
        // x_bar_source refers to whichever vector we round against this
        // iteration: either our freshly-updated warm-start (fresh path)
        // or the current stale snapshot's col_value.
        const std::vector<double>* x_bar_ptr = nullptr;

        const bool must_force_fresh = consecutive_stale_rounds_ >= max_stale_rounds_;
        // The cuOpt projection warm-starts from the last rounding (with its
        // aux distances), not from the last LP point.
        const std::vector<double>& warm_primal =
            cuopt_ ? cuopt_warm_primal_ : warm_start_col_value_;
        // The objective cut (#412), read once a round: `+inf` before the
        // first incumbent or with the option off.  At or below a level a
        // solve on this LP proved infeasible, no point can improve, so the
        // chain stops before solving; a rebuilt worker stops the same way,
        // at no effort, which is what retires its slot.  A round after a
        // cheap stale skip keeps the last read unless it is forced fresh: a
        // run of skips is at most `max_stale_rounds_` long and ends in a
        // forced solve, which reads again, so rounds that do nothing take no
        // pool lock.  A solve under an older read loses nothing a peer has
        // seen, as the instance keeps the lowest level in effect.
        if (!skipped_last_round_ || must_force_fresh) {
            cut_level_ = objective_cut_level();
        }
        skipped_last_round_ = false;
        if (cut_level_ <= pdlp_.cut_infeasible_at()) {
            base_.finished = true;
            break;
        }
        const ContestedPdlp::RowBounds rows{aux_row_lower_, cut_level_};
        if (must_force_fresh) {
            // Blocking path: either no one is solving (we take the
            // mutex immediately) or we wait behind one worker.  This
            // guarantees every worker eventually sees a fresh solve
            // for its *own* modified_cost_, preventing a pathological
            // "live on a stale snapshot that never matches my objective"
            // regime.
            auto solve_res = pdlp_.solve(modified_cost_, warm_primal, warm_start_row_dual_,
                                         warm_start_valid_, epsilon_, rows);
            if (absorb_fresh_solve(solve_res, iters_this_round, x_bar_ptr)) {
                static_cast<void>(charge_pdlp(iters_this_round, attempt));
                break;
            }
            fresh = true;
            // `solve()` also publishes a fresh snapshot via
            // `run_locked_with_accounting`; keep stale_snapshot_ in step
            // and update `last_seen_snapshot_gen_` so the identity check
            // in the stale path next round compares against this fresh
            // generation, not a stale one.
            stale_snapshot_ = pdlp_.latest_snapshot();
            if (stale_snapshot_) {
                last_seen_snapshot_gen_ = stale_snapshot_->generation;
            }
        } else {
            auto try_res =
                pdlp_.try_solve_or_snapshot(modified_cost_, warm_primal, warm_start_row_dual_,
                                            warm_start_valid_, epsilon_, rows);
            if (try_res.fresh) {
                if (absorb_fresh_solve(try_res.solve, iters_this_round, x_bar_ptr)) {
                    static_cast<void>(charge_pdlp(iters_this_round, attempt));
                    break;
                }
                fresh = true;
                // Sync stale_snapshot_ to the snapshot this solve just
                // published so the next iteration's "same generation?"
                // check correctly recognises it; otherwise the first
                // stale round after our own fresh solve would round
                // against our own just-published result — wasted FPR
                // work.  Flagged by review R2.
                stale_snapshot_ = pdlp_.latest_snapshot();
                if (stale_snapshot_) {
                    last_seen_snapshot_gen_ = stale_snapshot_->generation;
                }
            } else {
                // Stale path: round against the most-recent published
                // snapshot.  If no snapshot is available yet (cold
                // start before any solve completed) or the snapshot is
                // identical to the one we last consumed, skip this
                // iteration cheaply — nothing new to round.
                auto snap = try_res.stale_snapshot;
                if (!snap || !snap->value_valid || snap->col_value.empty()) {
                    // No cache yet.  Count this as a stale round so we
                    // hit kMaxStaleRounds and force a blocking solve().
                    ++consecutive_stale_rounds_;
                    ++stale_rounds_;
                    // Tiny effort charge so the outer budget loop keeps
                    // moving; mirrors the "nominal 1 unit" convention
                    // used in opportunistic_runner.
                    base_.total_effort += 1;
                    base_.effort_since_improvement += 1;
                    attempt.effort += 1;
                    skipped_last_round_ = true;
                    continue;
                }
                if (snap->generation == last_seen_snapshot_gen_) {
                    // Nothing new since last iteration — count toward
                    // the stale-round cap but don't do duplicate work.
                    // Compare by generation rather than `shared_ptr`
                    // address: a freed Snapshot's heap slot can be
                    // recycled by the allocator, giving two distinct
                    // publications the same `.get()` value, but
                    // generations are strictly monotonic per
                    // `ContestedPdlp` instance and cannot collide.
                    ++consecutive_stale_rounds_;
                    ++stale_rounds_;
                    base_.total_effort += 1;
                    base_.effort_since_improvement += 1;
                    attempt.effort += 1;
                    skipped_last_round_ = true;
                    continue;
                }
                stale_snapshot_ = snap;
                last_seen_snapshot_gen_ = snap->generation;
                fresh = false;
                // Do NOT overwrite this worker's warm_start_ — we only
                // round, we don't update our own PDLP state.  The next
                // blocking solve() will still use the last warm-start
                // this worker personally got back from PDLP.
                x_bar_ptr = &snap->col_value;
            }
        }

        if (fresh) {
            ++fresh_solves_;
            consecutive_stale_rounds_ = 0;
        } else {
            ++stale_rounds_;
            ++consecutive_stale_rounds_;
        }

        // Split PDLP effort accounting:
        //  - attempt.effort gets the FULL cost (iters * nnz) so the outer
        //    run_opportunistic_loop budget check sees
        //    actual aggregate work and stops on time.
        //  - Per-worker counters (base_.total_effort,
        //  base_.effort_since_improvement)
        //    get the amortized cost (÷ pdlp_sharers) so each worker's
        //    staleness threshold reflects its fair share of the serialized
        //    PDLP pipeline rather than the full cost.  With a PDLP of its
        //    own (#410) the worker is its only sharer and is charged in full.
        //
        // Stale rounds contribute zero PDLP effort (no iters were run)
        // but the downstream FPR attempt still consumes effort and is
        // charged below.
        const size_t actual_effort = charge_pdlp(iters_this_round, attempt);

        const auto& x_bar = *x_bar_ptr;
        // `start_from`'s point belongs to the first fresh round alone
        // (#411), even one the fast path below ends.
        std::vector<double> start = fresh ? std::exchange(start_point_, {}) : std::vector<double>{};

        // Fast path: PDLP solution already MIP-feasible.
        {
            bool mip_feasible = true;
            const double feastol = problem_.feastol;
            for (HighsInt j = 0; j < ncol_; ++j) {
                if (!is_integer(integrality, j)) {
                    continue;
                }
                if (std::abs(x_bar[j] - std::round(x_bar[j])) > feastol) {
                    mip_feasible = false;
                    break;
                }
            }
            if (mip_feasible) {
                for (HighsInt i = 0; i < nrow_; ++i) {
                    double lhs = 0.0;
                    for (HighsInt k = ar_start[i]; k < ar_start[i + 1]; ++k) {
                        lhs += ar_value[k] * x_bar[ar_index[k]];
                    }
                    if (lhs > row_upper[i] + feastol || lhs < row_lower[i] - feastol) {
                        mip_feasible = false;
                        break;
                    }
                }
            }
            if (mip_feasible) {
                const double obj = problem_.objective(x_bar);
                // Incumbent improvement, not mere MIP-feasibility (#111)
                // and not mere pool acceptance (#116).  The `continue`
                // stays unconditional: an integral x_bar means this pump
                // round is done either way, and the peer broadcast below
                // is a *productivity* signal, so an offer that moved
                // nothing must not clear anyone's staleness — 367,801
                // acceptances against 374 incumbent improvements over
                // #113's 233 instances is how far apart the two are here.
                // `effort_at`: the worker's own amortised counter, already
                // charged for everything spent up to this point in the
                // attempt (the PDLP solve and any preceding rounding).
                if (sink_.offer(obj, x_bar, trace_, trace_.at(base_.total_effort))
                        .improved_incumbent) {
                    note_improvement();
                    attempt.found_improvement = true;
                }
                continue;
            }
        }

        HeuristicResult rounded;
        const bool from_start = !start.empty();
        if (from_start) {
            // `start_from`'s point stands in for this round's rounding
            // (#411): it costs nothing and is not offered, since
            // `found_feasible` stays false; the pump advances on it below.
            rounded.solution = std::move(start);
        } else {
            const size_t remaining_budget =
                std::min(attempt_budget - std::min(attempt_budget, attempt.effort),
                         base_.total_budget - std::min(base_.total_budget, base_.total_effort));
            if (remaining_budget == 0) {
                break;
            }
            rounded = round_x_bar(x_bar, remaining_budget);
            base_.total_effort += rounded.effort;
            base_.effort_since_improvement += rounded.effort;
            attempt.effort += rounded.effort;
        }

        // Same as the fast path above: short-circuit leaves `offer`
        // called on exactly the results it was called on before (#111).
        const bool rounding_improved =
            rounded.found_feasible && !rounded.solution.empty() &&
            sink_.offer(rounded.objective, rounded.solution, trace_, trace_.at(base_.total_effort))
                .improved_incumbent;
        if (rounding_improved) {
            note_improvement();
            attempt.found_improvement = true;
        }

        // Degenerate guard only (issue #155).  A *failed* rounding now
        // carries its point — `fpr_attempt` hands back the complete
        // integer assignment Sect. 2.3 says fix-and-propagate always
        // produces — and skipping the round on it is exactly what stopped
        // this chain advancing: Algorithm 1.1 runs lines 14-16 (cycling /
        // perturb, the alpha_K decay, the objective blend, ++K) on
        // `x_hat` with no branch that discards an infeasible one, and a
        // feasibility pump is *defined* by being pulled toward the rounded
        // point whether or not it is feasible.  Without that, the next
        // round re-solved a byte-identical LP from the same warm start.
        // What is left here is the `ncol == 0 || nrow == 0` short-circuit
        // in `fpr_attempt`, which `x_hat`'s unguarded column reads below
        // would otherwise walk off.
        if (rounded.solution.empty()) {
            continue;
        }

        auto& x_hat = rounded.solution;

        // Pump-state advance is guarded by `fresh`: a stale round
        // rounds against a peer worker's x_bar and does not
        // correspond to this chain's paper-defined pump iteration.
        // Decaying `alpha_K_`, bumping `K_`, rewriting
        // `modified_cost_`, and overwriting our cycle slot on stale
        // rounds would drift this chain's schedule away from the
        // paper's semantics.  Effort accounting for the FPR rounding
        // is still charged above regardless, so the outer budget
        // still stops on time.  (R2 flagged this; user-directed in
        // review round 3.)
        if (fresh && cuopt_) {
            // cuOpt's order: FJ on a failed rounding first; a point it
            // offers that improves ends the descent as an improving
            // rounding does, so the detectors are skipped.
            bool improved = rounding_improved;
            // Not on a start point: it is no rounding, and FJ from it could
            // offer it.  A recorded reading (#411): that round's solve earns
            // no FJ credit either, as it is not a failed rounding's.
            if (!rounded.found_feasible && !from_start) {
                const AttemptResult fj = run_cuopt_failed_rounding_fj(
                    x_hat, actual_effort + rounded.effort,
                    attempt_budget - std::min(attempt_budget, attempt.effort));
                attempt.effort += fj.effort;
                attempt.found_improvement = attempt.found_improvement || fj.found_improvement;
                improved = improved || fj.found_improvement;
            }
            const AttemptResult escape = handle_cuopt_cycles(
                x_hat, x_bar, improved, attempt_budget - std::min(attempt_budget, attempt.effort));
            attempt.effort += escape.effort;
            attempt.found_improvement = attempt.found_improvement || escape.found_improvement;
            advance_cuopt_projection(x_hat, x_bar);
            ++K_;
        } else if (fresh) {
            if (pump::detect_cycling(cycle_history_, x_hat, integrality, ncol_)) {
                pump::perturb(x_hat, integrality, *problem_.col_lower, *problem_.col_upper, rng_);
            }
            // Cycle-history invariant (Mexi 2023 Algorithm 1.1, line 13):
            // `cycle_history_` is a ring buffer of size at most
            // `kCycleWindow`, indexed implicitly by `K_`.  The indexing
            // rule lives in `pump::record_cycle_entry`: `K_` is the count
            // of fresh rounds already recorded at the point of the write
            // (`++K_` happens after it), so the incoming iterate replaces
            // the oldest entry at `K_ % kCycleWindow` once the buffer is
            // full; before that we just push_back.  It used to be written
            // at `(K_ - 1) % kCycleWindow` here, which overwrote the
            // *newest* entry at the first wrap (#126) — a defect the size
            // check below cannot see, since the size stays correct.
            // Crucially, both `K_` AND `cycle_history_` are mutated only
            // inside this `fresh` block — stale rounds (from issue #76's overlap
            // refactor and commit 0c29d86's pump-state freeze) skip
            // both, so the invariant
            //
            //     cycle_history_.size() == min(K_, kCycleWindow)
            //
            // holds across stale rounds without any extra bookkeeping.
            //
            // One pre-write check is enough — the slot-write + ++K_
            // mechanics make the post-condition automatic, so the
            // historical post-write assert here was redundant
            // (R2-10 round-4 review).  Release-safe abort matches
            // `b4dd29d` (in_flight) and `231a77e` (ncol_==0) so all
            // three structural invariants share the same defensive
            // style: `assert` is a no-op under `NDEBUG` (default for
            // `-DCMAKE_BUILD_TYPE=Release`), and silently corrupted
            // cycling detection would mask the very pump-state bug
            // this guard exists to catch (R3-8 round-4 review).
            // `std::abort()` skips RAII on sibling worker threads and
            // any in-flight cuPDLP GPU state — the OS reclaims those
            // on process exit, and "die loud" is the correct response
            // to a structural invariant violation (R2-5 round-5).
            const int expected_size = std::min(K_, pump::kCycleWindow);
            if (std::cmp_not_equal(cycle_history_.size(), expected_size)) {
                std::fprintf(stderr,
                             "ScyllaWorker: cycle_history invariant violated "
                             "(size=%zu, expected=%d, K_=%d). Pump state corruption — "
                             "aborting.\n",
                             cycle_history_.size(), expected_size, K_);
                std::abort();
            }
            pump::record_cycle_entry(cycle_history_, K_, x_hat);

            alpha_K_ *= pump::kAlpha;
            pump::compute_pump_objective(orig_cost, x_hat, x_bar, integrality, *problem_.col_lower,
                                         *problem_.col_upper, alpha_K_, cost_scale_, ncol_,
                                         modified_cost_);
            epsilon_ = std::max(pump::kBeta * epsilon_, pump::kEpsilonFloor);
            ++K_;
        }
    }

    return attempt;
}
