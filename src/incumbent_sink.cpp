#include "incumbent_sink.h"

#include "io/HighsIO.h"
#include "lp_data/HighsCallback.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "util/HighsCDouble.h"

#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// Process-global dispatch counter (issue #106).
//
// `(name, dispatch)` has to identify one dispatch uniquely, and a per-sink
// counter cannot do it: `run_sequential` builds one sink for a whole
// presolve chain while `fpr_lp` builds a fresh one per dive dispatch, so a
// per-sink counter would stamp every dive `0`.  A process-global counter
// also survives the nested `HighsMipSolver` instances RENS/RINS run their
// sub-MIPs on, whose presolve chains would otherwise restart the numbering
// inside an enclosing solve's log.
//
// Ids are therefore neither dense nor zero-based within any one solve, and
// nothing may assume they are — `bench/parse_highs_log.py` groups by the
// pair and never by position.
std::atomic<uint64_t> g_next_dispatch_id{0};

// The `kChain` name a solution-source tag belongs to.
//
// A second spelling of the same pairing `mode_dispatch.cpp`'s `kChain`
// already holds — deliberately, because the sink is handed the tag and not
// the name, and `set_source`'s signature is fixed by its caller.  The
// pairing is pinned from the outside instead of from a shared table:
// `tests/test_heursol_trace.cpp` checks that every `[HeurSol] name=` in a
// solve is one the same log's `[Heur] name=` lines announced, which fails
// if either side drifts.
const char* name_for_source(int source) {
    switch (source) {
        case kSolutionSourceFJ:
            return "fj";
        case kSolutionSourceFPR:
            return "fpr";
        case kSolutionSourceLocalMIP:
            return "local_mip";
        case kSolutionSourceScylla:
            return "scylla";
        case kSolutionSourceRuin:
            return "ruin";
        case kSolutionSourceRecombine:
            return "recombine";
        case kSolutionSourceFprLp:
            return "fpr_lp";
        default:
            // Reachable only for the generic `kSolutionSourceHeuristic` tag
            // a presolve sink is constructed with, which is replaced by
            // `set_source` before any worker runs — so no offer is made
            // under it on any current path.  Named rather than asserted:
            // an unattributed trace line is a better failure than a crash
            // in an observability path.
            return "unknown";
    }
}

}  // namespace

HighsObjective highs_objective(std::span<const double> cost, const std::vector<double>& solution) {
    HighsCDouble obj = 0;
    double magnitude = 0.0;
    for (size_t i = 0; i != cost.size(); ++i) {
        obj += static_cast<HighsCDouble>(cost[i]) * solution[i];
        magnitude += std::abs(cost[i] * solution[i]);
    }
    return {.value = static_cast<double>(obj), .magnitude = magnitude};
}

double highs_bound(const HighsMipSolver& mipsolver) {
    const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    return mipdata.incumbent.empty() ? kHighsInf : mipdata.upper_bound;
}

double pool_objective(const HighsMipSolver& mipsolver, const std::vector<double>& x) {
    const HighsLp& model = *mipsolver.model_;
    double obj = model.offset_;
    for (HighsInt j = 0; j < model.num_col_; ++j) {
        obj += model.col_cost_[j] * x[j];
    }
    return obj;
}

bool crush_feasible(HighsMipSolver& mipsolver, const std::vector<double>& point,
                    std::vector<double>& crushed, double& objective) {
    const HighsLp& model = *mipsolver.model_;
    crushed = mipsolver.mipdata_->postSolveStack.getReducedPrimalSolution(point);
    MipViolation violation{};
    HighsCDouble quad_objective = 0.0;
    if (crushed.size() != static_cast<size_t>(model.num_col_) ||
        !mipsolver.solutionFeasible(&model, crushed, nullptr, violation, quad_objective)) {
        return false;
    }
    objective = static_cast<double>(quad_objective);
    return true;
}

RadiusMode radius_mode(const HighsMipSolver& mipsolver) {
    return static_cast<RadiusMode>(mipsolver.options_mip_->mip_heuristic_pool_radius);
}

std::string pool_fields(const HighsMipSolver& mipsolver, SolutionPool& pool) {
    std::vector<SolutionPool::EntryRef> refs;
    pool.entry_refs(refs);
    std::string origins;
    for (const SolutionPool::EntryRef& ref : refs) {
        origins += mipsolver.mipdata_->solutionSourceToString(ref.source);
    }
    const SolutionPool::Diversity spread = pool.diversity();
    return highsFormatToString(
        "members=%d best=%.17g origins=%s ints=%d radius=%d widened=%d narrowed=%d mean_dist=%.6g "
        "cap=%d mode=%d",
        static_cast<int>(refs.size()), refs.empty() ? kHighsInf : refs.front().objective,
        origins.c_str(), spread.num_integers, spread.radius, spread.widened, spread.narrowed,
        spread.mean_distance, spread.capacity, static_cast<int>(spread.mode));
}

bool callback_sees_all(const HighsMipSolver& mipsolver) {
    return !mipsolver.submip && mipsolver.callback_->user_callback &&
           mipsolver.callback_->active[kCallbackMipSolution] != 0;
}

HighsSink::HighsSink(HighsMipSolver& mipsolver, int source)
    : SolutionSink(make_solution_pool(mipsolver.model_->integrality_, radius_mode(mipsolver)),
                   source),
      mipsolver_(mipsolver) {
    // Seed the pool with the current incumbent, straight into the pool
    // rather than through `offer`: it came from HiGHS, so re-submitting it
    // would be pointless work, and it is the pool's initial state, not an
    // offer from a heuristic — there is no dispatch yet and so no
    // staleness counter for the verdict to feed, and it must not be
    // counted as production by anything.  Reads the live
    // `mipdata->incumbent`, which is legal only because every sink is
    // constructed on the solving thread before any worker starts;
    // workers read the dispatch snapshot instead (`ProblemView::incumbent`,
    // issue #98).  Tagged with the generic kSolutionSourceHeuristic so
    // nothing downstream misattributes it.  With a radius not one without a
    // bound, which HiGHS never accepted: the generic copy would outlast its
    // finder's and refuse one found again as a twin (#445).
    const std::vector<double>& incumbent = mipsolver.mipdata_->incumbent;
    if (!incumbent.empty() && (!pool_->has_radius() || highs_bound(mipsolver) < kHighsInf)) {
        static_cast<void>(pool_->try_add(pool_objective(mipsolver, incumbent), incumbent,
                                         kSolutionSourceHeuristic));
    }

    // Constructing a sink opens a dispatch: `fpr_lp` builds one per dive
    // and never calls `set_source`, so this is that path's only boundary.
    begin_dispatch(source);
}

HighsSink::HighsSink(HighsMipSolver& mipsolver, std::shared_ptr<SolutionPool> pool, int source)
    : SolutionSink(std::move(pool), source), mipsolver_(mipsolver) {
    begin_dispatch(source);
}

void HighsSink::log_pool(const char* at) {
    const HighsLogOptions& log_options = mipsolver_.options_mip_->log_options;
    if (*log_options.log_dev_level >= kHighsLogDevLevelVerbose) {
        highsLogDev(log_options, HighsLogType::kVerbose, "[Pool] at=%s submip=%d %s\n", at,
                    static_cast<int>(mipsolver_.submip), pool_fields(mipsolver_, *pool_).c_str());
    }
}

void HighsSink::begin_dispatch(int source) {
    source_ = source;
    dispatch_name_ = name_for_source(source);
    dispatch_id_ = g_next_dispatch_id.fetch_add(1, std::memory_order_relaxed);
    // Same clock as `EffortLedger::now_s()` — the solver's own
    // `HighsMipSolver::timer_`, not a raw `steady_clock` — so `[HeurSol]
    // wall_ms` shares an origin with `[Heur] start_s` and with HiGHS's own
    // display-line time column.  It is not monotonic (`HighsTimer` bottoms
    // out in `high_resolution_clock`, which libstdc++ aliases to
    // `system_clock`), so `wall_ms` may come out negative; the bench parser
    // accepts the sign rather than dropping the sample.
    dispatch_start_s_ = mipsolver_.timer_.read();
    // Read here, where no worker runs.  The callback's registration does
    // not change during a solve.
    callback_sees_all_ = callback_sees_all(mipsolver_);
}

IncumbentSink::IncumbentSink(HighsMipSolver& mipsolver, int source) : HighsSink(mipsolver, source) {
    sync_highs_bound(kSolutionSourceHeuristic);
}

void IncumbentSink::set_source(int source) {
    begin_dispatch(source);
    sync_highs_bound(kSolutionSourceHeuristic);
    tries_.store(kMaxCrowdedTries, std::memory_order_relaxed);
}

bool IncumbentSink::sync_highs_bound(int source) {
    // No `IncumbentSink` outlives a restart (one per `run_sequential`, one
    // per `fpr_lp` dive), so between a dispatch boundary and the last
    // `on_accept` only `trySolution`, under `highs_mtx_`, moves the bound.
    const double bound = highs_bound(mipsolver_);
    const bool fell = bound < highs_bound_.exchange(bound, std::memory_order_relaxed);
    if (fell) {
        tries_.store(kMaxCrowdedTries, std::memory_order_relaxed);
        incumbent_origin_ = source;
    }
    return fell;
}

bool IncumbentSink::beats_solver(const std::vector<double>& solution) const {
    return tries_.load(std::memory_order_relaxed) > 0 &&
           std::cmp_equal(solution.size(), mipsolver_.numCol()) &&
           clears_margin(highs_objective(mipsolver_.model_->col_cost_, solution).value,
                         highs_bound_.load(std::memory_order_relaxed));
}

bool IncumbentSink::on_crowded(double objective, const std::vector<double>& solution, int source,
                               const WorkerTrace& trace, size_t effort_at) {
    {
        std::scoped_lock guard(highs_mtx_);
        // Again, under the lock: a peer may have spent the tries or lowered
        // the bound.
        if (!beats_solver(solution)) {
            return false;
        }
        mipsolver_.mipdata_->trySolution(solution, source);
        if (!sync_highs_bound(source)) {
            tries_.fetch_sub(1, std::memory_order_relaxed);
            return false;
        }
        static_cast<void>(pool_->try_add(objective,
                                         std::make_shared<const std::vector<double>>(solution),
                                         source, SolutionPool::Admission::kAlways));
    }
    trace_offer(trace, effort_at, objective);
    return true;
}

bool IncumbentSink::reaches_highs(const std::vector<double>& solution) const {
    if (callback_sees_all_ || std::cmp_not_equal(solution.size(), mipsolver_.numCol())) {
        return true;
    }
    return may_improve(highs_objective(mipsolver_.model_->col_cost_, solution),
                       highs_bound_.load(std::memory_order_relaxed));
}

void IncumbentSink::on_accept(double objective, const std::vector<double>& solution, int source,
                              const WorkerTrace& trace, size_t effort_at) {
    if (reaches_highs(solution)) {
        std::scoped_lock guard(highs_mtx_);
        mipsolver_.mipdata_->trySolution(solution, source);
        if (sync_highs_bound(source) && pool_->has_radius()) {
            static_cast<void>(pool_->try_add(objective, solution, source));
        }
    }
    trace_offer(trace, effort_at, objective);
}

void HighsSink::trace_offer(const WorkerTrace& trace, size_t effort_at, double objective) const {
    // Only accepted offers are traced (#113): this runs from `on_accept`.  Every consumer reads
    // acceptances — the productive/stale split, the inter-acceptance gap
    // distribution, and the informative-set split all filter to `accepted` —
    // so a rejected offer's line fed nothing, and there are a great many of
    // them: on a 30 s clock-bound probe run of a small model FPR offers
    // ~11k/s, which was 327k lines and 36 MB from one run, 65 % of a whole
    // probe tree's volume, and a few percent of the wall time the run is
    // being measured on.  The `accepted=` field stays in the format: the
    // parser's contract requires it, and logs written before this carry
    // both values.
    //
    // What this gives up is the raw *offer rate* — how often a heuristic
    // produces anything at all, admitted or not.  Nothing consumes it
    // today; if something needs it, it wants a counter in `[Heur]`, not a
    // line per offer.
    //
    // Threading, and why there is no mutex here.
    //
    // `offer` is called concurrently by every worker of a dispatch.  This
    // runs *after* `SolutionPool::try_add` has returned, so it is outside
    // the pool's lock and lengthens no critical section: the serialisation
    // an offer already pays is unchanged.  Nothing new is shared either —
    // the dispatch fields are written only on the dispatching thread with
    // every parallel region joined (see the declarations), `effort_at` and
    // `trace` are the caller's own locals, and `HighsTimer::read()` is a
    // `const` read of clock 0, which the runner's termination poller
    // already performs from worker threads.
    //
    // `highsLogDev` has three delivery paths and the line survives all
    // three whole.  To a file or to the console it is one `vfprintf`, and
    // glibc holds that stream's lock for the call, so it cannot interleave
    // with another worker's.  To a user callback — the path
    // `solve_capturing_log` in `tests/test_common.h` installs, and the one
    // this project's own tests read — it is one `vsnprintf` into a
    // *caller-local* buffer followed by a direct call on the offering
    // thread, so the message is still delivered as a unit; what the
    // callback then does with it, including any locking, is the callback's
    // own business (the test harness takes a mutex).  Either way no
    // ordering between workers is promised and none is needed: consumers
    // group by `(name, dispatch, worker)`, never by position.  HiGHS's own
    // FeasibilityJump already logs from parallel workers at this very
    // level, so this path is not new contention — it is the same one, at a
    // far lower rate (once per *accepted* offer, not once per weight
    // bump).
    const HighsLogOptions& log_options = mipsolver_.options_mip_->log_options;
    // Check the level before touching the clock: `highsLogDev` would drop
    // the line anyway, but the timer read and the formatting would already
    // have been paid on every offer of every run.  `log_dev_level` is an
    // `HighsInt*` into the options record, stable for the solve.
    if (*log_options.log_dev_level < kHighsLogDevLevelVerbose) {
        return;
    }
    const double wall_ms = (mipsolver_.timer_.read() - dispatch_start_s_) * 1000.0;
    // `%.17g` round-trips a double exactly: the objective is what the
    // calibration compares against a reference value, so it must not be
    // rounded on the way out.
    highsLogDev(log_options, HighsLogType::kVerbose,
                "[HeurSol] name=%s dispatch=%llu worker=%d lane=%d effort_at=%zu "
                "wall_ms=%.1f obj=%.17g accepted=%d\n",
                dispatch_name_, static_cast<unsigned long long>(dispatch_id_), trace.worker,
                trace.lane, effort_at, wall_ms, objective, 1);
}
