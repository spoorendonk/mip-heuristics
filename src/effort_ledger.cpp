#include "effort_ledger.h"

#include "heuristic_context.h"
#include "io/HighsIO.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <string>

double EffortLedger::now_s() const {
    return mipsolver_.timer_.read();
}

void EffortLedger::charge_presolve(const char* name, const DispatchOutcome& outcome, bool found,
                                   double t0_s, double t1_s, uint64_t dispatch) {
    book(name, "presolve", outcome.effort, found, presolved_nnz(), t0_s, t1_s,
         outcome.abandoned_setup, stop_reason_name(outcome.stopped_by), std::nullopt, dispatch);
}

void EffortLedger::charge_early(const char* name, size_t effort, bool found, size_t nnz,
                                double t0_s, double t1_s) {
    book(name, "presolve", effort, found, nnz, t0_s, t1_s, false, nullptr);
}

void EffortLedger::charge_long_lived(const char* name, size_t effort, bool found, double t0_s,
                                     double t1_s, const char* stopped_by, uint64_t dispatch,
                                     double join_ms, std::optional<LongLivedGpu> gpu) {
    book(name, "longlived", effort, found, presolved_nnz(), t0_s, t1_s, false, stopped_by, gpu,
         dispatch, join_ms);
}

// The model's constraint-matrix nonzero count, taken from the same buffer
// `make_problem` reads (`ProblemView::nnz`).  It is on the `[Heur]` line
// because it is the denominator every effort and patience option is
// expressed in — both count multiples of `nnz << 10` — and because **no
// other line of a presolve-only log carries it**.  HiGHS prints `MIP <name>
// has <r> rows; <c> cols; <n> nonzeros;` on entry to branch and bound, which
// is exactly what `mip_heuristic_presolve_only` exits before, and the two
// size figures such a log does carry are both the wrong matrix: `Nonzeros :
// N` is the *original* model and `<r> rows, <c> cols, <n> nonzeros` is the
// post-presolve *LP*.  This is the post-presolve *MIP* matrix, which is the
// one the chain actually searches.  Derived here rather than passed in so no
// chain call site had to change.
size_t EffortLedger::presolved_nnz() const {
    return mipsolver_.mipdata_->ARindex_.size();
}

void EffortLedger::charge_dive(const char* name, const DispatchOutcome& outcome, bool found,
                               int64_t setup_lp_iters, size_t nnz, double t0_s, double t1_s) {
    assert(nnz > 0);
    const size_t effort = outcome.effort;
    auto* mipdata = mipsolver_.mipdata_.get();
    // Reference-LP iterations directly, worker effort converted at nnz
    // units per LP iteration.  This is what makes the dive heuristic
    // compete with RENS/RINS for the vanilla `mip_heuristic_effort`
    // envelope instead of drawing unaccounted work.
    // `assert` alone is not enough: the project builds Release, where
    // NDEBUG removes it and this would be a SIGFPE rather than a wrong
    // number.  The one current caller guards `nnz == 0` far upstream.
    const int64_t charged = setup_lp_iters + static_cast<int64_t>(nnz == 0 ? 0 : effort / nnz);
    mipdata->heuristic_lp_iterations += charged;
    mipdata->total_lp_iterations += charged;
    book(name, "dive", effort, found, presolved_nnz(), t0_s, t1_s, outcome.abandoned_setup,
         stop_reason_name(outcome.stopped_by));
}

// NOLINTNEXTLINE(readability-make-member-function-const): see the declaration in effort_ledger.h.
void EffortLedger::book(const char* name, const char* phase, size_t effort, bool found, size_t nnz,
                        double t0_s, double t1_s, bool abandoned_setup, const char* stopped_by,
                        std::optional<LongLivedGpu> gpu, std::optional<uint64_t> dispatch,
                        std::optional<double> join_ms) {
    mipsolver_.mipdata_->heuristic_effort_used += effort;

    // Two lines per observation, deliberately:
    //
    //   * `[Sequential] heur=<name> effort=<N> wall_ms=<X.X> effort_per_ms=<R>`
    //     is the legacy calibration line, kept byte-identical because
    //     external tooling parses it.
    //   * `[Heur] ... phase=<presolve|dive> start_s=<S> end_s=<E> ... found=<0|1>`
    //     carries what `[Sequential]` cannot: *when* in the solve the
    //     heuristic ran, on the solver's own clock; which side of the
    //     patch boundary it ran on; and whether it produced anything.
    //     This is the line the per-heuristic budget calibration reads.
    //
    // Zero-effort observations are emitted too (local_mip often skips with
    // non-zero setup wall_ms when the incumbent is empty; a deadline can
    // fire before setup).  A rate of 0 is a real observation rather than a
    // parse failure, so anything aggregating these lines should filter
    // `effort_per_ms <= 0` rather than average it in.  The `%.3f` format
    // preserves precision for slow heuristics whose rate would otherwise
    // round to 0.  `nnz` is the matrix the heuristic searched
    // (`presolved_nnz` for the chain and the dive).
    const double wall_ms = (t1_s - t0_s) * 1000.0;
    const double effort_per_ms =
        (effort > 0 && wall_ms > 0.0) ? static_cast<double>(effort) / wall_ms : 0.0;
    const HighsLogOptions& log_options = mipsolver_.options_mip_->log_options;
    // Not for a long-lived slot: the positional line has no phase, so its
    // whole-solve rate would read as a chain dispatch's.  `join_ms` is on a
    // slot's line alone.
    if (!join_ms.has_value()) {
        highsLogDev(log_options, HighsLogType::kVerbose,
                    "[Sequential] heur=%s effort=%zu wall_ms=%.1f effort_per_ms=%.3f\n", name,
                    effort, wall_ms, effort_per_ms);
    }
    // `nnz` and `abandoned_setup` are appended rather than inserted:
    // `[Heur]` was a positional pattern for two issues, and anything still
    // matching a prefix of it keeps working.
    //
    // `abandoned_setup` (issue #119) is the field that separates the two
    // dispatches this line could not tell apart.  `effort=0 found=0` was
    // emitted both by a heuristic that searched and produced nothing and
    // by one that never searched at all, because #117 made its sequential
    // setup abandon on an already-passed deadline.  The #113 calibration
    // bins the second as barren, and a setup bail happens precisely on the
    // large, hard instances whose barren rate that estimate is most
    // sensitive to.
    //
    // Emitted unconditionally, as `0` or `1`, so that an *absent* field
    // means exactly one thing: a log written before this issue.  Three
    // shapes therefore stay distinguishable — no `[Heur]` line at all is a
    // killed run, `abandoned_setup=1` is a bail, and the field absent or
    // `0` is a dispatch that ran.
    //
    // `stopped_by` (#303) is appended after it for the same reason, and is
    // the runner's record of what ended the dispatch
    // (`DispatchOutcome::stopped_by`): `deadline`, `interrupt`, `budget`,
    // `patience`, or `done` when every slot retired on its own.  It is what
    // lets a reader — the deadline tests first — tell a clock-bound dispatch
    // from a budget-bound one from this line alone, where they used to need
    // a second, longer run of the same configuration to compare against.
    // `early_fj` has no reason to give and its line ends at
    // `abandoned_setup`; see `charge_early`.
    //
    // `gpu_steps` (#305) comes next, on the long-lived GPU race's line only
    // (#340): the climbers' steps.  `weights_read` (#376) follows it: how
    // many FJ workers started from the climber's weights, the evidence that
    // the handoff fired.
    //
    // `dispatch` (#356) is last on a chain entry's and a long-lived slot's
    // line: the sink's `[HeurSol]` dispatch id, which binds its offers to
    // this line.  Slots and the chain share names and, after a B&B restart,
    // run at once (#361), so binding by name alone would hand a slot's
    // offers to the rerun chain's line.  `join_ms` (#356), on a slot's line
    // only and after it, is how long the slot ran past the stop or the time
    // limit, the bound a stop's latency is documented against
    // (dev/options.md).  `gpu_context=pending`, last, on the long-lived GPU
    // race's line only (#340), is a race that ended while the CUDA context
    // was still being created: `gpu_steps=0` alone cannot tell it from a
    // race whose climbers never stepped for another reason, and it warns
    // about neither.
    const std::string gpu_field = gpu.has_value()
                                      ? " gpu_steps=" + std::to_string(gpu->steps) +
                                            " weights_read=" + std::to_string(gpu->weights_read)
                                      : "";
    const std::string dispatch_field =
        dispatch.has_value() ? " dispatch=" + std::to_string(*dispatch) : "";
    std::array<char, 32> join_field{};
    if (join_ms.has_value()) {
        std::snprintf(join_field.data(), join_field.size(), " join_ms=%.1f", *join_ms);
    }
    highsLogDev(log_options, HighsLogType::kVerbose,
                "[Heur] name=%s phase=%s start_s=%.3f end_s=%.3f effort=%zu wall_ms=%.1f "
                "effort_per_ms=%.3f found=%d nnz=%zu abandoned_setup=%d%s%s%s%s%s%s\n",
                name, phase, t0_s, t1_s, effort, wall_ms, effort_per_ms, found ? 1 : 0, nnz,
                abandoned_setup ? 1 : 0, stopped_by != nullptr ? " stopped_by=" : "",
                stopped_by != nullptr ? stopped_by : "", gpu_field.c_str(), dispatch_field.c_str(),
                join_field.data(),
                gpu.has_value() && gpu->context_pending ? " gpu_context=pending" : "");
}
