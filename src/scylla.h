#pragma once

#include "heuristic_context.h"
#include "util/HighsInt.h"

#include <cstddef>
#include <expected>
#include <memory>
#include <vector>

class ContestedPdlp;
class HighsMipSolver;
class SolutionSink;
struct ObjectiveCutRows;

namespace scylla {

// What a Scylla run builds on the solving thread before any worker steps
// (#411): the LP copies, which read `model_` and `mipdata`, and one variable
// order per `kFprConfigs` entry, which reads the clique table and the live
// root domain (#99).  Read-only once built, except that each `ContestedPdlp`
// serialises its own solves; it must outlive every worker that steps on it.
struct Setup {
    Setup();
    Setup(Setup&&) noexcept;
    Setup& operator=(Setup&&) noexcept;
    ~Setup();

    std::vector<std::unique_ptr<ContestedPdlp>> pdlps;
    std::vector<std::vector<HighsInt>> var_orders;
    // `mip_heuristic_scylla_cuopt_pump`, read by value.
    bool cuopt = false;
    // `mip_heuristic_scylla_objective_cut` (#412), read by value: each LP
    // copy carries the cut row, and every worker stepping on one moves it.
    bool objective_cut = false;
    // The cut as a row of the rounding step (#415), over the view the setup
    // was built with; null when the LP has no cut row (option off, or a
    // model with no cost).
    std::unique_ptr<ObjectiveCutRows> cut_rows;
};

// Build `num_pdlps` LP copies, each capped at `pdlp_iter_cap` PDLP
// iterations a solve, then the variable orders, and with the LP's cut row
// its rounding rows over `problem`, the view of `mipsolver`'s model the
// workers will step on, which must outlive the setup.  Solving thread
// only.  The error is the chain's outcome for a setup that went no
// further: abandoned when `exec`'s deadline passed part-way (#117, #119),
// a plain zero when an LP copy failed to build.
[[nodiscard]] std::expected<Setup, DispatchOutcome> build_setup(HighsMipSolver& mipsolver,
                                                                const ProblemView& problem,
                                                                const ExecutionContext& exec,
                                                                HighsInt pdlp_iter_cap,
                                                                int num_pdlps);

// A `run_until_stopped` slot's cap on one PDLP solve (#411): as many
// iterations as fit in half an attempt (`attempt_cap / 2 / nnz`), so a
// capped solve leaves the other half to the round's rounding, floored at
// `kMinPdlpIterCap` so a solve can still move the iterate.  The per-round
// limit; nothing caps the run.
[[nodiscard]] HighsInt until_stopped_pdlp_iter_cap(size_t attempt_cap, size_t nnz);

// `budget` with the room a slot needs to round (#414), on a setup whose LP
// has `nnz_lp` nonzeros, aux and cut rows included, as each iteration is
// charged: an attempt of at least two PDLP solves at `kMinPdlpIterCap`,
// one of which alone would fill an attempt below about effort 1, and a
// worker patience of at least two attempts, since a start point stands in for a worker's first
// rounding and its second solve fills that attempt, so it first rounds in
// the next.  An unbounded patience stays unbounded.
[[nodiscard]] HeuristicBudget until_stopped_rounding_budget(HeuristicBudget budget, size_t nnz_lp);

// The runner contract's `run_until_stopped` (heuristic_context.h), with the
// solving thread's `setup` in front.  `UntilStopped` is a plain function
// pointer, so a caller holding a `Setup` calls this in its place, and
// builds that setup over `problem`'s model with
// `until_stopped_pdlp_iter_cap(budget.attempt_cap, problem.nnz)` as its
// cap: the stop latency below is that cap's.  It reads no `model_` and no
// `mipdata`, so it may run on a long-lived thread over the slot's frozen
// view; a `setup` whose LP has another column count than `problem`, too
// few var orders, or cut rows built over another view than `problem`
// (`ObjectiveCutRows::built_over`), returns 0 at once; these checks do not
// tell a model re-presolved in place to the same sizes, so a caller builds
// the setup again after a restart.  The slot steps on
// `setup.pdlps[worker % size]`, charged its PDLP effort in full whether or
// not slots share the instance (they then contend on its mutex).  The
// worker's ceilings are `budget.per_worker` and `budget.worker_stale` (not
// the chain's dispatch `stale`, which sizes a chain charged `÷ N`).  It is
// rebuilt on a stall, on
// spending `per_worker`, and when `exec.restart_now` says so, keeping its FJ.
//
// Start point: the first worker's is `source`'s; a rebuilt one's is
// `budget.restart`'s (`rebuild_restart_point`), or under `kDefault`
// `source`'s.  It stands in for the first fresh round's rounding
// (`ScyllaWorker::start_from`) and is not offered; with none the pump starts
// from the plain relaxation, as in the chain.
//
// Stop latency: `past_deadline()` is polled before every pump round, and
// the FPR rounding's DFS polls `exec.deadline`, which sees the flag only
// when the caller puts it on `exec.deadline.stop` as well; without that a
// stop also waits out the rounding in progress.  A PDLP solve in
// flight is waited out — cuPDLP-C polls no flag, and the lock is not
// re-checked once taken — so a stop waits out one solve of the setup's
// `pdlp_iter_cap` iterations per slot queued on the same instance, its own
// included, and a second one for each that ends on an infeasible cut still
// to be confirmed (`run_locked_with_accounting`): the contract's exception
// beside recombine's bound-prop arm.
//
// Early return: with `mip_heuristic_scylla_objective_cut` on, a slot returns
// before the stop once a solve on its instance has proven the cut
// infeasible (`ContestedPdlp::cut_infeasible_at`): the best can only fall,
// so every later cut is infeasible too, and the rebuilt worker stops at no
// effort, which retires the slot.  It reaches every slot on that instance.
// Returns the effort charged.
size_t run_until_stopped(const Setup& setup, const ProblemView& problem,
                         const HeuristicBudget& budget, const ExecutionContext& exec, int worker,
                         const RestartSource& source, SolutionSink& sink);

// Patience: `mip_heuristic_scylla_patience`, a multiple of `nnz << 10` —
// the same unit as this heuristic's effort option (issue #111, made an
// option by #106, put on the effort unit by #116).  Scylla's counter is
// in PDLP iterations x nnz, a different unit from FPR's and LocalMIP's,
// so the values are not comparable across heuristics.
//
// Scope: **whole dispatch**, matching `mip_heuristic_scylla_effort` —
// with one documented deviation: Scylla hands its workers the
// *dispatch-level* value rather than `HeuristicBudget::worker_stale`
// (see scylla.cpp), because a Scylla worker's own counter is already
// charged the PDLP cost divided by the worker count, so dividing again
// would gate it N times too tightly.
//
// The default 512 reproduces the pre-#111 runner gate: at the default
// effort 0.0296 that gate was `heuristic_effort_budget(nnz, 0.0296) / 4`
// = 606 x nnz, and 512 is the neighbouring power of two (0.84x).  Small
// in absolute terms because a single PDLP solve charges `iters x nnz`,
// so this is a handful of unproductive pump rounds rather than hundreds
// of sweeps — and for the same reason Scylla cannot honour a threshold
// below the cost of one solve, whatever the option says.  0 disables the
// gate entirely.  The default is registered in
// `third_party/highs_patch/apply_patch.cmake` and pinned by
// `tests/test_smoke.cpp`; `docs/PARAMETERS.md` carries the calibration
// notes.

// Scylla feasibility-pump heuristic (Mexi et al. 2023, Algorithm 1.1):
// N workers sharing a single PDLP instance via a mutex-guarded
// `ContestedPdlp`.  Each worker owns its own warm-start, α_K decay,
// cycle history, RNG, and static FPR rounding strategy
// (`kFprConfigs[w % kNumFprConfigs]`).  Only one PDLP solve is in
// flight at a time, so cuPDLP GPU state is never contended.  With
// `mip_heuristic_scylla_pdlp_per_worker` (#410) a CPU PDLP build gives
// each worker an instance of its own instead.
//
// Workers run continuously (`run_opportunistic_loop`) with per-worker
// self-termination; a retired chain is rebuilt in place with a fresh
// seed.  Set `threads=1` for a single chain whose behaviour is
// reproducible under a fixed `random_seed`.
//
// Implements the uniform runner contract (see heuristic_context.h) plus the
// solver itself, because its `Setup` is built from it (`build_setup`).
DispatchOutcome run(HighsMipSolver& mipsolver, const ProblemView& problem,
                    const HeuristicBudget& budget, ExecutionContext& exec, SolutionSink& sink);

}  // namespace scylla
