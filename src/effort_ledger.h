#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

class HighsMipSolver;
struct DispatchOutcome;

// What the long-lived GPU race's `[Heur]` line adds (`charge_long_lived`).
struct LongLivedGpu {
    size_t steps = 0;
    // FJ worker starts and rebuilds that applied the climber's weights (#376,
    // `SharedFjWeights::applied`).
    size_t weights_applied = 0;
    bool context_pending = false;
};

// The one place heuristic effort is booked and reported (issue #94).
//
// There used to be two accounting paths, and the split was deliberate but
// documented only in a code comment:
//
//   * presolve — `mode_dispatch.cpp` centrally incremented
//     `heuristic_effort_used` and emitted the `[Sequential]` line;
//   * dive — `fpr_lp.cpp` self-booked `heuristic_lp_iterations`,
//     `total_lp_iterations` *and* `heuristic_effort_used`, and emitted
//     nothing, so its work was invisible to `bench/parse_highs_log.py`.
//
// Both now funnel through one private `book()`, so the counter increment
// and the log emission each happen in exactly one place.  What remains
// different between them is not duplication to remove: `charge_dive` also
// depletes the RENS/RINS LP-iteration envelope, which is `fpr_lp`'s
// genuine extra obligation for competing with those heuristics for the
// same budget.
//
// State-mutation invariant: this class is the *only* thing in `src/`
// allowed to write upstream `HighsMipSolverData` counters, and only in
// `charge_dive`, where depleting the envelope is the deliberate contract.
// `charge_presolve` touches nothing upstream — `heuristic_effort_used` is
// a patch-added field with no upstream reader.  A heuristic that is
// disabled must reach neither.
//
// Threading invariant: every counter update here is a plain non-atomic
// `+=`.  Both methods must be called from the dispatching thread with every
// parallel region already joined — `run_sequential` books between
// heuristics, and `fpr_lp::run` books after its worker loop returns (and
// only when `parallelLockActive()` is false).  Do not call either from a
// worker without making the counters atomic first.
class EffortLedger {
public:
    explicit EffortLedger(HighsMipSolver& mipsolver) : mipsolver_(mipsolver) {}

    // Elapsed solve seconds, for the `t0_s` / `t1_s` arguments below.
    //
    // Not monotonic: `HighsTimer` bottoms out in
    // `std::chrono::high_resolution_clock`, which libstdc++ aliases to
    // `system_clock`, so a wall-clock step can make `t1_s - t0_s`
    // negative.  Shared origin with the solver's own timestamps is worth
    // more than monotonicity here — a negative `wall_ms` is a visible
    // artefact in one sample, which the bench parser accepts and reports
    // rather than silently dropping.
    // Exposed here so every caller times against one clock — and it is
    // deliberately the *solver's* clock (`HighsMipSolver::timer_`) rather
    // than a raw `steady_clock`, so the `start_s` / `end_s` fields of the
    // `[Heur]` line share an origin with HiGHS's own display-line time
    // column.
    [[nodiscard]] double now_s() const;

    // A presolve-chain heuristic (FJ / FPR / LocalMIP / Scylla) consumed
    // `outcome.effort` units between `t0_s` and `t1_s`, and stopped for
    // `outcome.stopped_by`.  `found` is whether the shared `IncumbentSink`
    // accepted at least one of its solutions.
    //
    // The `nnz` reported on the `[Heur]` line is read from the solver
    // (`presolved_nnz`) rather than passed in, so no call site had to grow
    // an argument for it; see `book`.
    //
    // `outcome.abandoned_setup`: this dispatch never searched, because its
    // sequential setup found the wall-clock deadline already passed (issue
    // #119).  It comes from the heuristic rather than being derived from
    // `effort == 0` here precisely because that inference is the bug — a
    // dispatch entered with a millisecond left constructs its workers and
    // exits at zero effort without ever bailing in setup.  The same holds
    // for `stopped_by` (#303): only the runner saw what stopped it.
    // `dispatch` is the sink's `[HeurSol]` dispatch id for this entry, which
    // the line carries so its offers bind to it and not to a same-name
    // long-lived slot running at once (#361).
    void charge_presolve(const char* name, const DispatchOutcome& outcome, bool found, double t0_s,
                         double t1_s, uint64_t dispatch);

    // A B&B-dive heuristic (fpr_lp) did the same, and additionally owes
    // the shared heuristic LP-iteration envelope: its `setup_lp_iters`
    // reference-LP solves plus `effort` converted at `nnz` effort-units
    // per LP iteration are charged to `heuristic_lp_iterations` and
    // `total_lp_iterations`, mirroring how RENS/RINS flush their sub-MIP
    // LP iterations.  `nnz` must be non-zero.
    //
    // `outcome` means the same thing as above and reaches the same fields
    // of the same line — one line format, one parser path, on both sides of
    // the patch boundary.  The whole outcome is taken rather than its
    // fields: the bail site passes `DispatchOutcome::abandoned()` and the
    // worker path the runner's own.  `DispatchOutcome`'s members do carry
    // defaults (`done`, not abandoned), so a new dive caller that builds one
    // by hand must set both deliberately; spell them out, as `fpr_lp` does.
    void charge_dive(const char* name, const DispatchOutcome& outcome, bool found,
                     int64_t setup_lp_iters, size_t nnz, double t0_s, double t1_s);

    // A heuristic on the original model while presolve ran (`EarlyFj`,
    // #205): booked like a chain entry, `phase=presolve`, but with the
    // original model's `nnz` on the `[Heur]` line, since that is the
    // matrix it searched and its budget's unit.  It never sets up on the
    // dispatching thread, so it never abandons a setup.  Its line carries no
    // `stopped_by`: it runs through `fj::run_until_stopped`, whose contract
    // (consumed outside this repository) returns effort alone.
    void charge_early(const char* name, size_t effort, bool found, size_t nnz, double t0_s,
                      double t1_s);

    // A long-lived slot beside B&B (#356), booked once it is joined:
    // `phase=longlived`, with the presolved `nnz`, its `stopped_by`
    // (`deadline`, `restart`, `end` or `done`; `LongLivedOwner::charge_slots`),
    // then `dispatch`, its sink's `[HeurSol]` dispatch id — several slots of
    // one heuristic run at once, so the parser binds a slot's offers by it
    // rather than by name — and `join_ms`, how long it took to return after
    // it was told to stop, appended last.  It sets up on its own thread, so
    // it never abandons a setup.  The GPU race's slot (#340) passes `gpu`:
    // `gpu_steps` and `weights_applied`, before `dispatch`, and
    // `gpu_context=pending` after `join_ms` when it ended before the CUDA
    // context existed.
    void charge_long_lived(const char* name, size_t effort, bool found, double t0_s, double t1_s,
                           const char* stopped_by, uint64_t dispatch, double join_ms,
                           std::optional<LongLivedGpu> gpu = std::nullopt);

private:
    // Deliberately not `const`: it holds `HighsMipSolver&`, so it leaves
    // the ledger object untouched while mutating solver state.  The
    // suppression lives at the definition.
    // `stopped_by` is null for a line that has no reason to report
    // (`charge_early`), which then omits the field; `gpu` is empty, and its
    // fields omitted the same way, except on the long-lived GPU race's line;
    // `dispatch` is empty, and omitted, except on a chain entry's and a
    // long-lived slot's line, and `join_ms` except on a slot's.
    void book(const char* name, const char* phase, size_t effort, bool found, size_t nnz,
              double t0_s, double t1_s, bool abandoned_setup, const char* stopped_by,
              std::optional<LongLivedGpu> gpu = std::nullopt,
              std::optional<uint64_t> dispatch = std::nullopt,
              std::optional<double> join_ms = std::nullopt);

    // The post-presolve MIP matrix's nonzero count; see `book`.
    [[nodiscard]] size_t presolved_nnz() const;

    HighsMipSolver& mipsolver_;
};
