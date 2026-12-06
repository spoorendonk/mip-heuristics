#pragma once

#include "deadline.h"
#include "heuristic_common.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsLp.h"
#include "util/HighsInt.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <string>
#include <vector>

struct HighsLogOptions;
class LeastViolatedPoint;
class SharedFjWeights;
class SolutionSink;

// Common execution scaffold for the four presolve heuristics (issue #94).
//
// Before this header, each of FJ / FPR / LocalMIP / Scylla re-derived the
// same ~10-line block of constants for itself (`ParallelSetup`: csc,
// num_workers, base_seed, worker_budget, default_run_cap, stale_budget),
// and the model sizes on top of that.  The three structs below carve that
// single struct along its actual seams — what the heuristic *searches*,
// what it may *spend*, and how it *runs* — so a heuristic's entry point can
// take exactly the parts it needs, and `mode_dispatch` can build the
// expensive part (the CSC transpose) once for the whole chain.
//
// `fpr_lp.cpp` takes `make_exec` / `make_budget` and builds its view with
// `problem_view` over the CSC its setup built: it runs on the same
// continuous parallel runner but keeps its own `LpFprSetup` for the LP
// references, reduced costs and shared `ContestedPdlp` that the presolve
// heuristics have no equivalent of.
//
// Ownership: solution submission is not here — it lives in `SolutionSink`
// (solution_sink.h), which inside HiGHS is the `IncumbentSink` that
// `mode_dispatch::run_sequential` owns and threads through each heuristic's
// entry point.  Per-worker effort/staleness bookkeeping lives in
// `WorkerBudgetState` (worker_base.h); `HeuristicBudget` holds the
// *derived* values each worker's base struct receives on construction.
// Every chain heuristic's budget comes from their own
// `mip_heuristic_<name>_effort` option; FJ's sizes `per_worker` and lets
// `total` scale with the pool, the others size `total` and are
// divided across it (see mode_dispatch.cpp).

// The uniform runner contract every presolve heuristic implements:
//
//     DispatchOutcome <ns>::run(const ProblemView &problem, const HeuristicBudget &budget,
//                               ExecutionContext &exec, SolutionSink &sink);
//
// `mode_dispatch::run_sequential` owns all four arguments — including the
// source tag the sink attributes this heuristic's solutions with — and books
// the returned outcome through `EffortLedger`, the single point of effort
// accounting.  No heuristic self-books.  The per-heuristic headers describe
// only what their own runner does differently.
//
// `ExecutionContext` is passed by non-const reference to match the entry
// signature, but it is immutable for the duration of a dispatch: it is
// shared by every worker of every heuristic in the chain, so caching
// mutable per-dispatch state on it would be an unsynchronised shared
// write.  Its methods are `const`.

// Why a dispatch stopped (#303), recorded at the point that stopped it
// rather than inferred from its effort afterwards.  Inference was the
// deadline tests' only option, and it took a second, longer run of the same
// configuration to say "the clock did this" — a two-sided comparison that
// load from outside ctest could break.  The reason is a one-sided fact about
// one run.
//
// The runner (`ContinuousLoopState::request_stop`) keeps the *first* reason
// that set its stop flag: once the flag is up every other worker leaves on
// it, so later reasons are consequences, not causes.
enum class StopReason : uint8_t {
    // Nothing stopped it: every worker slot retired on its own (an attempt
    // that charged nothing), or the dispatch declined to run at all.
    kDone,
    // `past_deadline()`: the solve's wall clock, or a caller's stop flag
    // where one is attached (the HiGHS dispatch attaches none).  Also a
    // setup bail (`DispatchOutcome::abandoned`), which is the same clock.
    kDeadline,
    // `terminated()` with the clock not yet past: the solver's terminator.
    kInterrupt,
    // The dispatch's effort budget is spent.
    kBudget,
    // The dispatch-level staleness gate, the heuristic's patience.
    kPatience,
};

// The `[Heur] stopped_by=` spelling.
constexpr const char* stop_reason_name(StopReason reason) {
    switch (reason) {
        case StopReason::kDone:
            return "done";
        case StopReason::kDeadline:
            return "deadline";
        case StopReason::kInterrupt:
            return "interrupt";
        case StopReason::kBudget:
            return "budget";
        case StopReason::kPatience:
            return "patience";
    }
    return "done";
}

// What one dispatch of a heuristic did, as its runner reports it (issue
// #119).  Used to be a bare `size_t` effort count.
//
// The second field exists because zero effort has two causes that a log
// cannot tell apart.  A heuristic that searched and produced nothing and
// one that never searched at all — because #117 made the *sequential*
// setup abandon its work on an already-passed deadline — both booked
// `effort=0 found=0`, and the #113 calibration bins the second as
// "barren", which is the population its patience estimate rests on.  A
// setup bail is not a barren dispatch: it is a cost of setup, and it
// happens precisely on the large, hard instances the calibration is most
// sensitive to.
//
// Why the *return type* rather than a narrower channel.  The flag has to
// travel from a bail site deep inside one heuristic to `run_sequential`,
// which is the only caller and the only booker.  The two alternatives were
// a mutable field on `ExecutionContext` — narrower in signatures, but that
// object is shared by every worker of every heuristic in the chain and is
// documented immutable for exactly that reason, and it would need a reset
// per heuristic that nothing forces anyone to write — and a flag on
// `IncumbentSink`, which is the per-heuristic mutable channel
// `run_and_charge` already reads across the call but has nothing to do
// with solution submission.  Both smuggle per-dispatch state into an
// object that outlives the dispatch; a return value cannot leak into the
// next heuristic because there is no state to forget to clear.
//
// `[[nodiscard]]`, for the reason `SolutionSink::offer` is: a dropped
// outcome loses both the effort — which `run_sequential` books into
// `heuristic_effort_used` and nothing else can recover — and the bail flag
// this issue exists to carry.  `-Werror=unused-result` on our library and
// test targets is what makes the attribute a build failure
// rather than a warning that scrolls past.  It costs a caller that wants
// one field nothing: `run(...).effort` is a *use* of the return value, so
// only a call whose whole result is thrown away trips it, and the single
// such caller (a test driving warm-start counters) spells the discard.
struct [[nodiscard]] DispatchOutcome {
    // Effort charged, in this heuristic's own unit.  `run_sequential`
    // books exactly this into `heuristic_effort_used`.
    size_t effort = 0;

    // What ended the dispatch; see `StopReason`.
    StopReason stopped_by = StopReason::kDone;

    // This dispatch abandoned its sequential setup on the wall-clock
    // deadline and never searched (issue #117's bail, made visible).  It
    // implies `effort == 0`, but the converse is what this field exists to
    // deny.
    //
    // Scope: *only* the deadline bails in `fpr::precompute_var_orders` and
    // `scylla::precompute_config_var_orders` set it, plus the dive-time
    // equivalent.  A heuristic declining for another reason — a degenerate
    // model, a zero budget, a `ContestedPdlp` that failed to initialise —
    // reports a plain zero, because none of those is a dispatch the clock
    // cut short.
    bool abandoned_setup = false;

    // The bail, spelled once so the two sites cannot disagree.
    static DispatchOutcome abandoned() {
        return {.effort = 0, .stopped_by = StopReason::kDeadline, .abandoned_setup = true};
    }
};

// Read-only view of the model a heuristic searches: everything a worker
// reads, and nothing of the solver it was read from (issue #170).  Every
// member but the two snapshots is a non-owning pointer, a derived size or
// a tolerance; the pointees are owned by whoever built the view — the
// solver and `run_sequential`'s CSC local for the presolve chain
// (`make_problem(HighsMipSolver&, CscMatrix&)`), or a `ProblemStorage` for
// a caller that owns its model — and outlive every worker reading them.
// Built once per dispatch and passed by const reference — the snapshots
// make it no longer trivially cheap to copy.
struct ProblemView {
    // The column-wise matrix, which FJ builds its own row-wise copy from.
    // Never read its bounds, cost, offset, sense or integrality: the fields
    // below replace them.
    const HighsLp* model = nullptr;
    // Column and row bounds as the workers enforce them.  The HiGHS adapter
    // points these at the presolved model's own; the core `make_problem`
    // maps a magnitude at or above HiGHS's `infinite_bound` to infinity, as
    // HiGHS's own model assessment does, and rounds an integer column's
    // inward (`ceil(lb - feastol)`, `floor(ub + feastol)`), as the presolved
    // model's already are.
    const std::vector<double>* col_lower = nullptr;
    const std::vector<double>* col_upper = nullptr;
    const std::vector<double>* row_lower = nullptr;
    const std::vector<double>* row_upper = nullptr;
    // The objective in *minimisation* form, and the integrality of every
    // column (#170).  Every worker reads these, so the heuristics only ever
    // see a minimisation problem — as they do inside HiGHS, whose presolve
    // turns a maximisation model into one before any heuristic runs.  Every
    // objective a worker computes, and so every objective a `SolutionSink`
    // or `SolutionPool` holds, is `offset + col_cost . x` in this form: the
    // negated original objective for a maximisation model.
    const std::vector<double>* col_cost = nullptr;
    double offset = 0.0;
    const std::vector<HighsVarType>* integrality = nullptr;
    // Row-wise copy of `model->a_matrix_`.
    const std::vector<HighsInt>* ar_start = nullptr;
    const std::vector<HighsInt>* ar_index = nullptr;
    const std::vector<double>* ar_value = nullptr;
    const CscMatrix* csc = nullptr;
    // Per-column up- and down-lock counts, for FPR's trivially-roundable
    // fixings.
    const std::vector<HighsInt>* uplocks = nullptr;
    const std::vector<HighsInt>* downlocks = nullptr;

    // `mip_feasibility_tolerance` and `small_matrix_value`, as
    // `HighsMipSolverData::feastol` / `epsilon` hold them.
    double feastol = 0.0;
    double epsilon = 0.0;

    // Derived sizes, previously recomputed at every call site that wanted
    // one of them.
    HighsInt ncol = 0;
    HighsInt nrow = 0;
    size_t nnz = 0;

    // Snapshot of `HighsMipSolverData::incumbent`, copied once per dispatch
    // on the dispatching thread (issue #98).  Workers read *this*, never
    // `mipdata->incumbent`: submission is immediate, so a peer worker's
    // accepted solution runs `addIncumbent`, whose whole-vector assignment
    // (`incumbent = sol;`) rewrites the live buffer under a concurrent
    // reader — element-wise while the sizes match, reallocating out from
    // under it on the empty-to-sized transition.  Empty when the solver had
    // no incumbent at dispatch time.  `fpr_lp` takes the same snapshot, through
    // `problem_view`.
    //
    // The snapshot is the *floor* a worker starts from, not necessarily what
    // it gets: both readers consult the shared pool first, which holds the
    // seeded incumbent plus everything accepted since (`IncumbentSink` seeds
    // it at construction and every accept goes through it, under its own
    // lock).  So dropping the live read costs neither of them a warm start —
    // LocalMIP's `resolve_worker_start` only reaches this copy with an empty
    // pool, i.e. when nothing has been submitted and the live incumbent
    // still equals it, and `fj.cpp` resolves pool-first for the same reason.
    // Nothing may read this *instead* of the pool: an `FjWorker` rebuilt
    // mid-dispatch would then silently lose a peer's find.
    std::vector<double> incumbent;

    // Per-column snapshot of `HighsDomain::isBinary`, taken with the
    // incumbent and for the same reason (issue #99).  `addIncumbent` runs
    // `getDomain().propagate()` and `redcostfixing.propagateRootRedcost`,
    // both of which tighten the root domain's bound vectors element-wise,
    // while workers classify columns from those same vectors.  Unlike the
    // incumbent this can never dangle — the bound vectors are sized once at
    // setup — so it is a torn read rather than a use-after-free, but it is
    // still a race, and a column's classification flipping mid-dispatch is
    // not something any worker is written to expect.
    //
    // Scope: taken once for the *whole* FJ -> FPR -> LocalMIP -> Scylla
    // chain, so a column that root propagation fixes after FJ's first
    // incumbent is still classified with its pre-FJ value by the other
    // three.  Deliberate, and cheap: workers enforce the view's
    // `col_lower`/`col_upper`, never `HighsDomain`'s, so the classification
    // was already decoupled from the bounds they respect.
    //
    // `uint8_t` rather than `std::vector<bool>`: workers index this from
    // hot loops, and the bit-packed specialisation costs a shift and mask
    // per read plus a proxy object.  Concurrent *reads* of a frozen
    // `vector<bool>` would be well-defined — the hazard is concurrent
    // read/write of neighbouring bits, which cannot arise for a mask built
    // before the parallel region — so this is a throughput choice, not a
    // correctness one.
    std::vector<uint8_t> binary;

    // A model with no columns or no rows: every heuristic declines it.
    [[nodiscard]] bool degenerate() const { return ncol == 0 || nrow == 0; }

    // `x`'s objective in the view's minimisation form, offset included.
    [[nodiscard]] double objective(const std::vector<double>& x) const {
        double obj = offset;
        for (HighsInt j = 0; j < ncol; ++j) {
            obj += (*col_cost)[j] * x[j];
        }
        return obj;
    }
};

// What a `ProblemView` points at when there is no `HighsMipSolverData` to
// borrow it from — a caller running the heuristics on a model it owns,
// such as the original model read with `Highs::readModel`.  Must outlive
// every view built over it.
struct ProblemStorage {
    std::vector<HighsInt> ar_start;
    std::vector<HighsInt> ar_index;
    std::vector<double> ar_value;
    std::vector<HighsInt> uplocks;
    std::vector<HighsInt> downlocks;
    CscMatrix csc;
    // The negated costs of a maximisation model; empty otherwise.
    std::vector<double> col_cost;
    // The bounds, huge ones mapped to infinity and integer columns' rounded
    // inward.
    std::vector<double> col_lower;
    std::vector<double> col_upper;
    std::vector<double> row_lower;
    std::vector<double> row_upper;
    // All-continuous for a model with no `integrality_` (a pure LP); empty
    // otherwise.
    std::vector<HighsVarType> integrality;
};

// Why `make_problem` refused a model.  The kinds are distinct because the
// caller acts on them differently: a malformed model is a bug in whoever
// built it, an infeasible one is an answer about the model, and an
// unsupported one needs another tool.  The line between the first two is
// HiGHS's own (`assessLp`, `assessBounds`, `assessMatrix`): what it refuses
// with an error is malformed, what it lets through with a warning or
// solves to infeasibility is infeasible.
struct ProblemError {
    enum class Kind {
        // Structurally broken: sizes that disagree with the dimensions, a
        // matrix that is not column-wise with them, starts that do not begin
        // at 0 or are not monotone, row indices out of range or repeated
        // within a column, an integrality or sense outside its enum, a NaN
        // anywhere, a non-finite (or `infinite_cost`-sized) cost or offset,
        // a coefficient at or above `large_matrix_value`, or a lower bound
        // at `+infinite_bound` or an upper one at `-infinite_bound`.
        kMalformed,
        // Provably infeasible on its face: crossed bounds (an integer column's
        // after rounding inward), or an empty row whose bounds exclude 0.
        kInfeasible,
        // A semi-continuous or semi-integer column, which the workers do
        // not model: they read integrality as "anything but continuous is an
        // integer", which would drop the column's zero branch.
        kUnsupported,
    };
    Kind kind;
    std::string message;
};

// A view over a caller's own `model`, with `storage` filled the way
// `HighsMipSolverData::runSetup()` fills the solver's copies: the row-wise
// matrix through `highsSparseTranspose`, the lock counts by the same rule,
// and the CSC from the row-wise matrix as `make_problem` builds it.  The
// binary mask is `HighsDomain::isBinary` at the normalised bounds (an
// integer column with bounds exactly `[0, 1]`), and there is no incumbent.
// `feastol` / `epsilon` are the caller's `mip_feasibility_tolerance` /
// `small_matrix_value`.  `model` must outlive the view.
//
// Normalised as HiGHS's presolve normalises a model before its heuristics
// see it, so that nothing a worker reports can violate what it was given:
// minimisation form (a maximisation model's costs and offset negated into
// `storage`), bounds of magnitude `infinite_bound` or more mapped to
// infinity, integer column bounds rounded inward, and a model without
// `integrality_` all continuous.  Everything is checked in one linear pass
// over the model; see `ProblemError` for what is refused.
std::expected<ProblemView, ProblemError> make_problem(const HighsLp& model, ProblemStorage& storage,
                                                      double feastol, double epsilon);

// What a rebuilt FJ or LocalMIP worker restarts from (#200); a slot's first
// worker is not a restart and ignores it.  `kDefault` is the restart before
// the option: LocalMIP a pool draw (`RestartPolicy::kMixed`) perturbed, FJ
// the pool's best.  `kBest` is the best point unperturbed — Local-MIP v2's
// default `restart = best` and CP-SAT ViolationLS's restart — which for FJ
// is `kDefault` exactly.  `kHybrid` is Local-MIP v2's `hybrid_restart` on
// the same point (`hybrid_restart`).  See `rebuild_restart_point`.
enum class RestartPoint : uint8_t { kDefault, kBest, kHybrid };

// Some column has a cost above the matrix's `epsilon` in magnitude.  Without
// one every feasible point has the same objective, so there is nothing to
// improve.  O(ncol); called once per dispatch on the dispatching thread.
[[nodiscard]] inline bool has_objective(const ProblemView& problem) {
    return std::ranges::any_of(*problem.col_cost,
                               [&](double c) { return std::abs(c) > problem.epsilon; });
}

// One heuristic's slice of the presolve effort envelope.  `total` used to
// travel separately as a bare `max_effort` parameter while the other three
// were fields of `ParallelSetup`; they are one thing and now travel as one.
struct HeuristicBudget {
    size_t total = 0;        // whole-dispatch ceiling, summed over workers
    size_t per_worker = 0;   // total / N (floor division)
    size_t attempt_cap = 0;  // per-attempt cap: max(total / (N * 10), 1)

    // Runner-level staleness ceiling: the dispatch stops once
    // `ContinuousLoopState::effort_since_improvement` — summed over every
    // worker — crosses this.  Absolute and instance-scaled since issue
    // #111 (`patience_threshold(nnz, <this heuristic's patience option>,
    // total)`, sized by the caller from `mip_heuristic_<name>_patience`),
    // not the `total / 4` it used to be.  A quarter of the budget is not a
    // patience criterion: it says "I have spent a quarter of what I was
    // given", which is true at every budget and therefore bounds nothing.
    // A quarter of the budget is what the *clamp* is (#116), which is a
    // different job — see `kPatienceCeilingDivisor`.
    size_t stale = 0;

    // Per-worker share of the same ceiling.  The runner's counter
    // aggregates N workers, so one worker's share is `stale / N`; that
    // relation is not new, it is what `total / 4` per worker against
    // `total / 4` per dispatch already meant, and what FJ's `nnz << 8`
    // against a `N * nnz << 8` runner gate already was at the shipped
    // default.  Scylla is the documented exception — see scylla_worker.cpp.
    size_t worker_stale = 0;

    // FJ in `run_until_stopped` only, default off (#191).  When set, a
    // worker that retires — FJ's own `effortSinceLastImprovement` crossing
    // `worker_stale`, or `per_worker` spent — ends the run instead of being
    // rebuilt: SCIP's feasjump, one run ended by effort without progress on
    // violations or objective.  The stall is read at FJ's callback, so it
    // is seen no sooner than 500000 effort units in, whatever `worker_stale`
    // says (#194; HiGHS's own FJ has the same floor).
    bool fj_stall_ends_run = false;

    // LocalMIP's counterpart (#203), default off; the presolve dispatch
    // never sets it.  (`local_mip::run` would apply its counter but never
    // end a run on it.)  When set, a worker's patience counter — effort since
    // the sink's best moved — also restarts whenever its violated-row count
    // falls to at most 90% of the count at the counter's last restart, and a
    // worker that retires (that counter crossing `worker_stale`, `per_worker`
    // spent, or its feasible random walks used up) ends the
    // `run_until_stopped` run instead of being rebuilt: SCIP's localsearch,
    // one run ended by effort without cutting violations by 10% or improving
    // the objective.
    bool local_mip_stall_ends_run = false;

    // FJ and LocalMIP: the point a rebuilt worker restarts from (#200).
    RestartPoint restart = RestartPoint::kDefault;

    // LocalMIP only, default off (#200): a rebuilt worker's weights start,
    // with probability one half, at draws from {1, 2} instead of 1 — CP-SAT's
    // restart weight draw, on LocalMIP's integer weights.
    bool randomize_restart_weights = false;

    // FJ only, off in a budget built by hand, though the solver option is on
    // by default (#206, #365, #312): each slot is cuOpt's lane
    // `slot % 16`, and its first worker starts as that lane does
    // (`lane_persona`, `apply_lane_start`), in the chain and in a
    // long-lived slot alike.
    bool fj_personas = false;

    // FJ only, off in a budget built by hand, though the solver option is on
    // by default (#218, #312): the slots on cuOpt's exchange lanes
    // (`is_exchange_slot`) search with its cardinality exchange over the
    // model's exact-k rows, in the chain and in a long-lived slot alike.
    bool fj_exchange = false;

    // This heuristic was handed nothing, and must therefore do nothing
    // (issue #106).
    //
    // `mip_heuristic_<name>_effort = 0` sizes `total` to zero, and #107
    // spells "this heuristic is excluded from the configuration" exactly
    // that way — a zero-pattern of four continuous parameters rather than a
    // separate discrete subset dimension, which is what keeps its search
    // tractable.  That reduction needs a zero budget to be worth exactly
    // what omitting the heuristic is worth, so every entry point checks
    // this alongside `ProblemView::degenerate()` and returns before any
    // setup.
    //
    // Since #167 the zero *is* the omission — `mip_heuristic_suite` is
    // gone and the effort option is the only selector — so what this
    // guarantees is no longer an equivalence between two spellings but the
    // meaning of the one that is left.  The history is worth keeping
    // because it is what the guarantee costs: `fpr_lp` draws from
    // upstream's `mip_heuristic_effort` envelope and never reads a presolve
    // option, so until #164 gave it an option of its own, zeroing `fpr`
    // left the dive-time heuristic running.
    // `run_opportunistic_loop` already declined a zero total,
    // but three of the four heuristics do real work before they reach it —
    // Scylla builds a `ContestedPdlp` (a whole `Highs` LP copy), the
    // per-config variable orders and N workers; FPR precomputes its
    // variable orders — and that work is neither free nor charged, so it
    // was invisible in the effort total while still costing wall time.
    [[nodiscard]] bool disabled() const { return total == 0; }
};

// How a heuristic runs: the worker count, the RNG base seed, the deadline,
// the log, and the one termination predicate.  Nothing in it names the
// solver (#170): the HiGHS adapter builds one with `make_exec`
// (highs_context.h), and a caller running the workers on its own threads
// builds its own.
//
// Historical note on `attempt_cap`: the deleted epoch-gated runner gave FJ a
// separate cadence (`kEpochsPerWorkerFj = 20` against 10 for the rest), on
// the grounds that "FJ's synchronization cadence matters for pool-crossover
// behaviour and a change could regress on FJ-dominant instances".  That only
// ever applied to the epoch runner — the continuous runner has always used
// this cap for FJ too — so #92 removed a constant, not a behaviour.  The
// concern was never benchmarked; recorded here so it is not lost with the
// constant, but no cadence changed for any surviving execution path.
struct ExecutionContext {
    size_t num_workers;  // highs::parallel::num_threads(), at least 1
    uint32_t base_seed;  // seeded from `random_seed` via heuristic_base_seed

    // The run's wall-clock deadline, and the only half of "should we
    // stop?" a worker thread may poll (issue #114).  Also handed as it is
    // to the layers below a heuristic's runner: `fpr_core`'s DFS and the
    // repair search under it have no `ExecutionContext` (issue #117), and
    // taking this one rather than building their own is what keeps them
    // from stopping against a different clock or limit than their runner.
    //
    // `HighsTimer::read()` is `const` and, for the solve clock, writes
    // nothing — it reads `clock_start`/`clock_time` and calls
    // `getWallTime()`.  Nothing starts or stops that clock while a
    // heuristic dispatch is in flight, so concurrent readers are safe.
    // That is what separates this from `terminated()` below, and it is why
    // every presolve heuristic can poll the deadline from inside its own
    // inner loop without a poller seat.
    //
    // In the HiGHS adapter it is the solver's own clock rather than a
    // `steady_clock` snapshot (`make_exec`): a second origin would no longer
    // agree with the `[Heur] start_s`/`end_s` the ledger emits, which the
    // tests and `bench/parse_highs_log.py` both read against this same
    // limit.  `HighsTimer` bottoms out in `high_resolution_clock` and is
    // therefore not monotonic (see `effort_ledger.h`); that risk is
    // pre-existing and is the price of one shared origin.
    Deadline deadline;

    // Where the workers' own solvers log (FJ's `FeasibilityJumpSolver`).
    // Held by reference, so it must outlive the context, and it must be a
    // working one: a default-constructed `HighsLogOptions` holds null
    // `output_flag` / `log_to_console` / `log_dev_level` pointers, which the
    // logger dereferences.  `Highs::getOptions().log_options` is one; a
    // caller without a `Highs` points those three at its own values.
    const HighsLogOptions& log_options;

    // The external half of "should we stop?", or empty when nothing
    // outside the clock can end the run.  In the HiGHS adapter it is
    // `HighsMipSolverData::terminatorTerminated()`, which *writes*
    // `mipsolver.termination_status_` when a terminator is attached — so
    // it is called only through `terminated()`, and only by one caller at
    // a time.
    std::function<bool()> terminator;

    // A caller's own stop flag, or null (#171).  The HiGHS adapter leaves
    // it null; a caller driving a worker with `run_until_stopped` points it
    // at the flag it sets to end the run.  It is read, never written, so it
    // joins the clock on the write-free side of the split above: any worker
    // thread may poll it, and it is polled wherever the deadline is — inside
    // an attempt as well as between attempts, which is what bounds a stop's
    // latency by a worker's poll cadence rather than by one attempt's budget.
    // A sub-algorithm given a `Deadline` sees it only when the caller also
    // puts it on `deadline.stop`, as a long-lived slot does (#356); without
    // that, recombine's bound-prop arm waits out its recombination.
    const std::atomic<bool>* stop = nullptr;

    // Where LocalMIP's workers retain their least-violated infeasible point
    // (#188), or null to retain nothing.  Caller-owned and thread-safe; see
    // least_violated.h.  The HiGHS adapter leaves it null, and FJ, FPR and
    // Scylla never read it.
    LeastViolatedPoint* least_violated = nullptr;

    // A caller's early-restart trigger for a `run_until_stopped` slot
    // (#189), or empty for none.  Asked on the slot's thread before every
    // attempt; true rebuilds the worker at once, from the caller's
    // `RestartSource` first, as a stall would.  It lets a worker take up a
    // peer's much better solution without waiting for its own patience to
    // run out — ReXi's "Improve"; the margin is the caller's to choose,
    // since only the caller knows both its pool's best and this worker's.
    // It names no slot, so a per-worker rule needs one `exec` per slot; a
    // shared one calls it from every slot's thread.  The presolve dispatch
    // never reads it.
    std::function<bool()> restart_now;

    // The GPU climber's latest weights, which every FJ worker `fj::run` and
    // `fj::run_until_stopped` build or reset starts from (#376), or null.
    // Thread-safe.  The HiGHS adapter sets it, in a GPU tree with the
    // long-lived race requested, on the presolve chain's context and on
    // each long-lived slot's; no other heuristic reads it.
    const SharedFjWeights* fj_start_weights = nullptr;

    // `mip_heuristic_fj_native_equal` (#462): every `FjWorker` hands FJ an
    // equality row as one `Equal` constraint rather than a `Gte` and an
    // `Lte`.  The HiGHS adapter sets it from the option on every context
    // it builds (the option's default is on, #464); off, the core's
    // default, is upstream's split.
    bool fj_native_equal = false;

    // The write-free half of "should we stop?": the caller's stop flag or
    // the wall-clock deadline.  Any worker thread may call it.
    [[nodiscard]] bool past_deadline() const {
        return (stop != nullptr && stop->load(std::memory_order_relaxed)) || deadline.expired();
    }

    // The full "should we stop?" predicate.  Three hand-rolled copies of
    // it existed before this struct.
    //
    // Not thread-safe for concurrent callers: `terminator` may write (see
    // above).  That write — not the clock read — is the whole reason this
    // one needs a single caller.  `mode_dispatch` calls it between
    // heuristics, with every parallel region already joined, and inside a
    // parallel region the worker holding `ContinuousLoopState`'s claimable
    // poller seat calls it on everyone's behalf.
    //
    // There is no longer an exception: FPR's multi-attempt inner loop used
    // to poll this directly from its own worker thread, which was a race
    // whenever a terminator was attached.  It polls `past_deadline()`
    // instead (issue #114), which is the half it actually needed, so the
    // seat is now the only route to the terminator.
    [[nodiscard]] bool terminated() const {
        return (terminator && terminator()) || past_deadline();
    }

    // Deterministic seed for worker `w`.  The runner seeds its own per-worker
    // `Rng` with this, and heuristics that pre-construct their workers seed
    // them with it too — three hand-written copies of the expression before
    // it lived here, which is three chances for one of them to drift.
    [[nodiscard]] uint32_t worker_seed(int w) const {
        return base_seed + (static_cast<uint32_t>(w) * kSeedStride);
    }
};

// Split a heuristic's slice of the effort envelope into the per-worker,
// per-attempt and staleness ceilings its workers and the runner use.
//
// `stale` is passed in rather than derived here (issue #111): it is the
// one quantity in this struct that must *not* be a function of `total`,
// and every caller knows the model's `nnz` and its heuristic's
// patience value.  See `patience_threshold` in heuristic_common.h.
inline HeuristicBudget make_budget(size_t total, size_t num_workers, size_t stale) {
    // A zero total is "this heuristic is excluded" (issue #106), so every
    // derived ceiling is zero too and `disabled()` holds.  Spelling it out
    // rather than letting the expressions below run: `attempt_cap` floors
    // at 1, so a zero budget used to license one attempt — the whole of
    // Scylla's, which charges a full PDLP solve and does not stop for
    // `attempt_cap` once started — and `stale` arrives here *unclamped*,
    // because `patience_threshold` special-cases a zero budget by skipping
    // the clamp.  Both are ceilings that only make sense above a budget
    // that exists.
    if (total == 0) {
        return HeuristicBudget{};
    }
    // Designated initialisers for the same reason `make_problem` below
    // gives them: this aggregate is five `size_t` members in a row, so a
    // mis-ordered addition converts silently between them.  #111 appended
    // the fifth.
    return HeuristicBudget{.total = total,
                           .per_worker = total / num_workers,
                           .attempt_cap = std::max<size_t>(total / (num_workers * 10), 1),
                           .stale = stale,
                           .worker_stale = std::max<size_t>(stale / num_workers, 1)};
}

// The second runner contract (#171).  FJ, LocalMIP, ruin and recombine also
// expose
//
//     size_t <ns>::run_until_stopped(const ProblemView &problem, const HeuristicBudget &budget,
//                                    const ExecutionContext &exec, int worker,
//                                    const RestartSource &source, SolutionSink &sink);
//
// which runs worker slot `worker` on the calling thread — a thread the
// caller owns, not the HiGHS task scheduler — until `exec` says stop.  It
// is the same slot loop the presolve dispatch runs N of in parallel
// (`run_on_caller_thread` in opportunistic_runner.h), with two differences:
// a stalled worker is always rebuilt rather than retiring its slot
// (`attempt_with_rebuild`), and a rebuild asks `source` for its start point
// before the sink's own pool.  The in-HiGHS dispatch does not use it.
// Scylla's (#411) takes a `scylla::Setup` built on the solving thread in
// front of these arguments, so it fits no `UntilStopped`; its exceptions to
// what follows are in scylla.h.
//
// What ends it:
//   - `exec.stop` or the deadline, both polled through `past_deadline()`
//     inside an attempt on the worker's own cadence (FJ at every upstream
//     callback, i.e. every 500000 FJ effort units or found solution;
//     LocalMIP every `kTermCheckWork` counted units or steps) and again
//     before every attempt;
//   - `exec.terminator`, before every other attempt;
//   - `budget.total`, and a `budget.attempt_cap` of 0, which returns before
//     the first attempt;
//   - `budget.stale`, the run-level patience;
//   - a worker that charges nothing even when freshly rebuilt, which
//     retires the slot: a degenerate view (returned at once, as 0), or FJ
//     built with `HIGHSINT64`, which never searches.  Ruin also returns 0
//     at once under `HIGHSINT64`, or with no cost or no non-fixed integer
//     column; it reads no `restart_now`.  Recombine returns 0 at once without
//     an objective or a non-fixed integer column, reads no `restart_now` and
//     has no worker to rebuild, so it reads no `worker_stale`.
//   - for FJ under `budget.fj_stall_ends_run`, the worker retiring: its
//     `effortSinceLastImprovement` crossing `budget.worker_stale`, or its
//     spending `budget.per_worker`, ends the run instead of a rebuild,
//     except a substituted slot's worker whose rejected lift drops the
//     slot's reduction (#387), which is rebuilt in the slot's own model;
//   - for LocalMIP under `budget.local_mip_stall_ends_run`, likewise its
//     worker retiring, with its patience counter also restarted by every
//     10% cut in its violated rows.
// `make_until_stopped_budget` lifts `total` and `stale`.  So a stop is seen
// within one poll interval, except while a worker is being built: FJ's
// solver construction, FJ's lane plan (`fj_personas`/`fj_exchange`: one
// O(nnz) structure pass, the deadline polled once ahead of it) and
// LocalMIP's cold-start construction sweep (one O(nnz) pass) poll nothing,
// as in the presolve dispatch, and Scylla's PDLP solve in flight and, unless
// the flag is on `exec.deadline.stop` too, its FPR rounding (scylla.h).
// The other exception is recombine's bound-prop arm: it takes a `Deadline`, which sees
// the flag only when the caller puts it on `exec.deadline.stop` as well.
// Without that a stop waits out the recombination in progress, and
// `attempt_cap`, at most `kRewardNominalEffort`, caps only its DFS, not its
// propagation or leaf repair, so that wait is no hard bound.  A worker is
// rebuilt when it stalls (`budget.worker_stale`; for FJ against its own
// `effortSinceLastImprovement`, for LocalMIP against effort since the
// sink's best moved) or spends `budget.per_worker`, unless a
// `*_stall_ends_run` above ends the run instead.
//
// `exec.num_workers` is not read; `worker` picks the slot's seed
// (`exec.worker_seed(worker)`) and its trace identity, for LocalMIP a slot
// other than 0 perturbs its first start, and for FJ under `fj_personas` or
// `fj_exchange` it picks the slot's lane (`lane_of`): its start persona,
// whether its first start drops the source's point, and the exchange — all
// as in the presolve dispatch.
// Returns the effort charged, cold-start construction included.
//
// Thread-safety.  Everything runs on the calling thread, and the calls into
// the caller's code are:
//   - `source`, when the slot's first worker is built and whenever a
//     stalled one is rebuilt; for ruin, before every attempt and every
//     `kWaitForSeedMs` while a slot waits for its first feasible point; for
//     recombine, before every step and every `kWaitForSeedMs` while a slot
//     waits for two pool entries;
//   - `sink`'s `on_accept`, for every offer the sink's pool accepts, on
//     this thread and outside the pool lock;
//   - `exec.terminator`, every other attempt (ruin and recombine: also every
//     `kWaitForSeedMs` while waiting for a point): this thread holds the
//     poller seat for the whole run;
//   - `*exec.stop`, a relaxed load, from inside attempts and between them;
//   - `exec.restart_now`, when set, before every attempt but the one a
//     retired worker under a `*_stall_ends_run` ends the run at;
//   - `*exec.least_violated`, when set: a lock-free read every step and an
//     `offer` at most every deadline poll (LocalMIP only).
// Several threads may each run a slot against one `sink`, `source`, `exec`
// and stop flag — `SolutionSink` is thread-safe — but then `source`,
// `terminator` and `restart_now` are called concurrently and must be
// thread-safe too.
//
// Exceptions.  Nothing here throws of its own accord beyond allocation
// failure.  An exception thrown by `source`, `on_accept` or `terminator`
// propagates out of `run_until_stopped` with the basic guarantee: the slot's
// worker is destroyed, no lock is held (`on_accept` runs outside the pool
// lock), and `sink` stays usable.  Uncaught in a `std::thread`'s body, it
// calls `std::terminate`, so a caller whose callbacks can throw catches
// around the call.

// Where a `run_until_stopped` slot takes its start point, ahead of the
// sink's own pool (#171): fill `out` with a point in the view's column
// space and return true, or return false to fall back to the pool, the
// view's incumbent and finally a fresh construction, in that order.  A
// point that is not `ncol` long, or holds a non-finite value (a NaN or
// an infinity, even on a column whose bound is infinite), is treated as a
// false.
// Any other point is used after rounding its integer columns to the nearest
// integer and clamping every column into the view's bounds (`take_restart`),
// so an arbitrary point — a crossover, an LP solution — is a legal start:
// FJ leaves the columns it never moves as it found them, and would
// otherwise report a fractional integer column as part of a solution.  FJ
// starts from the point as it is; LocalMIP perturbs it as it does any
// restart, except for slot 0's first start, which it takes unperturbed.
// `rng` is the slot's own generator, there for a source that wants to draw
// — `SolutionSink::get_restart` has this signature, so a source can forward
// to another sink's pool crossover.  Empty means no source; the presolve
// dispatch passes an empty one.
using RestartSource = std::function<bool(Rng& rng, std::vector<double>& out)>;

// A heuristic's `run_until_stopped`, as the contract above spells it: what a
// long-lived slot runs (#356).
using UntilStopped = size_t (*)(const ProblemView& problem, const HeuristicBudget& budget,
                                const ExecutionContext& exec, int worker,
                                const RestartSource& source, SolutionSink& sink);

// `source`'s point into `out`, rounded and clamped into `problem` as the
// contract above says, when there is a source and its point is usable;
// otherwise false, with `out` empty.
[[nodiscard]] bool take_restart(const RestartSource& source, Rng& rng, std::vector<double>& out,
                                const ProblemView& problem);

// Local-MIP v2's `hybrid_restart`, in place on `point` (#200; `restart.cpp`
// at shaowei-cai-group/Local-MIP 3bd2d61): each column keeps its value or,
// on an even coin, takes its `sample_random_value` — uniform over the
// column's integers when it is an integer column with both bounds finite,
// uniform over its interval when it is continuous with both bounds finite,
// and its value otherwise.  A finite integer range wider than
// `kSafeInt64DoubleRange` counts as unbounded: no `int64_t` draw covers it.
void hybrid_restart(std::vector<double>& point, const ProblemView& problem, Rng& rng);

// The point a rebuilt worker restarts from under `policy`, into `out`
// (#200), or false — with `out` empty and nothing drawn — under
// `kDefault`, or when there is no base point: then the caller takes its
// `kDefault` path.  The base is `source`'s point, else the pool's best
// entry (drawing nothing), else `problem.incumbent`; `kHybrid` then applies
// `hybrid_restart`.
[[nodiscard]] bool rebuild_restart_point(RestartPoint policy, const RestartSource& source,
                                         SolutionSink& sink, Rng& rng, std::vector<double>& out,
                                         const ProblemView& problem);

// The budget for a `run_until_stopped` slot that only the caller's stop
// should end: no ceiling on the run or on one worker, no run-level patience,
// `attempt_cap` effort between two of the runner's own checks, and a worker
// rebuilt once `patience` of its effort has gone by without moving the
// sink's best.  Both in the heuristic's own effort unit.  A `patience` of
// 0 means no gate, as it does for every `mip_heuristic_<name>_patience`
// option: the worker is then rebuilt only if it retires by itself.
inline HeuristicBudget make_until_stopped_budget(size_t attempt_cap, size_t patience) {
    constexpr size_t kUnbounded = std::numeric_limits<size_t>::max();
    return HeuristicBudget{.total = kUnbounded,
                           .per_worker = kUnbounded,
                           .attempt_cap = attempt_cap,
                           .stale = kUnbounded,
                           .worker_stale = patience == 0 ? kUnbounded : patience};
}
