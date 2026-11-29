#include "fj.h"

#include "fj_personas.h"
#include "fj_worker.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "io/HighsIO.h"
#include "opportunistic_runner.h"
#include "solution_sink.h"
#include "structure.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace fj {

namespace {

// `set_fresh_rebuilds_for_test`, `set_start_observer_for_test`.
bool g_fresh_rebuilds = false;
std::function<void(const WorkerStartForTest&)> g_start_observer;

// What building a slot's start cost (#326): `StartBudget`'s charge, and
// whether the deadline cut it short.  Zero for every start but a persona's,
// except as `FjState::pending`, which also carries a long-lived slot's
// structure pass.
struct StartCharge {
    size_t effort = 0;
    bool cut = false;
};

// A propagating slot's domains (#386) and the view its workers search,
// which points at them; behind a pointer, so the view survives `FjState`'s
// moves.
struct LaneView {
    LaneDomains domains;
    ProblemView view;
};

struct FjState {
    // Declared before `worker`, which holds a reference to `lane->view`, so
    // it is destroyed after it.
    std::unique_ptr<LaneView> lane;
    std::unique_ptr<FjWorker> worker;
    uint32_t initial_seed = 0;
    bool first_creation = true;
    // Trace-only slot identity, carried across rebuilds (#106).
    WorkerTrace trace;
    // The start the slot's first worker takes (#206); rebuilds ignore it.
    FjPersona persona = FjPersona::kSeeded;
    // Every worker of the slot searches with the exchange (#218), and with
    // its lane's weight policy (#366) and move policy (#367).
    bool exchange = false;
    FjWeightPolicy weights;
    FjMovePolicy moves;
    // `run_until_stopped`'s lane plan and first start, built with the slot
    // and booked by its first attempt.
    StartCharge pending;
};

// The lane plan of FJ slots `[first, first + count)` (#365): each slot's
// persona and whether it exchanges, and the structure both read.  All
// seeded and none exchanging, with no detection pass, unless some slot in
// the range has a persona or network-start lane under `budget.fj_personas`
// (#206, #383) or an exchange lane under `budget.fj_exchange` (#218).  The seeding rule
// (`lane_ignores_point`) needs no pass, so it holds without one.
struct Lanes {
    RowStructure structure;
    size_t first = 0;
    std::vector<FjPersona> persona;
    std::vector<uint8_t> exchange;
    // The slots in the range that propagate their bounds (#386), for the log.
    int boundprop = 0;
    // `continuous_objective_model`, read for the lanes' weight policy (#366)
    // only if a slot in the range is one of `lane_reads_objective`'s.
    bool continuous_objective = false;
    // `extreme_hub_model`, read for the move policy (#367) only if a slot in
    // the range is lane 9.
    bool extreme_hub = false;
    // The detection pass's charge (#326), one read of every nonzero, and the
    // objective's, one read of every cost, and the hub's, one read of every
    // nonzero.
    size_t effort = 0;
    bool detected = false;
};

Lanes plan_lanes(const ProblemView& problem, const HeuristicBudget& budget,
                 const ExecutionContext& exec, size_t first, size_t count) {
    Lanes out{.first = first,
              .persona = std::vector<FjPersona>(count, FjPersona::kSeeded),
              .exchange = std::vector<uint8_t>(count, 0)};
    const auto lane_needs_pass = [&](size_t slot) {
        // A seeded lane reads the structure for its network start (#383).
        return (budget.fj_personas &&
                (kLanePersonas[lane_of(slot)] != FjPersona::kSeeded || lane_runs_network(slot))) ||
               (budget.fj_exchange && is_exchange_slot(slot));
    };
    bool needed = false;
    bool reads_objective = false;
    bool reads_hub = false;
    for (size_t slot = first; slot < first + count; ++slot) {
        needed = needed || lane_needs_pass(slot);
        reads_objective = reads_objective || (budget.fj_personas && lane_reads_objective(slot));
        reads_hub = reads_hub || (budget.fj_personas && lane_reads_hub(slot));
        out.boundprop += budget.fj_personas && lane_propagates(slot) ? 1 : 0;
    }
    if (reads_objective && !exec.past_deadline()) {
        out.continuous_objective = continuous_objective_model(problem);
        out.effort += static_cast<size_t>(problem.ncol);
    }
    if (reads_hub && !exec.past_deadline()) {
        out.extreme_hub = extreme_hub_model(problem);
        out.effort += problem.nnz;
    }
    // `kPersonaNnzLimit` bounds the pass for the exchange as well: it is one
    // pass, charged to FJ's effort, and not cut short by the deadline, which
    // is polled once ahead of it — the dispatch would stop at its first poll.
    if (!needed || problem.nnz > kPersonaNnzLimit || exec.past_deadline()) {
        return out;
    }
    out.structure = detect_structure(problem);
    out.effort += problem.nnz;
    out.detected = true;
    for (size_t i = 0; i < count; ++i) {
        const size_t slot = first + i;
        if (budget.fj_personas) {
            out.persona[i] = lane_persona(out.structure, problem.nnz, slot);
        }
        out.exchange[i] =
            budget.fj_exchange && is_exchange_slot(slot) && !out.structure.exact_k.empty() ? 1 : 0;
    }
    return out;
}

void log_lanes(const Lanes& lanes, const ExecutionContext& exec) {
    if (!lanes.detected) {
        return;
    }
    const auto slots_with = [&](FjPersona p) {
        return static_cast<int>(std::ranges::count(lanes.persona, p));
    };
    const auto kind = [&](RowKind k) { return static_cast<int>(lanes.structure.count_of(k)); };
    highsLogDev(exec.log_options, HighsLogType::kVerbose,
                "[FjPersonas] partitioning=%d packing=%d covering=%d cardinality=%d "
                "precedence=%d flow=%d exact_k=%d slots_covering=%d slots_exact_k=%d "
                "slots_exchange=%d slots_completion=%d slots_covering_completion=%d "
                "slots_ambiguous_lock=%d slots_ordinal_midpoint=%d slots_precedence=%d "
                "slots_affine=%d affine_rows=%d slots_boundprop=%d\n",
                kind(RowKind::kPartitioning), kind(RowKind::kPacking), kind(RowKind::kCovering),
                kind(RowKind::kCardinality), kind(RowKind::kPrecedence),
                kind(RowKind::kFlowConservation), static_cast<int>(lanes.structure.exact_k.size()),
                slots_with(FjPersona::kCovering), slots_with(FjPersona::kExactK),
                static_cast<int>(std::ranges::count(lanes.exchange, uint8_t{1})),
                slots_with(FjPersona::kCompletion), slots_with(FjPersona::kCoveringCompletion),
                slots_with(FjPersona::kAmbiguousLock), slots_with(FjPersona::kOrdinalMidpoint),
                slots_with(FjPersona::kPrecedence), slots_with(FjPersona::kAffine),
                static_cast<int>(lanes.structure.affine_rows), lanes.boundprop);
}

// Slot `worker_idx`, with no worker built yet.  Its first worker is pinned
// to `random_seed + worker_idx`, so worker 0 matches vanilla FJ's seed.
// The trace carries the slot's lane when the lane table is on.
FjState make_state(const ExecutionContext& exec, const HeuristicBudget& budget, const Lanes& lanes,
                   int worker_idx) {
    // The `random_seed` option itself: `base_seed` is it plus
    // `kBaseSeedOffset` (`heuristic_base_seed`), so this is the exact
    // inverse, in the same modular `uint32_t` arithmetic.
    const uint32_t random_seed_opp = exec.base_seed - kBaseSeedOffset;
    const auto slot = static_cast<size_t>(worker_idx);
    const size_t i = slot - lanes.first;
    const int lane = budget.fj_personas ? static_cast<int>(lane_of(slot)) : -1;
    return FjState{
        .initial_seed = random_seed_opp + static_cast<uint32_t>(worker_idx),
        .trace = WorkerTrace{.worker = worker_idx, .lane = lane},
        .persona = lanes.persona[i],
        .exchange = lanes.exchange[i] != 0,
        .weights = budget.fj_personas ? lane_weight_policy(slot, lanes.continuous_objective)
                                      : FjWeightPolicy{},
        .moves = budget.fj_personas ? lane_move_policy(slot, lanes.extreme_hub, exec.base_seed)
                                    : FjMovePolicy{}};
}

// An attempt of at most `run_cap` that first books `start`.  A start the
// deadline cut short ends the attempt with its charge alone, and the runner
// then stops on the clock (#326).  So does one that fills the cap: FJ
// checks its limit only at a callback, so a zero-cap attempt would add a
// callback period on top.  The attempt still reports the whole start, which
// can exceed run_cap: the work was done, so it is booked.
template <class Attempt>
AttemptResult attempt_after_start(StartCharge start, size_t run_cap, Attempt&& attempt) {
    if (start.cut || start.effort >= run_cap) {
        return {.effort = start.effort};
    }
    AttemptResult result = std::forward<Attempt>(attempt)(run_cap - start.effort);
    result.effort += start.effort;
    return result;
}

// The lane table's start for the slot's first worker, in place of `start`:
// with its propagated domains, built here and kept in `state.lane` for the
// slot's whole run (#386), and with a pivoting lane's kept network tree into
// `basis` (#384).  Returns what it cost.
StartCharge lane_first_start(FjState& state, const ProblemView& problem,
                             const HeuristicBudget& budget, const ExecutionContext& exec,
                             const Lanes& lanes, std::vector<double>& start,
                             FjNetworkBasis& basis) {
    const auto slot = static_cast<size_t>(state.trace.worker);
    if (lane_propagates(slot)) {
        state.lane = std::make_unique<LaneView>();
    }
    // The worker's effort, which the start's charge comes off, sets the
    // affine start's share of it (#371).
    StartBudget start_budget(exec, budget.per_worker);
    apply_lane_start(slot, state.persona, problem, lanes.structure, state.initial_seed, start,
                     start_budget, state.lane ? &state.lane->domains : nullptr,
                     lane_pivots(slot) ? &basis : nullptr);
    if (state.lane) {
        state.lane->view = with_domains(problem, state.lane->domains);
        highsLogDev(exec.log_options, HighsLogType::kVerbose,
                    "[FjPersonas] slot=%d boundprop_passes=%d bounds_tightened=%d\n",
                    state.trace.worker, state.lane->domains.passes,
                    static_cast<int>(state.lane->domains.tightened));
    }
    return {.effort = start_budget.effort(), .cut = start_budget.expired()};
}

// Put a fresh worker in the slot, replacing a finished one.  A lane start's
// charge comes back for the caller to add to the attempt, and is already
// taken off the worker's own budget and added to its trace base.
StartCharge build_worker(FjState& state, Rng& rng, const ProblemView& problem,
                         const HeuristicBudget& budget, const ExecutionContext& exec,
                         SolutionSink& sink, const RestartSource& source, const Lanes& lanes) {
    // A slot's first worker is not a restart, so `budget.restart` is not
    // read for it (#200).
    const bool restart = !state.first_creation;
    uint32_t seed;
    if (state.first_creation) {
        seed = state.initial_seed;
        state.first_creation = false;
    } else {
        seed = static_cast<uint32_t>(rng());
    }
    // The caller's source first (only `run_until_stopped` passes one), then
    // the pool, then the dispatch snapshot.  Pool before snapshot is the
    // order LocalMIP's `resolve_worker_start` uses, and the reason dropping
    // the live `mipdata->incumbent` read (issue #98) costs FJ nothing.  The runner
    // rebuilds a stalled worker inside the parallel region, and that rebuild
    // used to warm-start from whatever a peer had just found; the pool holds
    // every such solution (`IncumbentSink` seeds it from the incumbent and
    // every accept goes through it) and `copy_best` takes its own lock, so
    // this reads the same material without racing a concurrent
    // `addIncumbent`.
    //
    // `kBest` is this order already, so only `kHybrid` changes the point;
    // with no point at all it falls back to it, as `kDefault` would.
    std::vector<double> start;
    if (!restart || !rebuild_restart_point(budget.restart, source, sink, rng, start, problem)) {
        // A source that just declined is not asked twice.
        const bool ask_source = !restart || budget.restart == RestartPoint::kDefault;
        if (!(ask_source && take_restart(source, rng, start, problem)) && !sink.copy_best(start)) {
            start = problem.incumbent;
        }
    }
    // The lane table sets the first worker's start only (#206, #365).
    StartCharge charge;
    const auto slot = static_cast<size_t>(state.trace.worker);
    // A pivoting lane's kept network tree (#384), for its first worker.
    FjNetworkBasis basis;
    if (!restart && budget.fj_personas) {
        charge = lane_first_start(state, problem, budget, exec, lanes, start, basis);
    }
    // The model every worker of the slot searches: its propagated domains',
    // if it has them.
    const ProblemView& searched = state.lane ? state.lane->view : problem;
    if (g_start_observer) {
        g_start_observer({.slot = state.trace.worker,
                          .rebuild = restart,
                          .exchange = state.exchange,
                          .start = start,
                          .upper = *searched.col_upper});
    }
    // Carry the outgoing worker's charge into the replacement's trace base,
    // so the `[HeurSol] effort_at` of this slot keeps rising instead of
    // restarting with the fresh `WorkerBudgetState` (#106).  Nothing about
    // what the budget counts changes: `base_` still starts at zero.  A
    // persona start's charge goes in the base too, and comes off the
    // worker's budget, since FJ's own counter cannot start above zero.
    if (state.worker) {
        state.trace.effort_base = state.worker->traced_effort();
    }
    state.trace.effort_base += charge.effort;
    const size_t per_worker = budget.per_worker - std::min(budget.per_worker, charge.effort);
    // `budget.worker_stale` is this worker's share of the dispatch's
    // absolute patience ceiling (issue #111) — the `nnz << 8` FJ used to
    // compute from its own copy of the matrix, now sized once alongside every
    // other heuristic's.
    // An exchange slot's rebuilt workers exchange too (#218): it is a move,
    // not a start.
    const std::span<const ExactKRow> exchange_rows =
        state.exchange ? std::span<const ExactKRow>(lanes.structure.exact_k)
                       : std::span<const ExactKRow>();
    // The model, the exchange rows and the absent cutoff are the slot's, so
    // a rebuild resets the worker it has (#323): as a fresh one would search.
    if (state.worker && !g_fresh_rebuilds) {
        state.worker->reset(start, seed, per_worker, budget.worker_stale, state.trace);
    } else {
        state.worker = std::make_unique<FjWorker>(
            searched, exec, sink, per_worker, budget.worker_stale, seed, std::move(start),
            state.trace, std::numeric_limits<double>::infinity(), exchange_rows);
        state.worker->set_weight_policy(state.weights);
        state.worker->set_move_policy(state.moves);
    }
    if (!basis.arcs.empty()) {
        state.worker->set_network_basis(std::move(basis), lane_pivot_temperature(slot));
    }
    return charge;
}

}  // namespace

DispatchOutcome run(const ProblemView& problem, const HeuristicBudget& budget,
                    ExecutionContext& exec, SolutionSink& sink) {
    return run(problem, budget, exec, sink, {});
}

DispatchOutcome run(const ProblemView& problem, const HeuristicBudget& budget,
                    ExecutionContext& exec, SolutionSink& sink,
                    const std::function<bool()>& found_elsewhere) {
    if (problem.degenerate() || budget.disabled()) {
        return {};
    }

    const RestartSource no_source;
    const Lanes lanes = plan_lanes(problem, budget, exec, 0, exec.num_workers);
    log_lanes(lanes, exec);

    // No setup to abandon, so this dispatch can only ever report a plain
    // effort count.  MakeState below builds no worker at all — it returns
    // a null slot plus three scalars — and the `FjWorker` is constructed
    // lazily in the RunAttempt callback, which `run_opportunistic_loop`
    // reaches only *after* `should_stop`, whose first act is the deadline
    // poll.  So an already-expired dispatch never constructs one: FJ has
    // nothing ahead of that gate to give up on, where FPR and Scylla
    // precompute variable orders ahead of it and therefore can (#117).
    // The lane plan above (#206, #365) is the one exception, and not worth a
    // bail: one O(nnz) classification pass, only with
    // `mip_heuristic_fj_personas` or `mip_heuristic_fj_exchange` on, and one
    // O(ncol) read of the costs when a slot is on lane 3, 9 or 15 (#366),
    // and one O(nnz) extreme-hub read when a slot is on lane 9 (#367),
    // each skipped past the deadline and charged to this dispatch, out of
    // its total (#326).  The lane starts themselves run in `build_worker`, behind
    // the gate, charged to the slot's first attempt, and stop at the
    // deadline.  This does not touch the narrower standing caveat that once
    // construction has begun nothing bounds it — the deadline is polled
    // between attempts, not inside `FjWorker`'s constructor.
    HeuristicBudget search = budget;
    search.total -= std::min(search.total, lanes.effort);
    DispatchOutcome outcome = run_opportunistic_loop(
        exec, search,
        [&exec, &budget, &lanes](int worker_idx, Rng& /*rng*/) -> FjState {
            return make_state(exec, budget, lanes, worker_idx);
        },
        [&](FjState& state, Rng& rng, size_t run_cap) -> AttemptResult {
            StartCharge start;
            if (!state.worker || state.worker->finished()) {
                start = build_worker(state, rng, problem, budget, exec, sink, no_source, lanes);
            }
            return attempt_after_start(start, run_cap, [&](size_t cap) {
                AttemptResult attempt = state.worker->run_attempt(cap);
                // Asked even after an improving attempt, so a find from
                // elsewhere is not carried over to reset a later one; not
                // after a zero-effort one, which retires the slot before the
                // runner notes it, so the find would be lost.
                if (attempt.effort + start.effort > 0 && found_elsewhere && found_elsewhere()) {
                    attempt.found_improvement = true;
                }
                return attempt;
            });
        });
    outcome.effort += lanes.effort;
    return outcome;
}

size_t run_until_stopped(const ProblemView& problem, const HeuristicBudget& budget,
                         const ExecutionContext& exec, int worker, const RestartSource& source,
                         SolutionSink& sink) {
    if (problem.degenerate()) {
        return 0;
    }
    // The slot is its lane, as in the chain (#365): its plan is for this
    // slot alone, so a slot whose lane needs no structure runs no pass.
    // Planned, and the first worker built, by the first attempt, which books
    // both: a run stopped before it does neither.
    Lanes lanes;
    return run_on_caller_thread(
        exec, budget, worker, [](int /*worker_idx*/, Rng& /*rng*/) { return FjState{}; },
        [&](FjState& state, Rng& rng, size_t run_cap) -> AttemptResult {
            if (!state.worker) {
                lanes = plan_lanes(problem, budget, exec, static_cast<size_t>(worker), 1);
                state = make_state(exec, budget, lanes, worker);
                state.pending =
                    build_worker(state, rng, problem, budget, exec, sink, source, lanes);
                state.pending.effort += lanes.effort;
            }
            // A retired worker ends the run: zero effort retires the slot.
            if (budget.fj_stall_ends_run && state.worker->finished()) {
                return {};
            }
            auto rebuild = [&] {
                build_worker(state, rng, problem, budget, exec, sink, source, lanes);
            };
            if (exec.restart_now && exec.restart_now()) {
                rebuild();
            }
            return attempt_after_start(std::exchange(state.pending, {}), run_cap, [&](size_t cap) {
                return attempt_with_rebuild(state.worker, cap, rebuild);
            });
        });
}

void set_fresh_rebuilds_for_test(bool fresh) {
    g_fresh_rebuilds = fresh;
}

void set_start_observer_for_test(std::function<void(const WorkerStartForTest&)> observer) {
    g_start_observer = std::move(observer);
}

}  // namespace fj
