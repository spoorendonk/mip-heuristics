#pragma once

// Long-lived mode's owner, queue and sink (#332).  The plug-in sites HiGHS
// calls are in long_lived.h; this is the adapter side, free to be C++23.
//
// The threading rule this file exists to keep: **only the solving thread
// calls `trySolution` or reads `mipdata` (or `model_`, which a restart
// overwrites) while B&B can run.**  `addIncumbent` asserts
// `!parallelLockActive()` and writes every B&B worker's bounds, so a
// heuristic thread that called it would race the search.  A producer
// therefore touches four things only: the `SolutionQueue`, the owner's
// stop flag and deadline, a `LongLivedSink` built for it on the solving
// thread, and the slots' `ProblemView` (#356).  The view points into
// `model_` and `mipdata`'s row-wise matrix and locks, which only
// `runSetup` and `performRestart` write: it is built after the one, every
// slot is joined at the top of the other (`restart_long_lived`), and a new
// one is built over the new model once its `runSetup` has run
// (`resume_long_lived`, #361).
// Everything that reaches HiGHS goes through `drain`.

#include "deadline.h"
#include "heuristic_context.h"
#include "incumbent_sink.h"
#include "solution_pool.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

class HighsMipSolver;
class HighsOptions;

namespace scylla {
struct Setup;
}

namespace heuristics {

// One long-lived slot (#356): heuristic `name` running `run` as slot `worker`
// of its kind, offering under `source`, restarting from the shared pool by
// `policy`.
struct LongLivedSlotSpec {
    const char* name = nullptr;
    int source = 0;
    // Null for the pump slot (#414): `scylla::run_until_stopped` takes a
    // `scylla::Setup` in front, which the owner builds (`start_slots`).
    UntilStopped run = nullptr;
    HeuristicBudget budget;
    SolutionPool::RestartPolicy policy = SolutionPool::RestartPolicy::kMixed;
    int worker = 0;
};

// The slots `options` asks for, on a model of `nnz` nonzeros:
// `mip_heuristic_long_lived_threads` of them, dealt round-robin in chain
// order to FJ, LocalMIP, Scylla (the pump, #414), ruin and recombine, those
// whose effort option is above zero (FJ also needs
// `mip_heuristic_run_feasibility_jump`, and the pump is left out under
// `long_lived_pump_withheld`).  Slot `i` of a heuristic is its worker `i`,
// for its seed.  Each gets one chain worker's attempt cap and patience at one
// worker, and no other ceiling; `start_slots` raises a pump's to what its
// PDLP needs to reach a rounding.  Empty when `mip_heuristic_long_lived` is
// off, the thread count is 0 or none of the five runs.  Defined beside the
// chain table (mode_dispatch.cpp).
[[nodiscard]] std::vector<LongLivedSlotSpec> long_lived_slot_specs(const HighsOptions& options,
                                                                   size_t nnz);

// Whether `slots` long-lived threads beside the scheduler's `threads`
// workers ask for more threads than the machine's `hardware` (#335).  The
// slots run on top of `threads`, never out of it, so B&B's search does not
// change with their number; at HiGHS's default `threads`, one per physical
// core, they take the SMT siblings where there are any, and on a machine
// without SMT every slot oversubscribes.  False with no slots, and with a
// `hardware` of 0, what `std::thread::hardware_concurrency` returns when it
// cannot tell.
[[nodiscard]] constexpr bool long_lived_oversubscribes(int threads, size_t slots,
                                                       unsigned hardware) {
    return slots != 0 && hardware != 0 && static_cast<size_t>(threads) + slots > hardware;
}

// Whether a solve runs the whole-solve GPU race (#340), the only one (#423):
// `mip_heuristic_long_lived` and `mip_heuristic_fj_gpu` on and FJ's chain
// entry enabled (its effort above zero and
// `mip_heuristic_run_feasibility_jump`), whatever
// `mip_heuristic_long_lived_threads` says, and `mip_heuristic_presolve_only`
// off: the owner starts before that exit, so a presolve-only run would race
// only the chain's wall time.  Always false in a tree without
// `MIP_HEURISTICS_HAS_GPU_FJ`.  Where it is false, a main solve with
// `mip_heuristic_fj_gpu` on and FJ's chain entry enabled warns that the
// option is ignored (`run_presolve`).  Defined beside the chain table
// (mode_dispatch.cpp).
[[nodiscard]] bool long_lived_gpu_requested(const HighsOptions& options);

// Whether Scylla is enabled and its slot is withheld all the same: the GPU
// race is requested (#429).  A CUDA build has no CPU PDLP at run time, and
// the race has the device for the whole solve, so no slot takes it; the race
// needs FJ, so a deal without the pump is never empty.  On the options alone,
// not on whether the race still runs: the deal must survive a restart, and a
// device the race failed on is not PDLP's either.  Always false in a tree
// without `MIP_HEURISTICS_HAS_GPU_FJ`, whose PDLP runs on the CPU.  Defined
// beside the chain table (mode_dispatch.cpp).
[[nodiscard]] bool long_lived_pump_withheld(const HighsOptions& options);

// Why the slots were stopped, for their `[Heur] stopped_by`.
enum class SlotStop : uint8_t { kRestart, kEnd };

// Most solutions the queue holds between two drains.  A poll point comes
// before every B&B node batch, so the queue only has to bridge one batch
// (or one root-node stage); a producer that outruns it loses its worst
// points, never its best.
inline constexpr size_t kLongLivedQueueCapacity = 16;

// Bounded multi-producer queue of solutions in the presolved space, drained
// on the solving thread.
//
// `push` filters against a copy of HiGHS's bound that only the solving
// thread refreshes (`publish`), as `IncumbentSink::reaches_highs` does
// against its own: a stale copy is only ever too high, so it lets a point
// through and never loses one HiGHS could store.  The copy lives under the
// queue's lock with the epoch it belongs to, because a bound is meaningless
// in another epoch's space; `push` takes that lock anyway.
class SolutionQueue {
public:
    struct Entry {
        // `HighsMipSolverData::numRestarts` of the space `x` is in.
        int epoch = 0;
        int source = 0;
        HighsObjective objective;
        std::vector<double> x;
    };

    SolutionQueue();

    // Producer side, any thread.  Refuses a point from an older epoch, or
    // one of the current epoch that cannot improve the published bound
    // (unless the MIP solution callback sees every `trySolution`).  When
    // full, the point replaces an entry of an older epoch than its own if
    // there is one (#356), else the worst entry if it ranks better, else it
    // is refused.  A NaN objective ranks as +inf.  Returns whether it was
    // queued.
    [[nodiscard]] bool push(int epoch, int source, const HighsObjective& objective,
                            const std::vector<double>& x);

    // Producer side, any thread: a point the pool refused as crowded (#432).
    // Holds the best one that clears the published bound by the pool's margin,
    // apart from the entries `push` keeps and displacing none of them; refuses
    // it when its epoch is not the published one or no tries are left.
    // Returns whether it was taken.
    [[nodiscard]] bool push_crowded(int epoch, int source, const HighsObjective& objective,
                                    const std::vector<double>& x);

    // Solving thread: move every entry into `out` (cleared first), and the
    // crowded one, if any, into `crowded`, whose buffer is reused.  Returns
    // whether there was one.
    [[nodiscard]] bool take(std::vector<Entry>& out, Entry& crowded);

    // Solving thread: the bound, epoch, callback state and whether crowded
    // points may still be tried, which producers filter against from now on.
    // Entries of an older epoch still queued are dropped and counted in the
    // return value.
    size_t publish(int epoch, double bound, bool callback_sees_all, bool tries_left);

private:
    std::mutex mtx_;
    std::vector<Entry> entries_;
    Entry crowded_;
    bool has_crowded_ = false;
    int epoch_ = 0;
    double bound_ = std::numeric_limits<double>::infinity();
    bool callback_sees_all_ = true;
    bool tries_left_ = true;
};

// What `LongLived` (long_lived.h) allocates when the option is on: the
// queue, the solution pool every producer shares (#333), the producers'
// stop flag, and the threads it joins at `cleanupSolve`.  Constructed,
// started, drained and stopped on the solving thread; producers see only
// `stop_requested`, `past_deadline`, the queue and the pool, the last
// through the sinks and restart sources built for them.
//
// The pool belongs to one epoch, as a sink does: a restart changes the
// presolved space, so it replaces the pool with one over the new columns,
// holding the old pool's members that are feasible there (`carry_pool`,
// `resume`; #362) and the incumbent.  A producer still holding the old pool
// keeps it alive and offers into it harmlessly; its queued points are
// dropped at the drain.  Within an epoch the pool holds HiGHS's latest
// incumbent at each drain where the bound moved, whatever found it
// (`drain`; incumbents found between two drains reach it as the last), and
// the chain's final pool (`seed`).
//
// No producer calls `terminatorTerminated()`: it writes
// (`ExecutionContext::terminator`, heuristic_context.h).  The solving
// thread's own checks end the solve, and `cleanupSolve` stops the owner.
class LongLivedOwner {
public:
    // Publishes HiGHS's bound to the queue, then calls the start hook if a
    // test set one.  On the solving thread, after setup.
    explicit LongLivedOwner(HighsMipSolver& mipsolver);
    // `stop()`, swallowing a producer's exception: a solve that threw
    // past `cleanupSolve` is already failing.
    ~LongLivedOwner();
    LongLivedOwner(const LongLivedOwner&) = delete;
    LongLivedOwner& operator=(const LongLivedOwner&) = delete;

    // Run `body` on a thread of its own until it returns.  It must return
    // soon after `stop_requested()` turns true.  An exception it throws is
    // kept and rethrown by `rethrow`.  Solving thread, before `stop`.
    void start(std::function<void(LongLivedOwner&)> body);

    // Raise the stop flag and join every thread.  Idempotent until the next
    // `resume`: the first call's time is the one `charge_slots` measures
    // joins from.  Solving thread.
    void stop();

    // Postsolve every pool member to the original space, tag with it, for
    // `resume` to crush into the next epoch's (#362).  Solving thread, at
    // the top of `performRestart`: after the drain, every thread joined, and
    // before the postsolve stack takes the cuts or the new presolve's
    // reductions.
    void carry_pool();

    // Lower the stop flag after a restart's `stop` and `charge_slots`
    // (#361), so `start_slots` can start the slots again over the new
    // presolved model, publish the new epoch to the queue, and swap in the
    // new epoch's pool: the carried members feasible on the new model
    // (`crush_feasible`), each under its tag, then HiGHS's incumbent, whose
    // carried twin keeps its tag unless the incumbent is better by
    // `kImprovementObjMargin`.  It is fed under the generic tag, or, with a
    // radius and the same incumbent as at `carry_pool`, the remembered one
    // (#438); with a radius a carried twin of equal cost goes in under the
    // tag the incumbent is fed under, not its own (#444).  The incumbent is
    // fed unchecked, as in every epoch: HiGHS itself holds it.  When a slot
    // or the GPU race will run, a member the new presolve made cheaper (it
    // fixed a column at a better value) and better than HiGHS's bound, both
    // by `kImprovementObjMargin`, is queued too, under the same tag, since
    // the pool would refuse a slot's copy of it as a twin.  Logs
    // `[LongLivedCarry]` at dev-verbose.  Solving thread, every thread
    // joined, the new `runSetup` done.
    void resume();

    // Start one thread per spec (#356), each running its heuristic's
    // `run_until_stopped` over one view of the presolved model, built here
    // unless the GPU race built it, and shared by every slot (the GPU race's
    // too), with a `LongLivedSink` and a restart source
    // of its own.  Each slot's `exec` carries the owner's stop flag (on its
    // deadline too, for recombine's bound-prop arm and its FPR DFS), the
    // solve's deadline, no terminator and one worker.  Each sink and source
    // belongs to the epoch it is built in.  The pump slots (#414) start
    // last, once their `scylla::Setup` is built here (the LP copies and the
    // variable orders, which only the solving thread may build); it goes
    // with the slots, so a restart builds it again over the new model, and
    // its LP sizes their budgets (`scylla::until_stopped_rounding_budget`).
    // A setup that is not built (the deadline, or a model with no column, row
    // or nonzero) leaves them out, with a dev-verbose `[LongLivedPump]`
    // line.  Does nothing when `specs` is empty, the owner is stopped (until
    // `resume`), the slots already run, or the deadline has passed.  Solving
    // thread, once the presolve chain has returned or after a restart's
    // `resume`.  How many it started.
    [[nodiscard]] size_t start_slots(std::span<const LongLivedSlotSpec> specs);

    // Start the whole-solve GPU race (#340) on a thread of its own when
    // `long_lived_gpu_requested`: `fj::race_long_lived` over the slots'
    // view (built here if no slot has built it yet), offering through a
    // `LongLivedSink` tagged FJ as slot `mip_heuristic_long_lived_threads`,
    // past every CPU slot's, restarting by `kMixed`.  Its `exec` is a
    // slot's.  Does nothing when the race already runs, the owner is
    // stopped (until `resume`) or the deadline has passed.  Solving thread,
    // right after setup (`LongLived`) or after a restart's `resume`.
    void start_gpu();

    // Book every slot's effort, one `[Heur] phase=longlived` line each, and
    // drop the slots.  `stopped_by` is `deadline` when the time limit came
    // before the stop, else `why` (`restart` or `end`), or `done` when the
    // slot returned before either; `join_ms` is how long after the first of
    // the two it returned, 0 for `done`.  The GPU race's line, last, is
    // `name=fj` with its `gpu_steps`, and `gpu_context=pending` when it
    // ended before the CUDA context existed; its warning, if it failed,
    // goes out here (`fj::warn_gpu_failure`).  Solving thread, after `stop`.
    void charge_slots(SlotStop why);

    // Rethrow the first exception a producer ended with, if any.  After
    // `stop`.
    void rethrow();

    // Admit HiGHS's incumbent to the pool if its bound has fallen since the
    // pool last saw it.  HiGHS does not record which of its components
    // found an incumbent, so B&B, its own heuristics, sub-MIPs and
    // `fpr_lp`'s dives share one origin, `kSolutionSourceHeuristic`, the
    // generic tag `HighsSink` already seeds the incumbent with.  Then publish the current epoch
    // (dropping older entries), take the queue and hand HiGHS, best first,
    // every entry that may still improve its bound (all of them while the
    // MIP solution callback sees every `trySolution`), each under its own
    // source tag, and last the best crowded point, if it may improve the
    // bound and tries are left.  Then admit the incumbent again if an entry moved it,
    // under that entry's tag: it is in the pool already unless evicted
    // since, and the twin rule keeps a second copy out.  Last, republish the
    // bound.  Solving thread.
    void drain();

    // The current epoch's shared pool, for a `LongLivedSink`.  A restart's
    // pool is fed the incumbent when it is swapped in, so it is never
    // empty while HiGHS has one with a bound.  Solving thread.
    [[nodiscard]] const std::shared_ptr<SolutionPool>& pool();

    // A `RestartSource` over the current epoch's pool, by `policy`
    // (`SolutionPool::get_restart`): the best member, or a diverse one.
    // Built on the solving thread; callable from any thread.  Bound to the
    // epoch it was built in: after a restart it still serves that epoch's
    // points, in the old presolved space, so a producer builds a new one
    // with its new sink.
    [[nodiscard]] RestartSource restart_source(SolutionPool::RestartPolicy policy);

    // Copy the chain's final pool into the shared one, each entry under its
    // own tag, then admit the incumbent: with a radius, whether or not the
    // bound has fallen since it was last fed, both it and the chain's copy
    // under the remembered tag (`incumbent_origin_`), the chain's if its
    // sink installed it, and an incumbent without a bound, or the chain's
    // generic copy of one, is left out (#445).  On the solving thread, when
    // the presolve chain returns (`run_sequential`).
    void seed(IncumbentSink& chain);

    // One `[LongLivedPool]` dev-verbose line: the epoch, the members and
    // their origins best first, as HiGHS's display-line source codes.
    // Solving thread.
    void log_pool();

    // Producer side, any thread.
    [[nodiscard]] bool stop_requested() const { return stop_.load(std::memory_order_acquire); }
    [[nodiscard]] bool past_deadline() const { return deadline_.expired(); }
    [[nodiscard]] SolutionQueue& queue() { return queue_; }

    // Entries handed to `trySolution`, and entries dropped for being from
    // an older epoch.  Any thread.
    [[nodiscard]] size_t submitted() const { return submitted_.load(std::memory_order_relaxed); }
    [[nodiscard]] size_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

    // Test only: called with the solver and the owner at the end of the
    // owner's constructor, on the solving thread, so a test can build a
    // `LongLivedSink` and start a producer before any heuristic of #334
    // exists.  Set it around `Highs::run` on the thread that runs it;
    // empty by default.
    using StartHook = std::function<void(HighsMipSolver&, LongLivedOwner&)>;
    static void set_start_hook(StartHook hook);

    // The hardware threads this process may run on, which
    // `long_lived_oversubscribes` weighs the slots against: the CPU
    // affinity set on Linux, which `taskset`, a container's cpuset or a
    // capped local CI narrows and `hardware_concurrency` does not see (a
    // CPU quota, as `docker --cpus` sets, does not narrow it);
    // `hardware_concurrency` elsewhere.  Solving thread.
    [[nodiscard]] unsigned hardware_threads() const { return hardware_threads_; }
    // Test only, from the start hook: the count to weigh against instead,
    // so a test need not start one slot per hardware thread of its machine.
    void set_hardware_threads(unsigned n) { hardware_threads_ = n; }

    // Test-only: whether the slots' view stands, over whichever model it was
    // built on, and whether a device has failed this solve.
    [[nodiscard]] bool view_built() const { return view_.has_value(); }
    [[nodiscard]] bool gpu_failed() const { return gpu_failed_; }

private:
    // A running slot; long_lived.cpp.
    struct Slot;
    struct CarriedMember {
        // In the space it left.
        double objective = 0.0;
        int source = 0;
        std::vector<double> x;
    };

    // Set the stop flag and join every owner thread.  `stop` without the
    // clock read, for the destructor, which must not throw.
    void join_threads();
    // Start the thread of the slot just appended to `slots_`.
    void launch(Slot& slot);
    // Build `pump_setup_` for `pumps`, all of one budget, and raise their
    // budgets to it.  False, with the reason logged, when there is none to
    // run on.
    [[nodiscard]] bool build_pump_setup(std::span<LongLivedSlotSpec> pumps);
    // The pump slots' objective-cut record, dev-verbose.  Slots joined.
    void log_pump() const;
    // The slots' view, built over the current model if it is not yet.
    const ProblemView& view();
    // A slot's `exec` and the deadline it carries: the owner's stop flag on
    // both.
    [[nodiscard]] Deadline slot_deadline() const;
    void publish();
    // An empty pool over the current epoch's columns, which the caller feeds.
    void swap_pool();
    // Replace the pool, the carried members left out, if HiGHS has restarted
    // since it was built: no `resume` ran, so the solve is ending.
    void sync_epoch();
    // The tag a restart's pool is fed the incumbent under (`resume`,
    // `sync_epoch`).
    [[nodiscard]] int restart_origin() const;
    // Admit `mipdata->incumbent` under `origin`, and remember it, if HiGHS's
    // bound is below the one last fed.
    void feed_incumbent(int origin);
    // Admit it under the remembered tag: there is an incumbent.
    void admit_incumbent();
    // Whether a member of objective `value` is HiGHS's incumbent, which must
    // have a bound: its twin, and neither beats the other by the margin, as a
    // better twin is one HiGHS refused.
    [[nodiscard]] bool is_incumbent(double value, const std::vector<double>& x) const;

    HighsMipSolver& mipsolver_;
    SolutionQueue queue_;
    // Read and replaced on the solving thread only; producers hold copies.
    std::shared_ptr<SolutionPool> pool_;
    // `numRestarts` of the space `pool_` is in.
    int pool_epoch_;
    // `highs_bound` when the incumbent was last fed, +inf in a new epoch.
    double fed_bound_ = std::numeric_limits<double>::infinity();
    // The tag the incumbent was last fed under, its finder's while the bound
    // has not fallen since, whether or not a pool still holds it (#438).  The
    // generic tag from the constructor: after a restart HiGHS may hold an
    // incumbent without a bound, which is never fed.
    int incumbent_origin_ = 0;
    // At the last `carry_pool`: the incumbent's original objective.
    double carried_objective_ = 0.0;
    // Crowded points HiGHS may still refuse before its bound falls or an
    // epoch ends (#432).
    int tries_ = kMaxCrowdedTries;
    // Between `carry_pool` and `resume`: the old epoch's members, in the
    // original space.
    std::vector<CarriedMember> carried_;
    // `carry_pool`'s, `seed`'s and `log_pool`'s scratch.
    std::vector<SolutionPool::EntryRef> refs_;
    // `time_limit` on the solver's clock, `const`-readable from any thread.
    Deadline deadline_;
    unsigned hardware_threads_;
    std::atomic<bool> stop_{false};
    // The solver's clock at the first `stop` since the last `resume`.
    double stop_s_ = 0.0;
    // The slots' view and the transpose it reads, built by the first of
    // `start_gpu` and `start_slots` and valid until a restart overwrites
    // `model_`, which stops the slots first and drops both
    // (`charge_slots`).  The destructor joins every thread before a member
    // goes.
    CscMatrix csc_;
    std::optional<ProblemView> view_;
    std::vector<std::unique_ptr<Slot>> slots_;
    // What the pump slots step on, over `view_`; null while none runs.
    std::unique_ptr<scylla::Setup> pump_setup_;
    // The GPU race's slot, null while it does not run.
    std::unique_ptr<Slot> gpu_slot_;
    // Across restarts, for the solve's one warning: some phase's race had
    // every climber seeded; some phase's failed, so none starts again.
    bool gpu_raced_ = false;
    bool gpu_failed_ = false;
    std::vector<std::thread> threads_;
    std::mutex error_mtx_;
    std::exception_ptr error_;
    // `drain`'s scratch, kept for its capacity.
    std::vector<SolutionQueue::Entry> drained_;
    SolutionQueue::Entry crowded_;
    std::atomic<size_t> submitted_{0};
    std::atomic<size_t> dropped_{0};
};

// The `SolutionSink` a long-lived producer offers to: `on_accept` queues
// the solution for the solving thread instead of calling `trySolution`,
// and traces it as `IncumbentSink` does (`HighsSink::trace_offer`).
//
// It offers into the owner's shared pool under its own tag, so sinks of
// heuristics running at once keep their attributions apart (#333).
//
// Built on the solving thread, which is where it takes the pool and reads
// the objective and the epoch; after that it reads no `mipdata` and no
// `model_`.  It belongs to one epoch: a point it queues after a restart is
// in the old space and is dropped at the drain, so a producer that
// outlives a restart needs a new sink.
//
// Its `[HeurSol]` line goes out on the producer's thread while B&B logs on
// the solving thread; `HighsSink::trace_offer` says why the line still
// arrives whole, and a user log callback already sees concurrent calls
// from a dispatch's workers.
class LongLivedSink final : public HighsSink {
public:
    LongLivedSink(HighsMipSolver& mipsolver, LongLivedOwner& owner, int source);

private:
    void on_accept(double objective, const std::vector<double>& solution, int source,
                   const WorkerTrace& trace, size_t effort_at) override;
    // The width only: the queue asks the rest, under its lock.
    [[nodiscard]] bool beats_solver(const std::vector<double>& solution) const override {
        return solution.size() == cost_.size();
    }
    // Queues it and answers false: the solving thread decides, and admits it
    // to the pool itself (`LongLivedOwner::drain`).
    bool on_crowded(double objective, const std::vector<double>& solution, int source,
                    const WorkerTrace& trace, size_t effort_at) override;

    SolutionQueue& queue_;
    // `model_->col_cost_` at construction: the producer may not read
    // `model_`, which a restart overwrites.
    std::vector<double> cost_;
    // `numRestarts` at construction: the space the producer computes in.
    int epoch_;
};

}  // namespace heuristics
