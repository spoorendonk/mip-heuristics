#pragma once
#include "heuristic_context.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

class SolutionSink;

namespace fj {

// What the long-lived GPU race (`race_long_lived`) reports once its thread
// is joined, for its `[Heur]` line (`name=fj`, with `gpu_steps`) and its warning, which both
// go out on the solving thread (#340).
struct GpuRaceReport {
    // Upstream FJ's effort (`GridClimber::Stats::effort`) and steps, each
    // summed over every seed of every climber.  Kept up to date as the race
    // goes, so a throw loses neither.
    size_t effort = 0;
    size_t steps = 0;
    // Empty unless the GPU side failed.
    std::string error;
    // Every climber got its seed: the GPU raced, whatever stopped it.
    bool raced = false;
    // The race ended while the CUDA context was still being created.
    bool context_pending = false;
};

// FJ's chain entry in a `MIP_HEURISTICS_CUDA` build (#283, design on #210):
// with `budget.fj_gpu` set, a batch of GPU climbers (`gpu/climber.h`) runs
// on its own thread while `fj::run` runs unchanged on the dispatching
// thread, both offering into `sink`.  The GPU thread polls only its own
// stop flag and the deadline, offers as slots `num_workers + c`, and never
// reads `mipdata`.  Nor does it run `sink`'s `on_accept`, which may call
// `trySolution` (#409): its accepted finds are held, and a CPU worker
// usually hands them on after its next attempt, the dispatching thread the
// rest after the join.  When `fj::run` returns the GPU thread is stopped and joined, and its
// effort is added to the outcome, which the dispatcher charges once.  With
// the option off, or when the GPU side cannot start (it warns, the
// bench-contract `FeasibilityJump runs on the CPU only`), this is `fj::run`.
//
// Same runner contract as `fj::run`; see heuristic_context.h.
//
// The climbers need the process's CUDA context, which `warm_gpu` creates on
// a thread of its own; the race never waits for it (#289).  Until it exists
// the GPU thread only builds its host model and polls, so a race whose CPU
// workers stop first ends without the GPU, unwarned.
DispatchOutcome race(const ProblemView& problem, const HeuristicBudget& budget,
                     ExecutionContext& exec, SolutionSink& sink);

// Starts creating the CUDA context (`gpu_fj::create_context`, blocking
// sync) on a thread of its own, once per process; later calls do nothing.
// `EarlyFj`'s constructor calls it before presolve when the option is on,
// so the context is usually ready by FJ's dispatch; `race` calls it too.
// Any thread may call it: it reads nothing of the solve.
void warm_gpu();

// Waits for a creation `warm_gpu` started and joins its thread; returns at
// once when none is running, or when another caller is already joining it
// (two concurrent solves: the first one's wait holds that solve until the
// creation ends, so the process still cannot exit during it).  The solve
// that started it calls this at its end (`EarlyFj`'s destructor), so the
// creation never runs into the CUDA runtime's exit-time teardown.  No
// dispatch waits: the wait costs a solve shorter than the creation the rest
// of it.  A caller of `warm_gpu` outside a solve (directly, or through
// `race` or `race_long_lived`) must call this itself before exit, as the
// test binary's listener does after every case (#424).
void wait_gpu_warmup();

// Where the creation `warm_gpu` started stands; `error` is set to why it
// failed on `kFailed` and left alone otherwise.  Any thread.
enum class GpuContext : unsigned char { kPending, kReady, kFailed };
GpuContext gpu_context(std::string& error);

// The GPU side's failure, `error` non-empty.  Before every climber started
// (`raced` false), FJ ran on the CPU alone, so the warning is the
// bench-contract string a CPU build emits (`CONFIG_IGNORED_WARNINGS`), which
// drops the run's row; after, the GPU raced and may have offered finds, so
// the row stands and the warning says only that the climbers stopped early.
// On the solving thread.
void warn_gpu_failure(const HighsLogOptions& log_options, bool raced, const std::string& error);

// Long-lived mode's GPU race (#340, fj_long_lived_gpu.cpp): one
// `gpu_fj::GridClimber`, in feasibility mode, over `problem` until
// `exec.past_deadline()`, on the calling thread, which owns every device
// object it builds and destroys them before it returns.  It waits for the
// CUDA context (`warm_gpu`), seeds each climber from `source` (FJ's own
// start where that has no point), aims it below `sink`'s best, offers what
// it finds through `sink` as slot `worker + c`, and seeds a finished climber
// again with its weights kept.  Everything it has to say goes in `report`.
// Nothing it throws leaves it: a throw is a failure, in `report.error`.
void race_long_lived(const ProblemView& problem, const ExecutionContext& exec, int worker,
                     const RestartSource& source, SolutionSink& sink, GpuRaceReport& report);

// How long `race_long_lived` sleeps between two `poll`s of a launch, and
// between two looks at a CUDA context still being created.  With the two
// replays a stop's halted steps take (`GridClimber::request_stop`), it is
// what a join waits on once the owner stops the race.  Here so the GPU
// bench (#325) drives the climber at the race's pace.
inline constexpr std::chrono::milliseconds kGridPollInterval{1};

// The replays one launch of `race_long_lived` asks for.  A few, as
// `grid_climber.h` asks: the host looks at its stop, the pool's best and
// each climber's finds once a launch, and `launch` keeps the next replay
// queued meanwhile.
inline constexpr std::uint64_t kGridLaunchReplays = 4;

}  // namespace fj
