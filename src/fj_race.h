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

// Starts creating the CUDA context (`gpu_fj::create_context`, blocking
// sync) on a thread of its own, once per process; later calls do nothing.
// `EarlyFj`'s constructor calls it before presolve when the race is
// requested (`long_lived_gpu_requested`), so the context is usually ready
// when the race starts; `race_long_lived` calls it too.  Any thread may call
// it: it reads nothing of the solve.
void warm_gpu();

// Waits for a creation `warm_gpu` started and joins its thread; returns at
// once when none is running, or when another caller is already joining it
// (two concurrent solves: the first one's wait holds that solve until the
// creation ends, so the process still cannot exit during it).  The solve
// that started it calls this at its end (`EarlyFj`'s destructor), so the
// creation never runs into the CUDA runtime's exit-time teardown.  No
// dispatch waits: the wait costs a solve shorter than the creation the rest
// of it.  A caller of `warm_gpu` outside a solve (directly, or through
// `race_long_lived`) must call this itself before exit, as the test
// binary's listener does after every case (#424).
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
// again with its weights kept.  After every launch it publishes climber
// 0's weights into `weights` unless that is null (#376), for the CPU FJ
// lanes raced against it; before the first launch ends it publishes none.
// Everything it has to say goes in `report`.  Nothing it throws leaves it:
// a throw is a failure, in `report.error`.
void race_long_lived(const ProblemView& problem, const ExecutionContext& exec, int worker,
                     const RestartSource& source, SolutionSink& sink, GpuRaceReport& report,
                     SharedFjWeights* weights);

// How long `race_long_lived` sleeps between two `poll`s of a launch, and
// between two looks at a CUDA context still being created.  With the
// halted rest of the replay a stop lands in (`GridClimber::request_stop`), it is
// what a join waits on once the owner stops the race.  Here so the GPU
// bench (#325) drives the climber at the race's pace.
inline constexpr std::chrono::milliseconds kGridPollInterval{1};

// The replays one launch of `race_long_lived` asks for.  A few, as
// `grid_climber.h` asks: the host looks at its stop, the pool's best and
// each climber's finds once a launch, and `launch` keeps the next replay
// queued meanwhile.
inline constexpr std::uint64_t kGridLaunchReplays = 4;

}  // namespace fj
