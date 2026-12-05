#include "fj_race.h"

// The adapter carries `MIP_HEURISTICS_HAS_GPU_FJ` in a `MIP_HEURISTICS_CUDA`
// tree only; elsewhere this is an empty translation unit.
#ifdef MIP_HEURISTICS_HAS_GPU_FJ

#include "gpu/grid_model.h"
#include "io/HighsIO.h"
#include "lp_data/HighsOptions.h"

#include <atomic>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace fj {

namespace {

// The process's CUDA context, created once on a thread of its own (#289).
// Creation is slow on a process's first call and nothing interrupts it, so
// no race waits for it past its own stop: one whose context is not ready by
// then ends without the GPU.
//
// The creation must not outlive `main`: the CUDA runtime registers its
// exit-time teardown on its first call, which this thread can make after the
// holder (a function-local static) exists, so the runtime may be torn down
// before the holder's destructor runs.  (Usually the default options' device
// probe, `heuristics::long_lived_gpu_default`, has made the first call
// already, but a caller cannot count on it.)  A creation still in flight at exit
// then runs on a dead runtime, which hung or crashed in glibc under
// compute-sanitizer (#289's review).  So the solve that starts it waits for
// it at its end (`wait_gpu_warmup`), before any exit.  The destructor's join
// is a last resort for a creation no solve waited for (`race_long_lived`
// called directly): it runs after the teardown, so it is unsafe while one is
// still in flight.  A caller of `warm_gpu` outside a solve (through
// `race_long_lived`) waits itself, as the test binary does after every case
// (#424).
class ContextWarmup {
public:
    using State = GpuContext;

    static ContextWarmup& instance() {
        static ContextWarmup warmup;
        return warmup;
    }

    void start() {
        const std::scoped_lock lock(mutex_);
        if (!started_) {
            // Marked only once the thread exists: a constructor that throws
            // leaves the creation unstarted, so a later `start` retries.
            thread_ = std::thread([this] { create(); });
            started_ = true;
        }
    }

    // Joins the creation thread if nobody has yet; the join itself runs
    // outside the lock, so a `start` elsewhere never waits on it.
    void wait() {
        std::thread thread;
        {
            const std::scoped_lock lock(mutex_);
            thread = std::move(thread_);
        }
        if (thread.joinable()) {
            thread.join();
        }
    }

    [[nodiscard]] State state() const { return state_.load(std::memory_order_acquire); }

    // Set before `state()` reads `kFailed`, and never written after.
    [[nodiscard]] const std::string& error() const { return error_; }

    ~ContextWarmup() { wait(); }
    ContextWarmup(const ContextWarmup&) = delete;
    ContextWarmup& operator=(const ContextWarmup&) = delete;

private:
    ContextWarmup() = default;

    void create() {
        std::string error;
        bool created = false;
        try {
            created = gpu_fj::create_context(error);
        } catch (const std::exception& e) {
            error = e.what();
        } catch (...) {
            error = "an unknown exception";
        }
        error_ = std::move(error);
        state_.store(created ? State::kReady : State::kFailed, std::memory_order_release);
    }

    std::mutex mutex_;
    bool started_ = false;  // guarded by `mutex_`, as is `thread_`
    std::thread thread_;
    std::atomic<State> state_{State::kPending};
    std::string error_;
};

}  // namespace

void warm_gpu() {
    ContextWarmup::instance().start();
}

void wait_gpu_warmup() {
    ContextWarmup::instance().wait();
}

GpuContext gpu_context(std::string& error) {
    const ContextWarmup& context = ContextWarmup::instance();
    const GpuContext state = context.state();
    if (state == GpuContext::kFailed) {
        error = context.error();
    }
    return state;
}

void warn_gpu_failure(const HighsLogOptions& log_options, bool raced, const std::string& error) {
    if (raced) {
        highsLogUser(log_options, HighsLogType::kWarning,
                     "mip_heuristic_fj_gpu=true but the GPU FJ climbers stopped mid-race (%s).\n",
                     error.c_str());
        return;
    }
    // Where `true` is the default, a run never named the option, so the
    // failure is not the bench contract's ignored configuration: its
    // phrase would discard a default-config row (`CONFIG_IGNORED_WARNINGS`
    // in bench/run_benchmark.py) wherever the context cannot be made.
    if (heuristics::long_lived_gpu_default()) {
        highsLogUser(log_options, HighsLogType::kWarning,
                     "The default GPU FJ race did not start (%s); "
                     "FeasibilityJump continues without it.\n",
                     error.c_str());
        return;
    }
    highsLogUser(log_options, HighsLogType::kWarning,
                 "mip_heuristic_fj_gpu=true but the GPU FJ stopped (%s); "
                 "FeasibilityJump runs on the CPU only.\n",
                 error.c_str());
}

}  // namespace fj

#endif  // MIP_HEURISTICS_HAS_GPU_FJ
