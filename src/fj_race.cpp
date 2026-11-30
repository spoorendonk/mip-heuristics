#include "fj_race.h"

// The adapter carries `MIP_HEURISTICS_HAS_GPU_FJ` in a `MIP_HEURISTICS_CUDA`
// tree only; elsewhere this is an empty translation unit and `kChain` runs
// `fj::run` (mode_dispatch.cpp).
#ifdef MIP_HEURISTICS_HAS_GPU_FJ

#include "fj.h"
#include "fj_personas.h"
#include "gpu/climber.h"
#include "gpu/device_model.h"
#include "gpu/host_model.h"
#include "heuristic_common.h"
#include "io/HighsIO.h"
#include "solution_sink.h"
#include "worker_base.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fj {

namespace {

// How often the GPU thread looks again at a CUDA context still being
// created: the most a race's end waits on that look.
constexpr std::chrono::milliseconds kContextPoll{1};

// The process's CUDA context, created once on a thread of its own (#289).
// Creation is slow on a process's first call and nothing interrupts it, so
// no dispatch waits for it: a race whose context is not ready by the time
// the CPU workers stop ends without the GPU.
//
// The creation must not outlive `main`: the CUDA runtime registers its
// exit-time teardown on its first call, which this thread makes after the
// holder (a function-local static) exists, so the runtime is torn down
// before the holder's destructor runs.  A creation still in flight at exit
// then runs on a dead runtime, which hung or crashed in glibc under
// compute-sanitizer (#289's review).  So the solve that starts it waits for
// it at its end (`wait_gpu_warmup`), before any exit.  The destructor's join
// is a last resort for a creation no solve waited for (`race` called
// directly): it runs after the teardown, so it is unsafe while one is still
// in flight.  A caller of `warm_gpu` outside a solve (through `race` or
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

// The device side of one race, built on the GPU thread, so its setup
// reads nothing the dispatching thread alone may (`mipdata`,
// `terminated()`).  Members
// go in the order they must outlive each other: the batch reads the
// device model, which was copied from the host model.
struct GpuSide {
    std::unique_ptr<gpu_fj::HostModel> host;
    std::unique_ptr<gpu_fj::DeviceModel> device;
    std::unique_ptr<gpu_fj::Climber> batch;
};

// Whether the GPU thread is to stop: the race is over or the deadline past.
bool halted(const ExecutionContext& exec, const std::atomic<bool>& stop) {
    return stop.load(std::memory_order_relaxed) || exec.past_deadline();
}

// The device side after `gpu.host` is built: upload, then the batch.  It
// checks `halted` between steps and while the upload builds its
// related-variable table, the one long step (#304), so once `fj::run` has
// returned the join waits on at most a short step in flight (#283's review);
// false with `error` empty when it stopped so.
bool start_gpu(GpuSide& gpu, const ExecutionContext& exec, const std::atomic<bool>& stop,
               std::string& error) {
    const std::int32_t climbers = gpu_fj::default_climbers(error);
    if (climbers <= 0 || halted(exec, stop)) {
        return false;
    }
    gpu.device = gpu_fj::DeviceModel::upload(gpu.host->pod(), error, gpu_fj::kRelatedMaxCells,
                                             [&exec, &stop] { return halted(exec, stop); });
    if (!gpu.device || halted(exec, stop)) {
        return false;
    }
    gpu.batch = gpu_fj::Climber::create(*gpu.device, climbers, error);
    if (!gpu.batch && gpu.device->has_related_table() && !halted(exec, stop)) {
        // `upload` keeps the related-variable table whenever the model and
        // the table fit, but the batch is sized beside both, so a batch
        // that would fit beside the bare model can fail here (#277's
        // review).  Free the table's copy first, then try without it.
        gpu.device.reset();
        error.clear();
        gpu.device = gpu_fj::DeviceModel::upload(gpu.host->pod(), error, 0);
        if (!gpu.device || halted(exec, stop)) {
            return false;
        }
        gpu.batch = gpu_fj::Climber::create(*gpu.device, climbers, error);
    }
    return gpu.batch != nullptr;
}

// A climber's start, as `FjWorker` takes one: the pool's best, else the
// dispatch's incumbent, clamped into FJ's bounds; a column with neither
// starts where FJ's own start puts it.
void start_point(const ProblemView& problem, const gpu_fj::GpuFjModel& model, SolutionSink& sink,
                 std::vector<double>& seed_point, std::vector<double>& x) {
    if (!sink.copy_best(seed_point)) {
        seed_point = problem.incumbent;
    }
    const auto ncol = static_cast<size_t>(model.ncol);
    const bool use_seed = seed_point.size() == ncol;
    x.resize(ncol);
    for (size_t j = 0; j < ncol; ++j) {
        x[j] = fj_clamped_start(model.col_lower[j], model.col_upper[j],
                                use_seed ? seed_point[j] : kHighsInf);
    }
}

// The climbers' finds the pool took, held until a thread with a HiGHS
// executor hands them to the sink's `on_accept` (#409).  The chain's
// `IncumbentSink` calls `trySolution` there, whose `addIncumbent` may run a
// repair LP (`transformNewIntegerFeasibleSolution`, `Highs::run`); that
// calls `initialize_scheduler`, and the executor handle is `thread_local`,
// so on the GPU's plain thread it would build a new executor.  A CPU worker
// releases them after an attempt that charged effort, unless another worker
// is releasing, so a GPU find usually reaches HiGHS within a CPU attempt or
// two; the dispatching thread releases the rest after the join.  Its
// `[HeurSol]` line is stamped at the release.
class HeldFinds {
public:
    explicit HeldFinds(SolutionSink& sink) : sink_(sink) {}

    // On the GPU thread, the only one that offers: `sink.offer`, with the
    // accepted offer held.  The pool decides outside `held_mutex_`, so a
    // release never waits on it.
    SolutionSink::OfferResult offer(double objective, const std::vector<double>& solution,
                                    const WorkerTrace& trace, size_t effort_at) {
        const SolutionSink::OfferResult result =
            sink_.offer_held(objective, solution, trace, effort_at, fresh_);
        if (!fresh_.empty()) {
            const std::scoped_lock lock(held_mutex_);
            for (SolutionSink::Held& find : fresh_) {
                if (!find.crowded) {
                    held_.push_back(std::move(find));
                } else if (!crowded_ || find.objective < crowded_->objective) {
                    crowded_ = std::move(find);
                }
            }
        }
        fresh_.clear();
        return result;
    }

    // Hands every held find to `on_accept`, in the order the pool took
    // them, then the crowded one to its retry; returns at once while another call releases.  On a
    // thread with a HiGHS executor.  A flag, not a mutex: a worker that picked up another slot's
    // attempt inside `trySolution` would otherwise try to lock a mutex it holds.  A throw drops the
    // rest of its batch, its accepted offers already counted in `accepted()`; it ends the dispatch.
    void release() {
        if (releasing_flag_.exchange(true, std::memory_order_acquire)) {
            return;
        }
        try {
            // Cleared first, so a batch a throw cut short is not swapped back.
            releasing_.clear();
            std::optional<SolutionSink::Held> crowded;
            {
                const std::scoped_lock lock(held_mutex_);
                releasing_.swap(held_);
                crowded.swap(crowded_);
            }
            for (const SolutionSink::Held& find : releasing_) {
                sink_.release(find);
            }
            if (crowded) {
                sink_.release(*crowded);
            }
        } catch (...) {
            releasing_flag_.store(false, std::memory_order_release);
            throw;
        }
        releasing_flag_.store(false, std::memory_order_release);
    }

private:
    SolutionSink& sink_;
    // Set while a call releases, so finds go out in order.
    std::atomic<bool> releasing_flag_{false};
    std::mutex held_mutex_;
    std::vector<SolutionSink::Held> fresh_;  // the GPU thread's own
    std::vector<SolutionSink::Held> held_;   // guarded by `held_mutex_`
    // The best crowded find pending (#432), after the batch: whatever crowded
    // it out goes to the solver first.  Guarded by `held_mutex_`.
    std::optional<SolutionSink::Held> crowded_;
    std::vector<SolutionSink::Held> releasing_;  // guarded by `releasing_flag_`
};

struct Climb {
    size_t effort = 0;
    std::string error;  // empty unless the GPU side failed
    // Every climber got its start: the GPU raced, whatever stopped it.
    bool raced = false;
};

// The GPU thread's whole run.  It polls only `stop` and the deadline
// (`past_deadline()`, safe on any thread), offers through `finds`, starts
// from `sink`'s pool, and returns its effort and any CUDA failure rather
// than throwing.
class Climbing {
public:
    Climbing(gpu_fj::Climber& batch, const gpu_fj::GpuFjModel& model, const ProblemView& problem,
             const HeuristicBudget& budget, const ExecutionContext& exec, SolutionSink& sink,
             HeldFinds& finds, size_t& steps, std::atomic<bool>& found)
        : batch_(batch),
          model_(model),
          problem_(problem),
          budget_(budget),
          exec_(exec),
          sink_(sink),
          finds_(finds),
          steps_(steps),
          found_(found),
          count_(static_cast<size_t>(batch.count())),
          traces_(count_),
          seeds_(count_),
          chunks_(count_) {}

    Climb run(const std::atomic<bool>& stop) {
        Climb out;
        if (start_all(stop, out.error)) {
            out.raced = true;
            while (!halted(exec_, stop) && step(out.error)) {
            }
        }
        for (size_t c = 0; c < count_; ++c) {
            out.effort += traces_[c].at(chunks_[c].total_effort);
        }
        return out;
    }

private:
    // False, `error` empty, when halted before every climber has its start:
    // `run` then takes no step.
    bool start_all(const std::atomic<bool>& stop, std::string& error) {
        // CPU worker `w` takes `random_seed + w` (`fj.cpp`'s `make_state`,
        // `random_seed = base_seed - kBaseSeedOffset`); the climbers take
        // the next `count_`, so no climber shares a seeded worker's stream.
        const size_t first_slot = exec_.num_workers;
        const std::uint64_t random_seed = exec_.base_seed - kBaseSeedOffset;
        for (size_t c = 0; c < count_; ++c) {
            traces_[c].worker = static_cast<int>(first_slot + c);
            seeds_[c] = random_seed + first_slot + c;
            if (halted(exec_, stop) || !restart(c, error)) {
                return false;
            }
        }
        return true;
    }

    bool restart(size_t c, std::string& error) {
        start_point(problem_, model_, sink_, seed_point_, start_);
        chunks_[c] = {};
        return batch_.init(static_cast<std::int32_t>(c), start_, seeds_[c], error);
    }

    // One launch: every climber up to its next callback point, then each
    // one's improvement offered and each stalled one restarted.
    bool step(std::string& error) {
        if (!batch_.run(~std::uint64_t{0}, chunks_, error)) {
            return false;
        }
        ++steps_;
        for (size_t c = 0; c < count_; ++c) {
            const gpu_fj::Climber::Chunk& chunk = chunks_[c];
            if (chunk.improved) {
                if (!batch_.read_best(static_cast<std::int32_t>(c), best_, error)) {
                    return false;
                }
                // Like `FjWorker` (#191), a climber's own patience reads
                // FJ's `effortSinceLastImprovement`, not the pool's
                // verdict.  The verdict goes to the CPU side's runner-level
                // gate instead (#309): a find here raises the pool's best,
                // so no CPU offer moves it until one beats this.
                if (finds_
                        .offer(problem_.offset + chunk.objective, best_, traces_[c],
                               traces_[c].at(chunk.total_effort))
                        .improved_incumbent) {
                    found_.store(true, std::memory_order_relaxed);
                }
            }
            // `FjWorker`'s stale test: strictly past the budget.
            if (chunk.finished || chunk.effort_since_improvement > budget_.worker_stale) {
                traces_[c].effort_base += chunk.total_effort;
                seeds_[c] += count_;
                if (!restart(c, error)) {
                    return false;
                }
            }
        }
        return true;
    }

    gpu_fj::Climber& batch_;
    const gpu_fj::GpuFjModel& model_;
    const ProblemView& problem_;
    const HeuristicBudget& budget_;
    const ExecutionContext& exec_;
    SolutionSink& sink_;
    HeldFinds& finds_;
    size_t& steps_;
    std::atomic<bool>& found_;
    size_t count_;
    std::vector<WorkerTrace> traces_;
    std::vector<std::uint64_t> seeds_;
    std::vector<gpu_fj::Climber::Chunk> chunks_;
    std::vector<double> seed_point_;
    std::vector<double> start_;
    std::vector<double> best_;
};

// The GPU thread's body: the device setup too runs here, so it never
// delays the CPU workers.  A model whose bounds FJ refuses gets no climber
// and no warning: `FjWorker` refuses the same bounds, so FJ runs nowhere
// and the option changes nothing.  `steps` counts the batch's launches; it
// is the caller's, so the count outlives a throw.  `found` is set whenever
// a climber's offer moves the incumbent.
Climb climb_on_gpu(const ProblemView& problem, const HeuristicBudget& budget,
                   const ExecutionContext& exec, SolutionSink& sink, HeldFinds& finds,
                   const std::atomic<bool>& stop, size_t& steps, std::atomic<bool>& found) {
    Climb out;
    if (halted(exec, stop)) {
        return out;
    }
    GpuSide gpu;
    gpu.host = std::make_unique<gpu_fj::HostModel>(problem);
    if (!gpu.host->legal_bounds()) {
        return out;
    }
    // The context's creation, not this race's to wait for: a race that ends
    // first ends without the GPU, and without a warning.
    const ContextWarmup& context = ContextWarmup::instance();
    while (context.state() == ContextWarmup::State::kPending) {
        if (halted(exec, stop)) {
            return out;
        }
        std::this_thread::sleep_for(kContextPoll);
    }
    if (context.state() == ContextWarmup::State::kFailed) {
        out.error = context.error();
        return out;
    }
    if (halted(exec, stop)) {
        return out;
    }
    if (!start_gpu(gpu, exec, stop, out.error)) {
        // A setup cut short by the race's end is no failure to warn about.
        if (halted(exec, stop)) {
            out.error.clear();
        } else if (out.error.empty()) {
            out.error = "device setup failed";
        }
        return out;
    }
    const gpu_fj::GpuFjModel model = gpu.host->pod();
    Climbing climbing(*gpu.batch, model, problem, budget, exec, sink, finds, steps, found);
    return climbing.run(stop);
}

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
    highsLogUser(log_options, HighsLogType::kWarning,
                 "mip_heuristic_fj_gpu=true but the GPU FJ stopped (%s); "
                 "FeasibilityJump runs on the CPU only.\n",
                 error.c_str());
}

DispatchOutcome race(const ProblemView& problem, const HeuristicBudget& budget,
                     ExecutionContext& exec, SolutionSink& sink) {
    if (!budget.fj_gpu || problem.degenerate() || budget.disabled()) {
        return run(problem, budget, exec, sink);
    }
    // A no-op when `EarlyFj` started it before presolve, as a solve does.
    warm_gpu();
    std::atomic<bool> stop{false};
    Climb climb;
    size_t gpu_steps = 0;
    // A GPU find, not yet counted by a CPU attempt as progress for the
    // runner-level patience gate (`fj::run`'s `found_elsewhere`).
    std::atomic<bool> gpu_found{false};
    HeldFinds finds(sink);
    // Asked on a CPU worker after its attempt, which has an executor: the
    // GPU's finds go to HiGHS from there.
    const std::function<bool()> found_elsewhere = [&gpu_found, &finds] {
        finds.release();
        return gpu_found.exchange(false, std::memory_order_relaxed);
    };
    // Nothing the GPU thread throws ends the solve: like a CUDA error, it
    // becomes the warning, and FJ's CPU outcome stands.  A GPU find's
    // hand-off to HiGHS is not on that thread: what its `on_accept` throws
    // leaves `run` as a CPU find's would.
    std::thread thread([&] {
        try {
            climb = climb_on_gpu(problem, budget, exec, sink, finds, stop, gpu_steps, gpu_found);
        } catch (const std::exception& e) {
            climb.error = e.what();
        } catch (...) {
            climb.error = "an unknown exception";
        }
    });
    DispatchOutcome outcome;
    try {
        outcome = run(problem, budget, exec, sink, found_elsewhere);
    } catch (...) {
        // The finds still held go nowhere: no dispatch catches the throw, so
        // HiGHS gets it, and a release could be what threw.
        stop.store(true, std::memory_order_relaxed);
        thread.join();
        throw;
    }
    stop.store(true, std::memory_order_relaxed);
    thread.join();
    // Warned first, so a release that throws cannot swallow the warning.
    if (!climb.error.empty()) {
        warn_gpu_failure(exec.log_options, climb.raced, climb.error);
    }
    // Every CPU worker has returned, so no other release is running.
    finds.release();
    // Charged by the dispatcher, on this thread, with the CPU workers'.
    outcome.effort += climb.effort;
    outcome.gpu_steps = gpu_steps;
    return outcome;
}

}  // namespace fj

#endif  // MIP_HEURISTICS_HAS_GPU_FJ
