#include "fj_race.h"

// Long-lived mode's GPU race (#340).  In a `MIP_HEURISTICS_CUDA` tree only,
// as fj_race.cpp; elsewhere long-lived mode starts no GPU thread
// (long_lived.cpp) and this is an empty translation unit.
#ifdef MIP_HEURISTICS_HAS_GPU_FJ

#include "contested_pdlp.h"
#include "fj_personas.h"
#include "fj_start_weights.h"
#include "gpu/grid_climber.h"
#include "gpu/grid_model.h"
#include "gpu/host_model.h"
#include "heuristic_common.h"
#include "rng.h"
#include "solution_sink.h"
#include "worker_base.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace fj {

namespace {

// Polls until the CUDA context exists.  False when it failed (`error` set)
// or the race ended first (`context_pending`), which no warning reports:
// the context's creation is not the race's to wait for (fj_race.cpp).
bool await_context(const ExecutionContext& exec, GpuRaceReport& report) {
    for (;;) {
        switch (gpu_context(report.error)) {
            case GpuContext::kReady:
                return true;
            case GpuContext::kFailed:
                return false;
            case GpuContext::kPending:
                break;
        }
        if (exec.past_deadline()) {
            report.context_pending = true;
            return false;
        }
        std::this_thread::sleep_for(kGridPollInterval);
    }
}

// The race over one climber object's climbers, on the thread that created
// it.  Each method returns false on a CUDA failure, with `report.error` set.
class GridRace {
public:
    GridRace(gpu_fj::GridClimber& climber, const gpu_fj::GridModelData& model,
             const ProblemView& problem, const ExecutionContext& exec, int worker,
             const RestartSource& source, SolutionSink& sink, GpuRaceReport& report,
             SharedFjWeights* weights)
        : climber_(climber),
          model_(model),
          problem_(problem),
          exec_(exec),
          source_(source),
          sink_(sink),
          report_(report),
          weights_(weights),
          lanes_(static_cast<size_t>(climber.count())) {
        // A CPU slot `w` seeds `random_seed + w` (`fj.cpp`'s `make_state`);
        // climber `c` is slot `worker + c`, past every CPU slot.
        const std::uint64_t random_seed = exec.base_seed - kBaseSeedOffset;
        for (size_t c = 0; c < lanes_.size(); ++c) {
            lanes_[c].trace.worker = worker + static_cast<int>(c);
            lanes_[c].seed = random_seed + static_cast<std::uint64_t>(worker) + c;
        }
        point_.reserve(static_cast<size_t>(model.ncol));
        start_.reserve(static_cast<size_t>(model.ncol));
        best_.reserve(static_cast<size_t>(model.ncol));
    }

    // Every climber's first seed; false, `error` empty, when the race ends
    // before they all have one.
    bool seed_all() {
        for (size_t c = 0; c < lanes_.size(); ++c) {
            if (exec_.past_deadline() || !seed(c, false)) {
                return false;
            }
        }
        return true;
    }

    // Launches until the race ends: each launch aimed below the pool's best,
    // then every climber's find offered and every finished one seeded again.
    bool run(std::uint64_t steps_per_launch) {
        while (!exec_.past_deadline()) {
            aim();
            if (!launch(steps_per_launch) || !finish_launch() || !harvest() || !publish_weights()) {
                return false;
            }
        }
        return true;
    }

private:
    // `launch`, the one that captures the graph under the device gate,
    // held exclusive: a PDLP solve's device syncs would fail it and the
    // solve (#458).  The race waits for the chain's PDLP to finish, polling
    // so that its end stops the wait; no launch is made then.
    bool launch(std::uint64_t steps) {
        std::unique_lock<std::shared_mutex> gate(ContestedPdlp::device_gate(), std::defer_lock);
        while (!climber_.captured() && !gate.try_lock()) {
            if (exec_.past_deadline()) {
                return true;
            }
            std::this_thread::sleep_for(kGridPollInterval);
        }
        return climber_.launch(steps, report_.error);
    }

    struct Lane {
        WorkerTrace trace;
        std::uint64_t seed = 0;
        // `Stats::steps` of the seeds before this one.
        size_t steps_base = 0;
        gpu_fj::GridClimber::Stats stats;
    };

    // The pool's best, in the model's space: `pool_objective` carries the
    // presolved offset, the climber's objective does not.  Sent when it has
    // moved, and to the first launch whatever it is (+inf means none).
    void aim() {
        const double best = sink_.best_objective();
        if (!sent_target_ || best != target_) {
            target_ = best;
            sent_target_ = true;
            climber_.set_target_objective(best - problem_.offset);
        }
    }

    // Polls the launch to its end, relaying the owner's stop and the
    // deadline to `request_stop` from this thread.
    bool finish_launch() {
        bool stopping = false;
        for (;;) {
            switch (climber_.poll(report_.error)) {
                case gpu_fj::GridClimber::Poll::kDone:
                    return true;
                case gpu_fj::GridClimber::Poll::kFailed:
                    return false;
                case gpu_fj::GridClimber::Poll::kRunning:
                    break;
            }
            if (!stopping && exec_.past_deadline()) {
                climber_.request_stop();
                stopping = true;
            }
            std::this_thread::sleep_for(kGridPollInterval);
        }
    }

    bool harvest() {
        for (size_t c = 0; c < lanes_.size(); ++c) {
            Lane& lane = lanes_[c];
            const std::uint64_t offered = lane.stats.improvements;
            if (!climber_.stats(static_cast<std::int32_t>(c), lane.stats, report_.error)) {
                return false;
            }
            // Every improvement beat the target, so the last one is worth
            // offering; the ones before it were replaced on the device.
            if (lane.stats.improvements > offered) {
                if (!climber_.read_best(static_cast<std::int32_t>(c), best_, report_.error)) {
                    return false;
                }
                if (!best_.empty()) {
                    static_cast<void>(sink_.offer(problem_.offset + lane.stats.best_objective,
                                                  best_, lane.trace,
                                                  lane.trace.at(lane.stats.effort)));
                }
            }
            tally();
            // A stopped climber takes no more steps (`request_stop`), so a
            // seed then would be charged for nothing.
            if (lane.stats.finished && !exec_.past_deadline()) {
                lane.trace.effort_base += lane.stats.effort;
                lane.steps_base += lane.stats.steps;
                lane.seed += lanes_.size();
                if (!seed(c, true)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Climber `c` from the source's point, else FJ's own start, clamped
    // into FJ's bounds, with its weights kept or reset (#320); then its
    // counters as the seed left them, so its charge is booked even if no
    // launch follows.
    bool seed(size_t c, bool keep_weights) {
        Lane& lane = lanes_[c];
        Rng rng(lane.seed);
        const bool from_source = take_restart(source_, rng, point_, problem_);
        const auto ncol = static_cast<size_t>(model_.ncol);
        start_.resize(ncol);
        for (size_t j = 0; j < ncol; ++j) {
            start_[j] = fj_clamped_start(model_.col_lower[j], model_.col_upper[j],
                                         from_source ? point_[j] : kHighsInf);
        }
        const auto climber = static_cast<std::int32_t>(c);
        if (!climber_.seed(climber, start_, lane.seed, keep_weights, report_.error) ||
            !climber_.stats(climber, lane.stats, report_.error)) {
            return false;
        }
        tally();
        return true;
    }

    // Climber 0's weights, for the CPU FJ lanes raced against it (#376):
    // between launches, the only time `export_weights` may read them.
    bool publish_weights() {
        if (weights_ == nullptr) {
            return true;
        }
        if (!climber_.export_weights(0, exported_, report_.error)) {
            return false;
        }
        weights_->publish(exported_.left, exported_.right, exported_.objective);
        return true;
    }

    // `report`'s effort and steps from every lane, after each change.
    void tally() {
        size_t effort = 0;
        size_t steps = 0;
        for (const Lane& lane : lanes_) {
            effort += lane.trace.at(lane.stats.effort);
            steps += lane.steps_base + lane.stats.steps;
        }
        report_.effort = effort;
        report_.steps = steps;
    }

    gpu_fj::GridClimber& climber_;
    const gpu_fj::GridModelData& model_;
    const ProblemView& problem_;
    const ExecutionContext& exec_;
    const RestartSource& source_;
    SolutionSink& sink_;
    GpuRaceReport& report_;
    SharedFjWeights* weights_;
    std::vector<Lane> lanes_;
    double target_ = std::numeric_limits<double>::infinity();
    bool sent_target_ = false;
    std::vector<double> point_;
    std::vector<double> start_;
    std::vector<double> best_;
    gpu_fj::GridClimber::Weights exported_;
};

void race_on_gpu(const ProblemView& problem, const ExecutionContext& exec, int worker,
                 const RestartSource& source, SolutionSink& sink, GpuRaceReport& report,
                 SharedFjWeights* weights) {
    // The host model first: FJ refuses these bounds on the CPU too, so the
    // option changes nothing and no warning is due, not even a failed
    // context's.
    const gpu_fj::GridHostModel host(problem);
    if (!host.legal_bounds() || !await_context(exec, report)) {
        return;
    }
    const gpu_fj::GridModelData data = host.data();
    gpu_fj::GridClimber::Options options;
    // Feasibility mode, until the objective's moves land (#404); one
    // climber, cuOpt's design.
    options.objective = false;
    options.climbers = 1;
    // `build` checks the model and the climbers (`device_bytes`) against
    // the free memory before it allocates anything, so a model that cannot
    // fit is never uploaded.  Declared before the climber, which reads it:
    // the climber goes first, on this thread.
    const std::unique_ptr<gpu_fj::GridModel> model = gpu_fj::GridModel::build(
        data, options, report.error, std::numeric_limits<std::uint64_t>::max(),
        gpu_fj::kGridRelatedSliceCells, [&exec] { return exec.past_deadline(); });
    std::unique_ptr<gpu_fj::GridClimber> climber;
    if (model) {
        climber = gpu_fj::GridClimber::create(*model, options, report.error);
    }
    if (!climber) {
        // A setup cut short by the race's end is no failure to warn about:
        // a cancelled build leaves `error` empty.  One that failed is,
        // whenever the stop came, or every later epoch fails again unwarned.
        if (report.error.empty() && !exec.past_deadline()) {
            report.error = "device setup failed";
        }
        return;
    }
    GridRace race(*climber, data, problem, exec, worker, source, sink, report, weights);
    if (!race.seed_all()) {
        return;
    }
    report.raced = true;
    static_cast<void>(
        race.run(kGridLaunchReplays * static_cast<std::uint64_t>(options.steps_per_replay)));
}

}  // namespace

void race_long_lived(const ProblemView& problem, const ExecutionContext& exec, int worker,
                     const RestartSource& source, SolutionSink& sink, GpuRaceReport& report,
                     SharedFjWeights* weights) {
    // A no-op when `EarlyFj` started it, which it does under this race's
    // gate (`long_lived_gpu_requested`); its destructor waits for it.
    warm_gpu();
    try {
        race_on_gpu(problem, exec, worker, source, sink, report, weights);
    } catch (const std::exception& e) {
        report.error = e.what();
    } catch (...) {
        report.error = "an unknown exception";
    }
}

}  // namespace fj

#endif  // MIP_HEURISTICS_HAS_GPU_FJ
