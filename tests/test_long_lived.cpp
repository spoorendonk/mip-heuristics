#include "contested_pdlp.h"
#include "fj_race.h"
#include "Highs.h"
#include "highs_context.h"
#include "long_lived.h"
#include "long_lived_owner.h"
#include "lp_data/HighsCallback.h"
#include "lp_data/HighsOptions.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "parallel/HighsParallel.h"
#include "pump_common.h"
#include "scylla.h"
#include "test_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <latch>
#include <limits>
#include <memory>
#include <mutex>
#include <ranges>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
#include "gpu/grid_climber.h"
#endif

using heuristics::LongLivedOwner;
using heuristics::LongLivedSink;

namespace {

// Sets the owner's test-only start hook for one scope.
struct HookGuard {
    explicit HookGuard(std::function<void(HighsMipSolver&, LongLivedOwner&)> hook) {
        LongLivedOwner::set_start_hook(std::move(hook));
    }
    ~HookGuard() { LongLivedOwner::set_start_hook({}); }
    HookGuard(const HookGuard&) = delete;
    HookGuard& operator=(const HookGuard&) = delete;
};

// Options under which nothing but B&B finds a solution: presolve off, so the
// presolved space is the original one and a prior solve's `col_value` is a
// point in it; no restart, so it stays that space; no heuristic of this
// project or of HiGHS's.
void quiet_search(Highs& h) {
    require_option(h, "threads", 1);
    require_option(h, "random_seed", 0);
    require_option(h, "presolve", std::string("off"));
    require_option(h, "mip_allow_restart", false);
    require_option(h, "mip_heuristic_effort", 0.0);
    require_option(h, "mip_heuristic_run_feasibility_jump", false);
    require_option(h, "mip_heuristic_fj_effort", 0.0);
    require_option(h, "mip_heuristic_fpr_effort", 0.0);
    require_option(h, "mip_heuristic_local_mip_effort", 0.0);
}

struct Optimum {
    double objective = 0.0;
    std::vector<double> x;
};

Optimum solve_for_optimum(const char* inst) {
    Highs h;
    h.setOptionValue("output_flag", false);
    quiet_search(h);
    REQUIRE(h.readModel(instances_dir() + "/" + inst) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    return {.objective = h.getInfo().objective_function_value, .x = h.getSolution().col_value};
}

// The first improving solution a solve of `inst` reports, which must be
// clearly worse than its optimum.  Presolve off, so it is a point in the
// space a bare solver on `inst` works in; heuristics on, so the solve
// passes through more than one incumbent.
Optimum first_incumbent(const char* inst, double optimum) {
    std::vector<Optimum> found;
    auto cb = [](int callback_type, const std::string& /*message*/, const HighsCallbackOutput* out,
                 HighsCallbackInput* /*in*/, void* data) {
        if (callback_type == kCallbackMipSolution) {
            static_cast<std::vector<Optimum>*>(data)->push_back(
                {.objective = out->objective_function_value, .x = out->mip_solution});
        }
    };
    Highs h;
    h.setOptionValue("output_flag", false);
    require_option(h, "threads", 1);
    require_option(h, "random_seed", 0);
    require_option(h, "presolve", std::string("off"));
    cpu_long_lived_defaults(h);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(cb), &found) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipSolution) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/" + inst) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE_FALSE(found.empty());
    REQUIRE(found.front().objective > optimum + (1e-6 * std::abs(optimum)));
    return found.front();
}

// A producer's handshake with the test: `go` from the solving thread, `pushed`
// back from the producer.
struct Handshake {
    std::mutex mtx;
    std::condition_variable cv;
    bool go = false;
    bool pushed = false;
};

// Start a producer that, once released, offers `point` through a
// `LongLivedSink` as a long-lived heuristic will, then returns.  From the
// start hook, on the solving thread.
void start_producer(HighsMipSolver& mipsolver, LongLivedOwner& owner, Handshake& hs,
                    const Optimum& point) {
    auto sink = std::make_shared<LongLivedSink>(mipsolver, owner, kSolutionSourceFJ);
    owner.start([&hs, &point, sink](LongLivedOwner& self) {
        {
            std::unique_lock lock(hs.mtx);
            while (!hs.go && !self.stop_requested()) {
                hs.cv.wait_for(lock, std::chrono::milliseconds(1));
            }
            if (!hs.go) {
                return;
            }
        }
        static_cast<void>(sink->offer(point.objective, point.x, WorkerTrace{.worker = 0}, 0));
        {
            std::scoped_lock lock(hs.mtx);
            hs.pushed = true;
        }
        hs.cv.notify_all();
    });
}

// Release the producer and wait until it has pushed.  Solving thread.
void release_producer(Handshake& hs) {
    std::unique_lock lock(hs.mtx);
    hs.go = true;
    hs.cv.notify_all();
    hs.cv.wait(lock, [&] { return hs.pushed; });
}

// The three options the long-lived GPU defaults set (#457), as `h` holds them.
struct LongLivedOptions {
    bool on = false;
    HighsInt threads = 0;
    bool fj_gpu = false;

    bool operator==(const LongLivedOptions&) const = default;
};

LongLivedOptions long_lived_options(Highs& h) {
    LongLivedOptions o;
    REQUIRE(h.getOptionValue("mip_heuristic_long_lived", o.on) == HighsStatus::kOk);
    REQUIRE(h.getOptionValue("mip_heuristic_long_lived_threads", o.threads) == HighsStatus::kOk);
    REQUIRE(h.getOptionValue("mip_heuristic_fj_gpu", o.fj_gpu) == HighsStatus::kOk);
    return o;
}

// `bench/cuopt_smoke.py`'s `long_lived_gpu` arm, and the CPU defaults.
constexpr LongLivedOptions kGpuArm{.on = true, .threads = 2, .fj_gpu = true};
constexpr LongLivedOptions kCpuDefaults{};

}  // namespace

// The defaults are the GPU arm exactly where `long_lived_gpu_default` holds,
// and a value the caller sets wins over either, until a reset (#457).
TEST_CASE("long-lived: the defaults follow the device, and a set value wins",
          "[long-lived][options]") {
#ifndef MIP_HEURISTICS_HAS_GPU_FJ
    REQUIRE_FALSE(heuristics::long_lived_gpu_default());
#endif
    const LongLivedOptions defaults = heuristics::long_lived_gpu_default() ? kGpuArm : kCpuDefaults;
    Highs h;
    h.setOptionValue("output_flag", false);
    REQUIRE(long_lived_options(h) == defaults);

    const LongLivedOptions flipped{
        .on = !defaults.on, .threads = defaults.threads == 0 ? 3 : 0, .fj_gpu = !defaults.fj_gpu};
    require_option(h, "mip_heuristic_long_lived", flipped.on);
    require_option(h, "mip_heuristic_long_lived_threads", static_cast<int>(flipped.threads));
    require_option(h, "mip_heuristic_fj_gpu", flipped.fj_gpu);
    REQUIRE(long_lived_options(h) == flipped);
    REQUIRE(h.resetOptions() == HighsStatus::kOk);
    REQUIRE(long_lived_options(h) == defaults);
}

TEST_CASE("long-lived: an owner exists only with the option on, once per solve", "[long-lived]") {
    for (const bool on : {false, true}) {
        int owners = 0;
        HookGuard guard([&](HighsMipSolver& mipsolver, LongLivedOwner& /*owner*/) {
            REQUIRE_FALSE(mipsolver.submip);
            ++owners;
        });
        Highs h;
        h.setOptionValue("output_flag", false);
        require_option(h, "threads", 1);
        cpu_long_lived_defaults(h);
        require_option(h, "mip_heuristic_long_lived", on);
        REQUIRE(h.readModel(instances_dir() + "/flugpl.mps") == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(owners == (on ? 1 : 0));
    }
}

// #337: a RINS/RENS sub-MIP copies every option of its parent, so with slots
// asked for it would start its own unless `submip` kept it out.  It gets no
// owner, so every long-lived call there is a null test and no slot starts.
// Its chain is skipped too ("Options:
// long-lived slots skip the chain in a sub-MIP only").
TEST_CASE("long-lived: a sub-MIP has no owner and starts no slot", "[long-lived][submip]") {
    // `build_bare_mipsolver`'s precondition; a no-op once started.  One
    // thread, as `BareOwner` starts it, so a `threads=1` solve later in the
    // same process still matches the scheduler.
    highs::parallel::initialize_scheduler(1);
    for (const bool submip : {false, true}) {
        int owners = 0;
        HookGuard guard(
            [&](HighsMipSolver& /*mipsolver*/, LongLivedOwner& /*owner*/) { ++owners; });
        Highs h;
        h.setOptionValue("output_flag", false);
        cpu_long_lived_defaults(h);
        require_option(h, "mip_heuristic_long_lived", true);
        require_option(h, "mip_heuristic_long_lived_threads", 2);
        HighsCallback cb(&h);
        auto mipsolver = build_bare_mipsolver(h, cb);
        mipsolver->submip = submip;
        {
            const heuristics::LongLived long_lived(*mipsolver);
            CAPTURE(submip);
            REQUIRE((mipsolver->long_lived_ != nullptr) == !submip);
            if (submip) {
                // Each a null test; a slot would need the owner.
                heuristics::start_long_lived(*mipsolver);
                heuristics::drain_long_lived(*mipsolver);
                heuristics::stop_long_lived(*mipsolver);
            }
        }
        REQUIRE(mipsolver->long_lived_ == nullptr);
        REQUIRE(owners == (submip ? 0 : 1));
    }
}

TEST_CASE("long-lived: a point pushed while B&B runs is installed at the next poll point",
          "[long-lived]") {
    const char* inst = "bell5.mps";
    const Optimum optimum = solve_for_optimum(inst);

    Handshake hs;
    LongLivedOwner* owner = nullptr;
    // The origin of the first poll point after the push, and whether the
    // owner had submitted by then; -1 while no poll point followed it.
    int next_origin = -1;
    bool submitted_by_next = false;
    std::vector<std::string> lines;

    HookGuard guard([&](HighsMipSolver& mipsolver, LongLivedOwner& o) {
        owner = &o;
        start_producer(mipsolver, o, hs, optimum);
    });

    std::function<void(int, const std::string&, const HighsCallbackOutput*)> on_callback =
        [&](int callback_type, const std::string& message, const HighsCallbackOutput* out) {
            if (callback_type == kCallbackLogging) {
                lines.push_back(message);
                return;
            }
            if (callback_type != kCallbackMipUserSolution) {
                return;
            }
            bool pushed = false;
            {
                std::scoped_lock lock(hs.mtx);
                pushed = hs.pushed;
            }
            if (pushed) {
                if (next_origin < 0) {
                    next_origin = out->external_solution_query_origin;
                    submitted_by_next = owner->submitted() > 0;
                }
                return;
            }
            if (out->external_solution_query_origin != kExternalMipSolutionQueryOriginBeforeDive ||
                !(out->mip_primal_bound >
                  optimum.objective + (1e-6 * std::abs(optimum.objective)))) {
                return;
            }
            release_producer(hs);
        };
    auto trampoline = [](int callback_type, const std::string& message,
                         const HighsCallbackOutput* out, HighsCallbackInput* /*in*/, void* data) {
        (*static_cast<decltype(on_callback)*>(data))(callback_type, message, out);
    };

    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    quiet_search(h);
    require_option(h, "mip_heuristic_long_lived", true);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(trampoline), &on_callback) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipUserSolution) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/" + inst) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);

    REQUIRE(hs.pushed);
    REQUIRE(next_origin == kExternalMipSolutionQueryOriginBeforeDive);
    REQUIRE(submitted_by_next);
    REQUIRE(source_codes(lines).contains('J'));
    REQUIRE(h.getInfo().objective_function_value == Catch::Approx(optimum.objective));
}

TEST_CASE("long-lived: a point pushed after the last poll point is installed by the final drain",
          "[long-lived]") {
    const char* inst = "flugpl.mps";
    const Optimum optimum = solve_for_optimum(inst);

    std::atomic<bool> pushed_after_stop{false};
    HookGuard guard([&](HighsMipSolver& mipsolver, LongLivedOwner& o) {
        auto sink = std::make_shared<LongLivedSink>(mipsolver, o, kSolutionSourceFJ);
        o.start([&, sink](LongLivedOwner& self) {
            while (!self.stop_requested()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            static_cast<void>(
                sink->offer(optimum.objective, optimum.x, WorkerTrace{.worker = 0}, 0));
            pushed_after_stop = true;
        });
    });

    // `mip_heuristic_presolve_only` ends with `kSolutionLimit`, which
    // `Highs::run` reports as a warning, so not through `solve_capturing_log`.
    struct LogCapture {
        std::mutex mtx;
        std::vector<std::string> lines;
    } capture;
    auto log_cb = [](int callback_type, const std::string& message,
                     const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/, void* data) {
        if (callback_type == kCallbackLogging) {
            auto* cap = static_cast<LogCapture*>(data);
            std::scoped_lock lock(cap->mtx);
            cap->lines.push_back(message);
        }
    };
    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    quiet_search(h);
    require_option(h, "mip_heuristic_presolve_only", true);
    require_option(h, "mip_heuristic_long_lived", true);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(log_cb), &capture) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/" + inst) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kWarning);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
    const double objective = h.getInfo().objective_function_value;
    std::vector<std::string> lines;
    {
        std::scoped_lock lock(capture.mtx);
        lines = capture.lines;
    }

    REQUIRE(pushed_after_stop);
    REQUIRE(objective == Catch::Approx(optimum.objective));
    REQUIRE(source_codes(lines).contains('J'));
}

namespace {

// A bare solver on `inst` and an owner on it, as the solving thread
// would hold them after setup.
struct BareOwner {
    Highs highs;
    HighsCallback cb{&highs};
    std::unique_ptr<HighsMipSolver> mipsolver;
    std::unique_ptr<LongLivedOwner> owner;

    BareOwner(const char* inst, bool callback_sees_all) {
        highs::parallel::initialize_scheduler(1);
        highs.setOptionValue("output_flag", false);
        if (callback_sees_all) {
            cb.user_callback = [this](int callback_type, const std::string& /*message*/,
                                      const HighsCallbackOutput* /*out*/,
                                      HighsCallbackInput* /*in*/, void* /*data*/) {
                if (callback_type == kCallbackMipSolution) {
                    ++solution_callbacks;
                }
            };
            cb.active[kCallbackMipSolution] = 1;
        }
        mipsolver = build_bare_mipsolver(highs, cb, inst);
        owner = std::make_unique<LongLivedOwner>(*mipsolver);
    }

    // Pushes from a producer thread of its own; the objective is taken here,
    // on the solving thread, since a producer may not read `model_`.
    [[nodiscard]] bool push(const Optimum& point, int epoch) const {
        const HighsObjective objective = highs_objective(mipsolver->model_->col_cost_, point.x);
        bool queued = false;
        std::thread producer(
            [&] { queued = owner->queue().push(epoch, kSolutionSourceFJ, objective, point.x); });
        producer.join();
        return queued;
    }

    int solution_callbacks = 0;
};

}  // namespace

// The drain publishes `numRestarts` before it takes the queue, so this is
// the whole of the epoch rule; a restart is what moves the epoch, and the
// test does not write HiGHS's counter to fake one.
TEST_CASE("long-lived: publishing a later epoch drops the older epoch's entries", "[long-lived]") {
    heuristics::SolutionQueue queue;
    const std::vector<double> x{1.0, 0.0};
    const HighsObjective objective{.value = 1.0, .magnitude = 1.0};
    auto push_from_producer = [&](int epoch) {
        bool queued = false;
        std::thread producer([&] { queued = queue.push(epoch, kSolutionSourceFJ, objective, x); });
        producer.join();
        return queued;
    };
    const double inf = std::numeric_limits<double>::infinity();

    REQUIRE(push_from_producer(0));
    REQUIRE(push_from_producer(0));
    REQUIRE(queue.publish(1, inf, false) == 2);
    REQUIRE_FALSE(push_from_producer(0));
    REQUIRE(push_from_producer(1));

    std::vector<heuristics::SolutionQueue::Entry> taken;
    queue.take(taken);
    REQUIRE(taken.size() == 1);
    REQUIRE(taken.front().epoch == 1);
}

TEST_CASE("long-lived: a non-improving entry reaches trySolution only for the solution callback",
          "[long-lived]") {
    const char* inst = "egout.mps";
    const Optimum optimum = solve_for_optimum(inst);
    const Optimum worse = first_incumbent(inst, optimum.objective);

    // Both are queued: the published bound is +inf until the first drain.
    // Best first, the optimum goes in and the worse point no longer
    // improves on it.
    SECTION("callback off: skipped at the drain, then refused by the filter") {
        BareOwner bare(inst, false);
        REQUIRE(bare.push(worse, 0));
        REQUIRE(bare.push(optimum, 0));
        bare.owner->drain();
        REQUIRE(bare.owner->submitted() == 1);
        REQUIRE(highs_bound(*bare.mipsolver) == Catch::Approx(optimum.objective));
        REQUIRE_FALSE(bare.push(worse, 0));
    }

    SECTION("callback on: every entry is submitted and the callback sees each") {
        BareOwner bare(inst, true);
        REQUIRE(bare.push(worse, 0));
        REQUIRE(bare.push(optimum, 0));
        bare.owner->drain();
        REQUIRE(bare.owner->submitted() == 2);
        REQUIRE(bare.solution_callbacks == 2);
        REQUIRE(highs_bound(*bare.mipsolver) == Catch::Approx(optimum.objective));
        REQUIRE(bare.push(worse, 0));
    }
}

TEST_CASE("long-lived pool: two sinks over one pool keep their own tags while offering at once",
          "[long-lived]") {
    BareOwner bare("egout.mps", false);
    const HighsLp& model = *bare.mipsolver->model_;
    HighsInt marker = -1;
    for (HighsInt j = 0; j < model.num_col_ && marker < 0; ++j) {
        if (model.integrality_[j] != HighsVarType::kContinuous) {
            marker = j;
        }
    }
    REQUIRE(marker >= 0);

    // Each sink offers `kPerSink` points told apart by the integer value
    // at `marker`: no two are twins, and together they fill the pool, so
    // every offer is admitted whatever order the two threads interleave.
    static_assert(kPoolCapacity % 2 == 0, "the two sinks fill the pool exactly");
    constexpr int kPerSink = kPoolCapacity / 2;
    const std::array<int, 2> tags{kSolutionSourceFJ, kSolutionSourceLocalMIP};
    auto tag_of = [&](const std::vector<double>& x) {
        return tags[static_cast<size_t>(x[marker] - 1.0) / kPerSink];
    };
    std::array<std::unique_ptr<LongLivedSink>, 2> sinks;
    for (size_t s = 0; s < 2; ++s) {
        sinks[s] = std::make_unique<LongLivedSink>(*bare.mipsolver, *bare.owner, tags[s]);
    }
    std::latch start(2);
    std::array<int, 2> accepted{0, 0};
    std::vector<std::thread> producers;
    producers.reserve(2);
    for (size_t s = 0; s < 2; ++s) {
        producers.emplace_back([&, s] {
            std::vector<double> x(model.num_col_, 0.0);
            start.arrive_and_wait();
            for (int i = 0; i < kPerSink; ++i) {
                const int id = (static_cast<int>(s) * kPerSink) + i;
                x[marker] = id + 1.0;
                accepted[s] += static_cast<int>(
                    sinks[s]->offer(100.0 - id, x, WorkerTrace{.worker = 0}, 0).accepted);
            }
        });
    }
    for (std::thread& producer : producers) {
        producer.join();
    }
    REQUIRE(accepted == std::array<int, 2>{kPerSink, kPerSink});

    std::vector<SolutionPool::EntryRef> members;
    bare.owner->pool()->entry_refs(members);
    REQUIRE(members.size() == static_cast<size_t>(kPoolCapacity));
    for (const SolutionPool::EntryRef& member : members) {
        REQUIRE(member.source == tag_of(*member.solution));
    }
    // And each accepted point went on to the queue under the same tag.
    std::vector<heuristics::SolutionQueue::Entry> queued;
    bare.owner->queue().take(queued);
    REQUIRE(queued.size() == static_cast<size_t>(kPoolCapacity));
    for (const heuristics::SolutionQueue::Entry& entry : queued) {
        REQUIRE(entry.source == tag_of(entry.x));
    }
}

TEST_CASE("long-lived pool: a B&B incumbent after the chain reaches the pool at the next drain",
          "[long-lived]") {
    const char* inst = "egout.mps";
    const Optimum optimum = solve_for_optimum(inst);
    const Optimum worse = first_incumbent(inst, optimum.objective);
    BareOwner bare(inst, false);
    HighsMipSolver& mipsolver = *bare.mipsolver;

    // The chain's sink, as `run_sequential` holds it when it returns: it
    // found `worse`, which HiGHS took as its incumbent.
    {
        IncumbentSink chain(mipsolver, kSolutionSourceFPR);
        REQUIRE(
            chain.offer(pool_objective(mipsolver, worse.x), worse.x, WorkerTrace{.worker = 0}, 0)
                .accepted);
        bare.owner->seed(chain);
    }
    std::vector<SolutionPool::EntryRef> members;
    bare.owner->pool()->entry_refs(members);
    REQUIRE(members.size() == 1);
    REQUIRE(members.front().source == kSolutionSourceFPR);

    // B&B then finds the optimum, on the solving thread, as a node does.
    mipsolver.mipdata_->trySolution(optimum.x, kSolutionSourceBranching);
    REQUIRE(highs_bound(mipsolver) == Catch::Approx(optimum.objective));
    bare.owner->pool()->entry_refs(members);
    REQUIRE(members.size() == 1);

    bare.owner->drain();
    bare.owner->pool()->entry_refs(members);
    REQUIRE(members.size() == 2);
    REQUIRE(members.front().source == kSolutionSourceHeuristic);
    REQUIRE(*members.front().solution == mipsolver.mipdata_->incumbent);
    REQUIRE(members.back().source == kSolutionSourceFPR);

    // The restart source hands it out, and a producer thread may call it.
    const RestartSource source = bare.owner->restart_source(SolutionPool::RestartPolicy::kBestOnly);
    std::vector<double> restart;
    bool served = false;
    std::thread producer([&] {
        Rng rng(1);
        served = source(rng, restart);
    });
    producer.join();
    REQUIRE(served);
    REQUIRE(restart == mipsolver.mipdata_->incumbent);
}

TEST_CASE("long-lived pool: every drain of a solve leaves HiGHS's incumbent the pool's best",
          "[long-lived]") {
    const char* inst = "bell5.mps";
    HighsMipSolver* solver = nullptr;
    LongLivedOwner* owner = nullptr;
    HookGuard guard([&](HighsMipSolver& mipsolver, LongLivedOwner& o) {
        solver = &mipsolver;
        owner = &o;
    });

    // Recorded in the callback and asserted after `run`: a throw from the
    // callback would unwind through HiGHS.
    int checked = 0;
    int mismatched = 0;
    bool heuristic_led = false;
    int highs_after_heuristic = 0;
    // When long-lived slots or the GPU race run, each logs from its own
    // thread while B&B logs on the solving thread (`LongLivedSink`), so the
    // lines take a lock (#459).
    std::mutex lines_mtx;
    std::vector<std::string> lines;
    std::function<void(int, const std::string&)> on_callback = [&](int callback_type,
                                                                   const std::string& message) {
        if (callback_type == kCallbackLogging) {
            const std::scoped_lock lock(lines_mtx);
            lines.push_back(message);
            return;
        }
        if (callback_type != kCallbackMipUserSolution || solver->mipdata_->incumbent.empty()) {
            return;
        }
        // The callback runs right after the drain, on the solving thread.
        const std::vector<double>& incumbent = solver->mipdata_->incumbent;
        std::vector<double> best;
        Rng rng(0);
        const bool served =
            owner->restart_source(SolutionPool::RestartPolicy::kBestOnly)(rng, best);
        mismatched +=
            static_cast<int>(!served || pool_objective(*solver, best) !=
                                            Catch::Approx(pool_objective(*solver, incumbent)));
        std::vector<SolutionPool::EntryRef> members;
        owner->pool()->entry_refs(members);
        const bool highs_leads = members.front().source == kSolutionSourceHeuristic;
        highs_after_heuristic += static_cast<int>(highs_leads && heuristic_led);
        heuristic_led = heuristic_led || !highs_leads;
        ++checked;
    };
    auto trampoline = [](int callback_type, const std::string& message,
                         const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/,
                         void* data) {
        (*static_cast<decltype(on_callback)*>(data))(callback_type, message);
    };

    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    require_option(h, "threads", 1);
    require_option(h, "random_seed", 0);
    require_option(h, "presolve", std::string("off"));
    require_option(h, "mip_allow_restart", false);
    require_option(h, "log_dev_level", 3);
    // The chain's seeding alone: a long-lived thread or the GPU race (the
    // defaults where CUDA finds a device) adds to the pool from its own
    // thread, so a find of theirs between a drain and the callback would
    // lead the pool unseen by HiGHS.
    cpu_long_lived_defaults(h);
    require_option(h, "mip_heuristic_long_lived", true);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(trampoline), &on_callback) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipUserSolution) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/" + inst) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);

    REQUIRE(checked > 0);
    REQUIRE(mismatched == 0);
    // A heuristic's point led the pool at one drain and HiGHS's at a later
    // one: B&B improved on the chain, and that point reached the pool.
    REQUIRE(heuristic_led);
    REQUIRE(highs_after_heuristic > 0);
    // The final line, after the last drain, gives the pool's best as HiGHS's
    // answer (presolve is off, so the two share a space).  Whether a chain
    // point is still among its members depends on how many points B&B finds
    // after the chain, which is upstream's search, so the chain's seeding is
    // asserted by `heuristic_led` above, not here.
    const auto line = std::ranges::find_if(lines | std::views::reverse, [](const std::string& l) {
        return l.contains("[LongLivedPool] ");
    });
    REQUIRE(line != lines.rend());
    const double best = std::stod(line->substr(line->find("best=") + 5));
    REQUIRE(best == Catch::Approx(h.getInfo().objective_function_value));
}

TEST_CASE("long-lived: a full queue gives an older epoch's entry up for a newer one",
          "[long-lived]") {
    heuristics::SolutionQueue queue;
    const std::vector<double> x{1.0, 0.0};
    const HighsObjective good{.value = 1.0, .magnitude = 1.0};
    const HighsObjective worse{.value = 2.0, .magnitude = 1.0};
    for (size_t i = 0; i < heuristics::kLongLivedQueueCapacity; ++i) {
        REQUIRE(queue.push(0, kSolutionSourceFJ, good, x));
    }
    // By rank alone the worse point is refused: every entry beats it.
    REQUIRE_FALSE(queue.push(0, kSolutionSourceFJ, worse, x));
    REQUIRE(queue.push(1, kSolutionSourceFJ, worse, x));

    std::vector<heuristics::SolutionQueue::Entry> taken;
    queue.take(taken);
    REQUIRE(taken.size() == heuristics::kLongLivedQueueCapacity);
    REQUIRE(std::ranges::count_if(taken, [](const auto& e) { return e.epoch == 1; }) == 1);
}

namespace {

size_t count_field(const std::vector<std::string>& lines, const std::string& key,
                   const std::string& value) {
    return static_cast<size_t>(
        std::ranges::count_if(lines, [&](const std::string& l) { return field(l, key) == value; }));
}

void slots_on(Highs& h, int threads) {
    require_option(h, "threads", 1);
    require_option(h, "random_seed", 0);
    require_option(h, "log_dev_level", 3);
    require_option(h, "mip_heuristic_long_lived", true);
    require_option(h, "mip_heuristic_long_lived_threads", threads);
    slots_at_any_size(h);
    // CPU slots only; `gpu_on` adds the race.
    require_option(h, "mip_heuristic_fj_gpu", false);
}

}  // namespace

TEST_CASE("long-lived slots: an FJ slot takes the lane table and exchange options",
          "[long-lived]") {
    // FJ alone, so every slot is FJ's; the flags reach it as they reach the
    // chain's FJ (#365).
    for (const bool on : {false, true}) {
        Highs h;
        h.setOptionValue("output_flag", false);
        select_heuristics(h, "fj");
        // No slot without the mode (#337).
        require_option(h, "mip_heuristic_long_lived", true);
        require_option(h, "mip_heuristic_long_lived_threads", 3);
        slots_at_any_size(h);
        require_option(h, "mip_heuristic_fj_personas", on);
        require_option(h, "mip_heuristic_fj_exchange", on);
        const auto specs = heuristics::long_lived_slot_specs(h.getOptions(), 100);
        REQUIRE(specs.size() == 3);
        for (int i = 0; std::cmp_less(i, specs.size()); ++i) {
            const auto& spec = specs[static_cast<size_t>(i)];
            CHECK(spec.worker == i);
            CHECK(spec.budget.fj_personas == on);
            CHECK(spec.budget.fj_exchange == on);
        }
    }
}

TEST_CASE("long-lived slots: they start only when both options ask for them", "[long-lived]") {
    struct Case {
        bool on;
        int threads;
        int min_nnz;
        size_t slots;
    };
    // flugpl's presolved model is far below the last case's floor (#467).
    for (const Case c : {Case{.on = true, .threads = 0, .min_nnz = 0, .slots = 0},
                         Case{.on = false, .threads = 4, .min_nnz = 0, .slots = 0},
                         Case{.on = true, .threads = 4, .min_nnz = 0, .slots = 4},
                         Case{.on = true, .threads = 4, .min_nnz = 1000, .slots = 0}}) {
        INFO("on = " << c.on << ", K = " << c.threads << ", min_nnz = " << c.min_nnz);
        const auto lines = solve_capturing_log("flugpl.mps", [&](Highs& h) {
            slots_on(h, c.threads);
            require_option(h, "mip_heuristic_long_lived", c.on);
            require_option(h, "mip_heuristic_long_lived_min_nnz", c.min_nnz);
        });
        // The trace is on, so a missing slot line is not a missing trace.
        REQUIRE(log_contains(lines, "[Heur] name=fj phase=presolve "));
        REQUIRE(slot_lines(lines).size() == c.slots);
    }
}

// #467: no slot on a presolved model below `mip_heuristic_long_lived_min_nnz`
// nonzeros, the floor inclusive, and 0 is no floor.
TEST_CASE("long-lived slots: none below the size floor", "[long-lived]") {
    Highs h;
    h.setOptionValue("output_flag", false);
    select_heuristics(h, "fj");
    require_option(h, "mip_heuristic_long_lived", true);
    require_option(h, "mip_heuristic_long_lived_threads", 2);
    HighsInt floor = 0;
    REQUIRE(h.getOptionValue("mip_heuristic_long_lived_min_nnz", floor) == HighsStatus::kOk);
    REQUIRE(floor == 1000);
    const auto slots = [&](size_t nnz) {
        return heuristics::long_lived_slot_specs(h.getOptions(), nnz).size();
    };
    CHECK(slots(999) == 0);
    CHECK(slots(1000) == 2);
    slots_at_any_size(h);
    CHECK(slots(0) == 2);
    // Above the floor, still none without a heuristic a slot can run: FPR
    // has no run-until-stopped entry point.  Scylla alone is one (#414),
    // with the GPU race off so a CUDA build does not withhold it (#429).
    select_heuristics(h, "fpr");
    CHECK(slots(1000) == 0);
    select_heuristics(h, "scylla");
    enable_scylla(h, 0.05);
    require_option(h, "mip_heuristic_fj_gpu", false);
    CHECK(slots(1000) == 2);
}

// #467: what a sub-MIP's chain skip reads (`run_presolve`, copied by
// `solveSubMip`) is whether slots started, not whether the options ask for
// them: none on a model below the floor, and none once the solve stops.
TEST_CASE("long-lived slots: the solve's flag says whether they started", "[long-lived][submip]") {
    // `build_bare_mipsolver`'s precondition; a no-op once started.
    highs::parallel::initialize_scheduler(1);
    for (const bool floored : {false, true}) {
        CAPTURE(floored);
        Highs h;
        h.setOptionValue("output_flag", false);
        slots_on(h, 2);
        if (floored) {
            // flugpl has fewer nonzeros than this.
            require_option(h, "mip_heuristic_long_lived_min_nnz", 1000);
        }
        HighsCallback cb(&h);
        auto mipsolver = build_bare_mipsolver(h, cb);
        {
            const heuristics::LongLived long_lived(*mipsolver);
            REQUIRE_FALSE(mipsolver->long_lived_slots_);
            heuristics::start_long_lived(*mipsolver);
            CHECK(mipsolver->long_lived_slots_ == !floored);
            // A second start, as a root restart's `goto restart` makes,
            // starts nothing and leaves the flag alone.
            heuristics::start_long_lived(*mipsolver);
            CHECK(mipsolver->long_lived_slots_ == !floored);
            heuristics::stop_long_lived(*mipsolver);
            CHECK_FALSE(mipsolver->long_lived_slots_);
        }
    }
}

TEST_CASE("long-lived slots: dealt round-robin in chain order, FJ first", "[long-lived]") {
    // All five slot heuristics on (Scylla, ruin and recombine ship at 0);
    // FPR has no slot entry point, so it takes none.  In a CUDA build the
    // GPU race leaves the pump out (#429); elsewhere it changes nothing.
    for (const bool gpu : {false, true}) {
        Highs h;
        h.setOptionValue("output_flag", false);
        enable_scylla(h);
        require_option(h, "mip_heuristic_ruin_effort", 1.0);
        require_option(h, "mip_heuristic_recombine_effort", 1.0);
        require_option(h, "mip_heuristic_long_lived", true);
        require_option(h, "mip_heuristic_fj_gpu", gpu);
        slots_at_any_size(h);
        std::vector<std::string> order = {"fj", "local_mip", "scylla", "ruin", "recombine"};
        if (heuristics::long_lived_gpu_requested(h.getOptions())) {
            order.erase(order.begin() + 2);
        }
        CHECK(heuristics::long_lived_pump_withheld(h.getOptions()) == (order.size() == 4));
        for (int k = 1; k <= 6; ++k) {
            INFO("K = " << k << ", gpu = " << gpu);
            require_option(h, "mip_heuristic_long_lived_threads", k);
            const auto specs = heuristics::long_lived_slot_specs(h.getOptions(), 100);
            REQUIRE(std::cmp_equal(specs.size(), k));
            for (size_t i = 0; i < specs.size(); ++i) {
                CHECK(std::string(specs[i].name) == order[i % order.size()]);
                CHECK(std::cmp_equal(specs[i].worker, i / order.size()));
                // Only the pump's has no plain entry point.
                CHECK((specs[i].run == nullptr) == (order[i % order.size()] == "scylla"));
            }
        }
    }
}

// A PDLP solve at its cap leaves an attempt room for the rounding, at any
// effort, and a worker's patience outlasts the attempt its start point takes.
// The LP is larger than the model, as with aux columns or the cut row.
TEST_CASE("long-lived pump: a capped solve leaves the attempt room to round", "[long-lived]") {
    constexpr size_t kNnz = 100;
    constexpr size_t kNnzLp = 260;
    for (const double effort : {1e-3, 0.05, 0.5, 1.0, kScyllaMeasuredEffort}) {
        for (const double patience : {0.0, 0.01, 1.0}) {
            INFO("effort = " << effort << ", patience = " << patience);
            Highs h;
            h.setOptionValue("output_flag", false);
            select_heuristics(h, "scylla");
            enable_scylla(h, effort);
            require_option(h, "mip_heuristic_scylla_patience", patience);
            require_option(h, "mip_heuristic_long_lived", true);
            require_option(h, "mip_heuristic_long_lived_threads", 1);
            slots_at_any_size(h);
            const auto specs = heuristics::long_lived_slot_specs(h.getOptions(), kNnz);
            REQUIRE(specs.size() == 1);
            const HeuristicBudget& spec = specs.front().budget;
            const HeuristicBudget budget = scylla::until_stopped_rounding_budget(spec, kNnzLp);
            // `ContestedPdlp` scales the cap to the LP and floors it again.
            const auto cap = scylla::until_stopped_pdlp_iter_cap(spec.attempt_cap, kNnz);
            const size_t iters = std::max(static_cast<size_t>(cap) * kNnz / kNnzLp,
                                          static_cast<size_t>(kMinPdlpIterCap));
            CHECK(2 * iters * kNnzLp <= budget.attempt_cap);
            CHECK(budget.worker_stale >= 2 * budget.attempt_cap);
            CHECK((budget.worker_stale == std::numeric_limits<size_t>::max()) == (patience == 0.0));
        }
    }
}

TEST_CASE("long-lived slots: they oversubscribe past the hardware thread count", "[long-lived]") {
    using heuristics::long_lived_oversubscribes;
    // The 8-core Mac without SMT: HiGHS's default `threads` is every core.
    STATIC_REQUIRE_FALSE(long_lived_oversubscribes(8, 0, 8));
    STATIC_REQUIRE(long_lived_oversubscribes(8, 1, 8));
    // A 16-thread SMT box at its default 8: the siblings hold 8 slots.
    STATIC_REQUIRE_FALSE(long_lived_oversubscribes(8, 8, 16));
    STATIC_REQUIRE(long_lived_oversubscribes(8, 9, 16));
    // No slot, nothing to blame, however many scheduler threads.
    STATIC_REQUIRE_FALSE(long_lived_oversubscribes(9, 0, 8));
    // An unknown hardware count never warns.
    STATIC_REQUIRE_FALSE(long_lived_oversubscribes(64, 64, 0));
}

TEST_CASE("long-lived slots: one warning when they oversubscribe, none otherwise", "[long-lived]") {
    // The hardware count is the owner's, set from the start hook, so the
    // solve starts two slots whatever the machine; `slots_on` pins one
    // scheduler thread.
    struct Case {
        bool on;
        int threads;
        unsigned hardware;
        long warnings;
    };
    for (const Case c : {Case{.on = true, .threads = 0, .hardware = 1, .warnings = 0},
                         Case{.on = false, .threads = 2, .hardware = 2, .warnings = 0},
                         Case{.on = true, .threads = 2, .hardware = 3, .warnings = 0},
                         Case{.on = true, .threads = 2, .hardware = 2, .warnings = 1}}) {
        INFO("on = " << c.on << ", K = " << c.threads << ", hardware = " << c.hardware);
        HookGuard guard([&](HighsMipSolver& /*mipsolver*/, LongLivedOwner& o) {
            // The owner's own count first: a 0 would silence the warning
            // everywhere.
            CHECK(o.hardware_threads() > 0);
            if (std::thread::hardware_concurrency() > 0) {
                CHECK(o.hardware_threads() <= std::thread::hardware_concurrency());
            }
            o.set_hardware_threads(c.hardware);
        });
        const auto lines = solve_capturing_log("flugpl.mps", [&](Highs& h) {
            slots_on(h, c.threads);
            require_option(h, "mip_heuristic_long_lived", c.on);
        });
        REQUIRE(slot_lines(lines).size() == static_cast<size_t>(c.on ? c.threads : 0));
        CHECK(std::ranges::count_if(lines, [](const std::string& l) {
                  return l.contains("Long-lived mode: ");
              }) == c.warnings);
    }
}

TEST_CASE("long-lived slots: one line per thread, booked at the end of the solve", "[long-lived]") {
    // Slots start from the owner, which only the main MIP has ("an owner
    // exists only with the option on, once per solve"); a sub-MIP logs
    // nothing here, so this line count could not show one anyway.
    const auto lines = solve_capturing_log("bell5.mps", [](Highs& h) {
        slots_on(h, 4);
        require_option(h, "mip_allow_restart", false);
    });
    const auto slots = slot_lines(lines);
    REQUIRE(slots.size() == 4);
    // Dealt round-robin over the heuristics whose effort is above zero: FJ
    // and LocalMIP at the defaults.
    REQUIRE(count_field(slots, "name", "fj") == 2);
    REQUIRE(count_field(slots, "name", "local_mip") == 2);
    REQUIRE(count_field(slots, "stopped_by", "end") + count_field(slots, "stopped_by", "done") ==
            4);
    for (const std::string& slot : slots) {
        REQUIRE_FALSE(field(slot, "dispatch").empty());
        REQUIRE_FALSE(field(slot, "join_ms").empty());
    }
}

namespace {

// A slots-on solve of `inst` whose log is captured, with the MIP solution
// callback on: the drain then submits every queued point
// (`callback_sees_all`), so a slot's accepted point is a submitted one.
struct OwnerSolve {
    std::vector<std::string> lines;
    // What the owner had submitted when it logged its pool, after the final
    // drain.
    size_t submitted = 0;
    // What it had submitted as each slot line was logged, after that
    // phase's drains (`restart_long_lived`, `stop_long_lived`).
    std::vector<size_t> submitted_at_slot_line;
    // Log lines that reached the callback from a thread other than the
    // solving thread: a long-lived producer's `[HeurSol]` and its own lines.
    size_t lines_off_solving_thread = 0;
    HighsStatus run_status = HighsStatus::kError;
    HighsModelStatus status = HighsModelStatus::kNotset;
    double objective = 0.0;
};

template <typename Configure>
OwnerSolve solve_with_owner(const char* inst, Configure&& configure) {
    LongLivedOwner* owner = nullptr;
    HookGuard guard([&](HighsMipSolver& /*mipsolver*/, LongLivedOwner& o) { owner = &o; });
    std::mutex mtx;
    OwnerSolve out;
    const std::thread::id solving_thread = std::this_thread::get_id();
    std::function<void(int, const std::string&)> on_callback = [&](int callback_type,
                                                                   const std::string& message) {
        if (callback_type != kCallbackLogging) {
            return;
        }
        std::scoped_lock lock(mtx);
        out.lines.push_back(message);
        out.lines_off_solving_thread +=
            static_cast<size_t>(std::this_thread::get_id() != solving_thread);
        // The pool line is logged on the solving thread, after the final drain.
        if (message.contains("[LongLivedPool] ")) {
            out.submitted = owner->submitted();
        }
        if (message.contains("[Heur] ") && message.contains(" phase=longlived ")) {
            out.submitted_at_slot_line.push_back(owner->submitted());
        }
    };
    auto trampoline = [](int callback_type, const std::string& message,
                         const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/,
                         void* data) {
        (*static_cast<decltype(on_callback)*>(data))(callback_type, message);
    };

    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    configure(h);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(trampoline), &on_callback) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipSolution) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/" + inst) == HighsStatus::kOk);
    out.run_status = h.run();
    out.status = h.getModelStatus();
    out.objective = h.getInfo().objective_function_value;
    std::scoped_lock lock(mtx);
    return out;
}

}  // namespace

// #334: a slot's own point, not one a test pushes, becomes HiGHS's incumbent.
// No clock decides it: at each poll the solving thread waits in the callback
// until a slot has traced a point below the chain's best that either is one a
// drain has installed or beats HiGHS's bound, which a later poll's drain must
// then install.  The sink queues a point before it traces it, so a drain can
// install one whose line comes later: the bound is kept for that line.  A
// loaded machine only waits longer; the cap, per wait, is for a slot that
// finds nothing.
TEST_CASE("long-lived slots: a slot finds a point and HiGHS takes it as its incumbent",
          "[long-lived]") {
    constexpr auto kCap = std::chrono::seconds(30);
    const std::thread::id solving_thread = std::this_thread::get_id();

    LongLivedOwner* owner = nullptr;
    HookGuard guard([&](HighsMipSolver& /*mipsolver*/, LongLivedOwner& o) { owner = &o; });

    std::mutex mtx;
    std::condition_variable offered;
    std::vector<std::string> lines;
    // With `threads=1` the chain offers on the solving thread and a slot on
    // its own, so the thread tells them apart.
    double chain_best = kHighsInf;
    std::vector<double> slot_offers;
    bool gave_up = false;
    size_t submitted = 0;
    double last_bound = kHighsInf;
    std::vector<double> drained_bounds;
    double installed = kHighsInf;

    std::function<void(int, const std::string&, const HighsCallbackOutput*)> on_callback =
        [&](int callback_type, const std::string& message, const HighsCallbackOutput* out) {
            std::unique_lock lock(mtx);
            if (callback_type == kCallbackLogging) {
                lines.push_back(message);
                if (message.contains("[HeurSol] ")) {
                    const double obj = std::stod(field(message, "obj"));
                    if (std::this_thread::get_id() == solving_thread) {
                        chain_best = std::min(chain_best, obj);
                    } else {
                        slot_offers.push_back(obj);
                        offered.notify_all();
                    }
                }
                return;
            }
            if (callback_type != kCallbackMipUserSolution ||
                out->external_solution_query_origin == kExternalMipSolutionQueryOriginAfterSetup) {
                return;
            }
            const double bound = out->mip_primal_bound;
            // The drain ran before this callback.
            if (owner->submitted() > submitted && bound < last_bound - 0.5) {
                drained_bounds.push_back(bound);
            }
            submitted = owner->submitted();
            last_bound = bound;
            if (installed < kHighsInf || gave_up) {
                return;
            }
            gave_up = !offered.wait_for(lock, kCap, [&] {
                for (const double obj : slot_offers) {
                    const bool is_drained = std::ranges::any_of(
                        drained_bounds,
                        [&](double drained) { return obj == Catch::Approx(drained); });
                    if (is_drained && obj < chain_best - 0.5) {
                        installed = std::min(installed, obj);
                    }
                }
                return installed < kHighsInf ||
                       std::ranges::any_of(
                           slot_offers,
                           [&](double obj) { return obj < std::min(chain_best, bound) - 0.5; });
            });
        };
    auto trampoline = [](int callback_type, const std::string& message,
                         const HighsCallbackOutput* out, HighsCallbackInput* /*in*/, void* data) {
        (*static_cast<decltype(on_callback)*>(data))(callback_type, message, out);
    };

    // lseu: integer costs, so a better point is better by 1 or more; the
    // chain, FPR left out, stops well short of its optimum 1120, and FJ and
    // LocalMIP get a slot each.  No restart: a pause would drop the slots a
    // poll waits for.  No sub-MIP heuristic, which could take the incumbent
    // between a poll's wait and the next drain.
    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    slots_on(h, 2);
    require_option(h, "mip_allow_restart", false);
    require_option(h, "mip_heuristic_run_rins", false);
    require_option(h, "mip_heuristic_run_rens", false);
    require_option(h, "mip_heuristic_run_root_reduced_cost", false);
    require_option(h, "mip_heuristic_fpr_effort", 0.0);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(trampoline), &on_callback) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipUserSolution) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/lseu.mps") == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);

    const auto slots = slot_lines(lines);
    REQUIRE(slots.size() == 2);
    REQUIRE_FALSE(gave_up);
    REQUIRE(count_field(slots, "found", "1") > 0);
    REQUIRE(chain_best > 1120.5);
    REQUIRE(installed < chain_best - 0.5);
    REQUIRE(h.getInfo().objective_function_value == Catch::Approx(1120.0));
}

TEST_CASE("long-lived slots: the time limit stops every slot, and their points reach HiGHS",
          "[long-lived]") {
    // issue-3166 is far from solved at the limit, so B&B is still running
    // when it passes.
    const OwnerSolve solve = solve_with_owner("issue-3166.mps", [](Highs& h) {
        slots_on(h, 2);
        // The chain cut to FJ's short dispatch, so it ends well inside the
        // limit and the slots (two FJ) start.
        require_option(h, "mip_heuristic_fpr_effort", 0.0);
        require_option(h, "mip_heuristic_local_mip_effort", 0.0);
        require_option(h, "time_limit", 3.0);
    });
    REQUIRE(solve.run_status == HighsStatus::kWarning);
    REQUIRE(solve.status == HighsModelStatus::kTimeLimit);

    const auto slots = slot_lines(solve.lines);
    REQUIRE(slots.size() == 2);
    REQUIRE(count_field(slots, "stopped_by", "deadline") == 2);
    // One-sided: whether a slot finds anything in the time left is not the
    // mechanism; that a found point is submitted is.
    if (count_field(slots, "found", "1") > 0) {
        REQUIRE(solve.submitted > 0);
    }
}

TEST_CASE("long-lived slots: a restart pauses every slot and they resume in the new space",
          "[long-lived]") {
    // lseu restarts at the root; each restart pauses both slots (one line
    // each) and, when the solve goes on, resumes them over the new model
    // (#361), so the solve books one more pair of lines at its end.
    const OwnerSolve solve = solve_with_owner("lseu.mps", [](Highs& h) { slots_on(h, 2); });
    REQUIRE(solve.run_status == HighsStatus::kOk);
    REQUIRE(solve.status == HighsModelStatus::kOptimal);
    REQUIRE(solve.objective == Catch::Approx(1120.0));

    // Every `performRestart` follows one of these two messages.
    const auto restarts =
        static_cast<size_t>(std::ranges::count_if(solve.lines, [](const std::string& l) {
            return l.contains(" inactive integer columns, restarting") ||
                   l.contains("Restarting search from the root node");
        }));
    REQUIRE(restarts >= 1);
    // A restart's presolve can finish the solve itself (once a slot
    // installed the optimum), and then nothing resumes after it.  `runSetup`
    // logs this line only when the solve goes on, which is exactly when the
    // slots resume (no limit is set, so `terminate()` stays false).
    const auto setups = static_cast<size_t>(std::ranges::count_if(
        solve.lines, [](const std::string& l) { return l.contains("Model after restart has "); }));
    REQUIRE((setups == restarts || setups + 1 == restarts));
    const auto slots = slot_lines(solve.lines);
    // A pair per phase: the first, and one per resume.  The phase a restart
    // ends books `restart`, or `done` for a slot that returned on its own
    // first; the phase after the last resume ends with the solve.
    REQUIRE(slots.size() == 2 * (setups + 1));
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::string why = field(slots[i], "stopped_by");
        if (i < 2 * restarts) {
            REQUIRE((why == "restart" || why == "done"));
        } else {
            REQUIRE(why != "restart");
        }
    }
    // The lines of one phase come together, two per phase, each after every
    // drain of its phase and before the next phase starts.  A resumed slot
    // offering into an old epoch's queue would have every point refused:
    // with the callback on, a phase whose slots found a point submits at
    // least one.  One-sided: whether a phase finds anything is not the
    // mechanism.
    REQUIRE(solve.submitted_at_slot_line.size() == slots.size());
    size_t before = 0;
    for (size_t i = 0; i + 1 < slots.size(); i += 2) {
        const size_t after = solve.submitted_at_slot_line[i];
        if (field(slots[i], "found") == "1" || field(slots[i + 1], "found") == "1") {
            REQUIRE(after > before);
        }
        before = after;
    }
    if (setups == 0) {
        SKIP("the only restart's presolve finished the solve: no resume to observe");
    }
}

TEST_CASE("long-lived pool: a restart carries the members feasible in the new space",
          "[long-lived]") {
    // No slot runs, so the one solve is reproducible.  The chain's own
    // members rarely survive a restart: what triggers it is columns fixed
    // against the cutoff, and a member with one of them elsewhere is
    // infeasible once crushed.  So two kinds are injected before it, each
    // under a tag no heuristic of this solve has: the cheapest feasible
    // neighbours of the incumbent, one integer column away, some of which
    // keep their column; and the incumbent with every integer column at one
    // half, which no presolved space takes.
    constexpr int kNeighbourTag = kSolutionSourceRuin;
    constexpr int kBadTag = kSolutionSourceScylla;
    HighsMipSolver* solver = nullptr;
    LongLivedOwner* owner = nullptr;
    HookGuard guard([&](HighsMipSolver& mipsolver, LongLivedOwner& o) {
        solver = &mipsolver;
        owner = &o;
    });

    // Recorded in the callback and asserted after `run`: a throw from the
    // callback would unwind through HiGHS.
    struct Epoch {
        std::string line;
        size_t members = 0;
        size_t infeasible = 0;
        size_t neighbours = 0;
        size_t bad = 0;
    };
    std::vector<size_t> before;
    size_t injected = 0;
    bool bad_carried = false;
    std::vector<Epoch> epochs;
    std::vector<SolutionPool::EntryRef> refs;
    std::function<void(int, const std::string&)> on_callback = [&](int callback_type,
                                                                   const std::string& message) {
        if (callback_type != kCallbackLogging || solver == nullptr || !solver->mipdata_) {
            return;
        }
        if (message.contains("[LongLivedPool] ")) {
            // The owner's last line: the solver may be gone by the next.
            solver = nullptr;
            return;
        }
        if (message.contains(" inactive integer columns, restarting")) {
            // On the solving thread, right before `performRestart`.
            const std::vector<double>& incumbent = solver->mipdata_->incumbent;
            auto inject = [&](const std::vector<double>& point, int tag) {
                return owner->pool()
                    ->try_add(pool_objective(*solver, point),
                              std::make_shared<const std::vector<double>>(point), tag,
                              SolutionPool::Admission::kAlways)
                    .accepted;
            };
            if (before.empty() && !incumbent.empty()) {
                const HighsLp& model = *solver->model_;
                std::vector<std::pair<double, std::vector<double>>> neighbours;
                for (size_t j = 0; j < incumbent.size(); ++j) {
                    if (model.integrality_[j] != HighsVarType::kInteger) {
                        continue;
                    }
                    for (const double step : {-1.0, 1.0}) {
                        std::vector<double> point = incumbent;
                        point[j] += step;
                        MipViolation violation{};
                        HighsCDouble objective = 0.0;
                        if (solver->solutionFeasible(&model, point, nullptr, violation,
                                                     objective)) {
                            neighbours.emplace_back(static_cast<double>(objective),
                                                    std::move(point));
                        }
                    }
                }
                std::ranges::sort(neighbours);
                neighbours.resize(std::min<size_t>(neighbours.size(), 4));
                for (const auto& [objective, point] : neighbours) {
                    injected += static_cast<size_t>(inject(point, kNeighbourTag));
                }
                // Last: the next `kAlways` offer would evict the worst.
                std::vector<double> bad = incumbent;
                for (size_t j = 0; j < bad.size(); ++j) {
                    if (model.integrality_[j] == HighsVarType::kInteger) {
                        bad[j] = 0.5;
                    }
                }
                bad_carried = inject(bad, kBadTag);
                injected += static_cast<size_t>(bad_carried);
            }
            before.push_back(static_cast<size_t>(owner->pool()->size()));
        } else if (message.contains("[LongLivedCarry] ")) {
            owner->pool()->entry_refs(refs);
            Epoch epoch{.line = message, .members = refs.size()};
            for (const SolutionPool::EntryRef& ref : refs) {
                MipViolation violation{};
                HighsCDouble objective = 0.0;
                const bool feasible =
                    std::cmp_equal(ref.solution->size(), solver->model_->num_col_) &&
                    solver->solutionFeasible(solver->model_, *ref.solution, nullptr, violation,
                                             objective);
                epoch.infeasible += static_cast<size_t>(!feasible);
                epoch.neighbours += static_cast<size_t>(ref.source == kNeighbourTag);
                epoch.bad += static_cast<size_t>(ref.source == kBadTag);
            }
            epochs.push_back(std::move(epoch));
        }
    };
    auto trampoline = [](int callback_type, const std::string& message,
                         const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/,
                         void* data) {
        (*static_cast<decltype(on_callback)*>(data))(callback_type, message);
    };

    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    slots_on(h, 0);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(trampoline), &on_callback) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/lseu.mps") == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == Catch::Approx(1120.0));

    REQUIRE_FALSE(before.empty());
    REQUIRE_FALSE(epochs.empty());
    REQUIRE(injected >= 2);
    REQUIRE(bad_carried);
    const Epoch& first = epochs.front();
    INFO(first.line << "before: " << before.front() << ", members: " << first.members);
    CHECK(field(first.line, "carried") == std::to_string(before.front()));
    CHECK(std::stoi(field(first.line, "dropped")) >= 1);
    CHECK(std::stoi(field(first.line, "kept")) >= 1);
    CHECK(first.neighbours >= 1);
    CHECK(first.bad == 0);
    for (const Epoch& epoch : epochs) {
        CHECK(epoch.members >= 1);
        CHECK(epoch.infeasible == 0);
    }
}

TEST_CASE("long-lived pool: resume queues a member only when the new space made it better",
          "[long-lived]") {
    const char* inst = "bell5.mps";
    const Optimum optimum = solve_for_optimum(inst);
    // HiGHS's bound at the restart: what it was, none (no incumbent), or the
    // carried member's own objective in the new space.
    enum class Bound { kKept, kNone, kMember };
    struct Case {
        bool cheaper;
        int threads;
        Bound bound;
        size_t queued;
    };
    for (const Case c :
         {Case{.cheaper = false, .threads = 2, .bound = Bound::kNone, .queued = 0},
          Case{.cheaper = true, .threads = 0, .bound = Bound::kKept, .queued = 0},
          Case{.cheaper = true, .threads = 2, .bound = Bound::kKept, .queued = 1},
          Case{.cheaper = true, .threads = 2, .bound = Bound::kNone, .queued = 1},
          Case{.cheaper = true, .threads = 2, .bound = Bound::kMember, .queued = 0}}) {
        INFO("cheaper = " << c.cheaper << ", K = " << c.threads
                          << ", bound = " << static_cast<int>(c.bound));
        BareOwner bare(inst, false);
        HighsMipSolver& mipsolver = *bare.mipsolver;
        require_option(bare.highs, "mip_heuristic_long_lived", true);
        require_option(bare.highs, "mip_heuristic_long_lived_threads", c.threads);
        require_option(bare.highs, "mip_heuristic_fj_gpu", false);
        slots_at_any_size(bare.highs);
        // `upper_bound` excludes the offset that pool objectives include, so
        // without the conversion this makes the bound look far better.  The
        // two models' offsets agree, as an incumbent's objective needs.
        REQUIRE(bare.highs.changeObjectiveOffset(1e7) == HighsStatus::kOk);
        mipsolver.mipdata_->presolvedModel.offset_ = 1e7;
        {
            IncumbentSink chain(mipsolver, kSolutionSourceFPR);
            REQUIRE(chain
                        .offer(pool_objective(mipsolver, optimum.x), optimum.x,
                               WorkerTrace{.worker = 0}, 0)
                        .accepted);
            bare.owner->seed(chain);
        }
        bare.owner->stop();
        bare.owner->carry_pool();
        if (c.cheaper) {
            // What a new presolve that fixes a column at a better value
            // does to a member's objective: a column it uses gets cheaper.
            const auto used = std::ranges::find_if(optimum.x, [](double v) { return v >= 1.0; });
            REQUIRE(used != optimum.x.end());
            mipsolver.mipdata_->presolvedModel
                .col_cost_[static_cast<size_t>(used - optimum.x.begin())] -= 1000.0;
        }
        if (c.bound == Bound::kNone) {
            mipsolver.mipdata_->upper_bound = kHighsInf;
        } else if (c.bound == Bound::kMember) {
            // `push`'s own filter lets this one by on rounding.
            mipsolver.mipdata_->upper_bound =
                highs_objective(mipsolver.model_->col_cost_, optimum.x).value;
        }
        bare.owner->resume();
        std::vector<heuristics::SolutionQueue::Entry> queued;
        bare.owner->queue().take(queued);
        CHECK(queued.size() == c.queued);
        if (!queued.empty()) {
            CHECK(queued.front().source == kSolutionSourceFPR);
        }
        // Carried either way, with no stale incumbent beside it: a twin.
        std::vector<SolutionPool::EntryRef> members;
        bare.owner->pool()->entry_refs(members);
        REQUIRE(members.size() == 1);
        CHECK(members.front().source == kSolutionSourceFPR);
    }
}

namespace {

// The tag `x` is in the pool (or the sink's) under, or `kSolutionSourceNone`.
template <typename Members>
int member_tag(Members& pool, const std::vector<double>& x) {
    std::vector<SolutionPool::EntryRef> members;
    pool.entry_refs(members);
    const auto it = std::ranges::find_if(
        members, [&](const SolutionPool::EntryRef& m) { return *m.solution == x; });
    return it == members.end() ? kSolutionSourceNone : it->source;
}

// An integer column that `x` uses at a positive cost, by index.
size_t used_column(const HighsLp& model, const std::vector<double>& x) {
    for (size_t j = 0; j < x.size(); ++j) {
        if (model.integrality_[j] == HighsVarType::kInteger && x[j] > 0.5 &&
            model.col_cost_[j] > 0.0) {
            return j;
        }
    }
    FAIL("no integer column with a positive cost is used");
    return 0;
}

// A cheaper point than `x`, the optimum, so one HiGHS refuses: `x` with
// `column` at zero.
std::vector<double> without_column(std::vector<double> x, size_t column) {
    x[column] = 0.0;
    return x;
}

// Stands in for a presolve that drops every row, so any point within the
// column bounds crushes.
void drop_row_bounds(HighsLp& model) {
    std::ranges::fill(model.row_lower_, -kHighsInf);
    std::ranges::fill(model.row_upper_, kHighsInf);
}

bool offer_point(SolutionSink& sink, const HighsMipSolver& mipsolver,
                 const std::vector<double>& x) {
    return sink.offer(pool_objective(mipsolver, x), x, WorkerTrace{.worker = 0}, 0).accepted;
}

}  // namespace

TEST_CASE("long-lived pool: an incumbent whose carried copy is gone is fed as HiGHS's own",
          "[long-lived]") {
    const char* inst = "egout.mps";
    const Optimum optimum = solve_for_optimum(inst);
    BareOwner bare(inst, false);
    HighsMipSolverData& mipdata = *bare.mipsolver->mipdata_;
    LongLivedSink sink(*bare.mipsolver, *bare.owner, kSolutionSourceFJ);
    REQUIRE(offer_point(sink, *bare.mipsolver, optimum.x));
    bare.owner->drain();
    REQUIRE(mipdata.incumbent == optimum.x);
    REQUIRE(member_tag(*bare.owner->pool(), optimum.x) == kSolutionSourceFJ);
    bare.owner->stop();
    bare.owner->carry_pool();
    SECTION("resume: the crush dropped it") {
        mipdata.presolvedModel.col_lower_[0] = optimum.x[0] + 1.0;
        bare.owner->resume();
    }
    // Such a restart runs no `resume`: the pool is swapped at the next use.
    SECTION("sync_epoch: the restart ends the solve") {
        ++mipdata.numRestarts;
    }
    REQUIRE(member_tag(*bare.owner->pool(), optimum.x) == kSolutionSourceHeuristic);
    REQUIRE(bare.owner->pool()->size() == 1);
}

TEST_CASE("long-lived pool: a carried member made the incumbent's twin keeps its own tag",
          "[long-lived]") {
    const char* inst = "egout.mps";
    const Optimum optimum = solve_for_optimum(inst);
    BareOwner bare(inst, false);
    HighsMipSolver& mipsolver = *bare.mipsolver;
    require_option(bare.highs, "mip_heuristic_long_lived", true);
    require_option(bare.highs, "mip_heuristic_long_lived_threads", 1);
    slots_at_any_size(bare.highs);
    const size_t column = used_column(*mipsolver.model_, optimum.x);
    const std::vector<double> refused = without_column(optimum.x, column);
    LongLivedSink fj(mipsolver, *bare.owner, kSolutionSourceFJ);
    LongLivedSink local_mip(mipsolver, *bare.owner, kSolutionSourceLocalMIP);
    REQUIRE(offer_point(fj, mipsolver, refused));
    REQUIRE(offer_point(local_mip, mipsolver, optimum.x));
    bare.owner->drain();
    REQUIRE(mipsolver.mipdata_->incumbent == optimum.x);
    bare.owner->stop();
    bare.owner->carry_pool();

    // Stands in for a presolve that fixes the column they differ in, and
    // makes both points cheaper.
    HighsLp& model = mipsolver.mipdata_->presolvedModel;
    drop_row_bounds(model);
    model.integrality_[column] = HighsVarType::kContinuous;
    model.col_cost_[column] = 0.0;
    const auto shared = std::ranges::find_if(refused, [](double v) { return v >= 1.0; });
    REQUIRE(shared != refused.end());
    model.col_cost_[static_cast<size_t>(shared - refused.begin())] -= 1000.0;
    bare.owner->resume();

    REQUIRE(member_tag(*bare.owner->pool(), refused) == kSolutionSourceFJ);
    REQUIRE(member_tag(*bare.owner->pool(), optimum.x) == kSolutionSourceNone);
    std::vector<heuristics::SolutionQueue::Entry> queued;
    bare.owner->queue().take(queued);
    const auto it = std::ranges::find(queued, refused, &heuristics::SolutionQueue::Entry::x);
    REQUIRE(it != queued.end());
    REQUIRE(it->source == kSolutionSourceFJ);
}

// After a restart HiGHS may hold a point it refused as its incumbent, without
// a bound.  The chain's pool starts from it under the generic tag.
TEST_CASE("long-lived pool: seed copies the chain's generic copy, a carried finder's copy stays",
          "[long-lived]") {
    const char* inst = "egout.mps";
    const Optimum optimum = solve_for_optimum(inst);
    BareOwner bare(inst, false);
    HighsMipSolver& mipsolver = *bare.mipsolver;
    const std::vector<double> refused =
        without_column(optimum.x, used_column(*mipsolver.model_, optimum.x));
    LongLivedSink fj(mipsolver, *bare.owner, kSolutionSourceFJ);
    REQUIRE(offer_point(fj, mipsolver, refused));
    bare.owner->drain();
    REQUIRE(mipsolver.mipdata_->incumbent.empty());
    bare.owner->stop();
    bare.owner->carry_pool();
    mipsolver.mipdata_->incumbent = refused;
    int expected = kSolutionSourceNone;
    SECTION("the crush dropped the finder's copy") {
        expected = kSolutionSourceHeuristic;
    }
    SECTION("the finder's copy was carried") {
        drop_row_bounds(mipsolver.mipdata_->presolvedModel);
        expected = kSolutionSourceFJ;
    }
    bare.owner->resume();
    IncumbentSink chain(mipsolver, kSolutionSourceFPR);
    REQUIRE(member_tag(chain, refused) == kSolutionSourceHeuristic);
    bare.owner->seed(chain);
    REQUIRE(mipsolver.mipdata_->upper_bound == kHighsInf);
    REQUIRE(member_tag(*bare.owner->pool(), refused) == expected);
}

namespace {

// Scylla alone, at an effort small enough that the chain's dispatch of it is
// short, with `threads` slots, which are then all pumps (#414).
void pump_slots_on(Highs& h, int threads) {
    slots_on(h, threads);
    select_heuristics(h, "scylla");
    enable_scylla(h, 0.05);
}

std::vector<std::string> pump_setup_lines(const std::vector<std::string>& lines) {
    std::vector<std::string> out;
    for (const std::string& line : lines) {
        if (line.contains("[LongLivedPump] ") && !field(line, "pdlps").empty()) {
            out.push_back(line);
        }
    }
    return out;
}

}  // namespace

TEST_CASE("long-lived pump: the slots run to the time limit and stop on it", "[long-lived]") {
    // Two pumps: each steps on an LP copy of its own in a CPU PDLP build.
    const OwnerSolve solve = solve_with_owner("issue-3166.mps", [](Highs& h) {
        pump_slots_on(h, 2);
        require_option(h, "time_limit", 3.0);
    });
    REQUIRE(solve.run_status == HighsStatus::kWarning);
    REQUIRE(solve.status == HighsModelStatus::kTimeLimit);
    REQUIRE_FALSE(log_contains(solve.lines, "no Scylla slot runs beside the GPU race"));

    const auto slots = slot_lines(solve.lines);
    REQUIRE(slots.size() == 2);
    REQUIRE(count_field(slots, "name", "scylla") == 2);
    REQUIRE(count_field(slots, "stopped_by", "deadline") == 2);
    for (const std::string& slot : slots) {
        REQUIRE_FALSE(field(slot, "join_ms").empty());
    }

    // The poll bound: a stop waits out one PDLP solve, capped at half an
    // attempt's effort.
    const auto setups = pump_setup_lines(solve.lines);
    REQUIRE(setups.size() == 1);
    REQUIRE(field(setups.front(), "slots") == "2");
#ifdef MIP_HEURISTICS_HAS_GPU_FJ
    CHECK(field(setups.front(), "pdlps") == "1");
#else
    CHECK(field(setups.front(), "pdlps") == "2");
#endif
    Highs options;
    options.setOptionValue("output_flag", false);
    pump_slots_on(options, 2);
    const size_t nnz = std::stoull(field(setups.front(), "nnz"));
    const auto specs = heuristics::long_lived_slot_specs(options.getOptions(), nnz);
    REQUIRE(specs.size() == 2);
    CHECK(std::stoll(field(setups.front(), "pdlp_iter_cap")) ==
          scylla::until_stopped_pdlp_iter_cap(specs.front().budget.attempt_cap, nnz));
}

// The owner sizes a pump's attempt from its LP, aux columns and rows
// included: flugpl has general integers.
TEST_CASE("long-lived pump: the aux LP's nonzeros size the attempt", "[long-lived]") {
    const OwnerSolve solve = solve_with_owner("flugpl.mps", [](Highs& h) {
        pump_slots_on(h, 1);
        enable_scylla(h, 1e-3);
        require_option(h, "mip_heuristic_scylla_cuopt_pump", true);
    });
    REQUIRE(solve.run_status == HighsStatus::kOk);
    const auto setups = pump_setup_lines(solve.lines);
    REQUIRE_FALSE(setups.empty());
    const size_t nnz = std::stoull(field(setups.front(), "nnz"));
    const size_t nnz_lp = std::stoull(field(setups.front(), "nnz_lp"));
    CHECK(nnz_lp > nnz);
    CHECK(std::stoull(field(setups.front(), "attempt_cap")) ==
          2 * static_cast<size_t>(kMinPdlpIterCap) * nnz_lp);
}

TEST_CASE("long-lived pump: a restart rebuilds the setup over the new model", "[long-lived]") {
    const OwnerSolve solve = solve_with_owner("lseu.mps", [](Highs& h) { pump_slots_on(h, 1); });
    REQUIRE(solve.run_status == HighsStatus::kOk);
    REQUIRE(solve.status == HighsModelStatus::kOptimal);
    REQUIRE(solve.objective == Catch::Approx(1120.0));
    const auto resumes = static_cast<size_t>(std::ranges::count_if(
        solve.lines, [](const std::string& l) { return l.contains("Model after restart has "); }));
    const auto slots = slot_lines(solve.lines);
    REQUIRE(slots.size() == resumes + 1);
    REQUIRE(count_field(slots, "name", "scylla") == slots.size());
    // A setup per phase, each in its own epoch.
    const auto setups = pump_setup_lines(solve.lines);
    REQUIRE(setups.size() == resumes + 1);
    for (size_t i = 0; i < setups.size(); ++i) {
        REQUIRE(field(setups[i], "epoch") == std::to_string(i));
    }
    if (resumes == 0) {
        SKIP("no restart the solve went on after: nothing was rebuilt");
    }
}

// The pump's cut is taken from the owner's pool, which the drain feeds: a
// solution B&B found moves it (#338 scope 3).  On this thread throughout, as
// the stop and the incumbent both come from `restart_now`, so there is no
// clock in it.
TEST_CASE("long-lived pump: a B&B incumbent moves the cut at the next drain",
          "[long-lived][scylla][cut]") {
    const char* inst = "bell5.mps";
    const Optimum optimum = solve_for_optimum(inst);
    BareOwner bare(inst, false);
    HighsMipSolver& mipsolver = *bare.mipsolver;
    require_option(bare.highs, "mip_heuristic_scylla_objective_cut", true);
    CscMatrix csc;
    const ProblemView problem = make_problem(mipsolver, csc);
    std::atomic<bool> stop{false};
    ExecutionContext exec = make_exec(mipsolver);
    exec.stop = &stop;
    exec.deadline.stop = &stop;
    exec.terminator = {};
    constexpr size_t kAttemptCap = size_t{1} << 14;
    const auto setup = scylla::build_setup(
        mipsolver, problem, exec, scylla::until_stopped_pdlp_iter_cap(kAttemptCap, problem.nnz), 1);
    REQUIRE(setup.has_value());
    const ContestedPdlp& pdlp = *setup->pdlps.front();
    REQUIRE(pdlp.has_objective_cut());

    const double cost = optimum.objective - problem.offset;
    const double level = cost - std::max(std::abs(pump::cuopt::kCutRelativeMargin * cost),
                                         pump::cuopt::kCutAbsoluteMargin);
    const auto at_level = [&](double v) { return v == Catch::Approx(level).epsilon(1e-9); };
    int calls = 0;
    size_t moves_before = 0;
    bool level_before = false;
    exec.restart_now = [&] {
        ++calls;
        if (calls == 2) {
            moves_before = pdlp.cut_moves().size();
            level_before = std::ranges::any_of(pdlp.cut_moves(), at_level);
            mipsolver.mipdata_->trySolution(optimum.x, kSolutionSourceBranching);
            bare.owner->drain();
        }
        if (calls == 4) {
            stop.store(true);
        }
        return false;
    };
    LongLivedSink sink(mipsolver, *bare.owner, kSolutionSourceScylla);
    static_cast<void>(scylla::run_until_stopped(*setup, problem,
                                                make_until_stopped_budget(kAttemptCap, 0), exec,
                                                /*worker=*/0, RestartSource{}, sink));
    REQUIRE(calls >= 2);
    CHECK_FALSE(level_before);
    CHECK(pdlp.cut_moves().size() > moves_before);
    CHECK(std::ranges::any_of(pdlp.cut_moves(), at_level));
    CHECK(sink.best_objective() == Catch::Approx(optimum.objective));
}

// Only pumps asked for and their setup is not built (here a model with no
// nonzero): no slot runs, and the next phase's view must still be its own.
TEST_CASE("long-lived pump: a setup that fails leaves no view behind", "[long-lived]") {
    BareOwner bare("egout.mps", false);
    require_option(bare.highs, "mip_heuristic_long_lived", true);
    select_heuristics(bare.highs, "scylla");
    enable_scylla(bare.highs, 0.05);
    require_option(bare.highs, "mip_heuristic_long_lived_threads", 1);
    slots_at_any_size(bare.highs);
    const auto specs = heuristics::long_lived_slot_specs(bare.highs.getOptions(),
                                                         bare.mipsolver->mipdata_->ARindex_.size());
    REQUIRE(specs.size() == 1);
    // An LP copy of a matrix without a nonzero is not built.
    HighsMipSolverData& mipdata = *bare.mipsolver->mipdata_;
    const auto start = mipdata.ARstart_;
    const auto index = std::exchange(mipdata.ARindex_, {});
    const auto value = std::exchange(mipdata.ARvalue_, {});
    std::ranges::fill(mipdata.ARstart_, 0);
    REQUIRE_FALSE(bare.owner->start_slots(specs));
    REQUIRE(bare.owner->view_built());
    bare.owner->stop();
    bare.owner->charge_slots(heuristics::SlotStop::kRestart);
    CHECK_FALSE(bare.owner->view_built());

    mipdata.ARstart_ = start;
    mipdata.ARindex_ = index;
    mipdata.ARvalue_ = value;
    bare.owner->resume();
    REQUIRE(bare.owner->start_slots(specs));
    bare.owner->stop();
    bare.owner->charge_slots(heuristics::SlotStop::kEnd);
}

#ifdef __linux__
// A pump's `Highs::run` would start a scheduler of its own per slot thread;
// the owner starts a one-thread one instead.  Counted from the MIP interrupt
// callback, on the solving thread, against the count when the pump's setup
// is logged: by then the chain's Scylla has run the device's PDLP, so in a
// CUDA build the driver's threads are in the baseline.
TEST_CASE("long-lived pump: a slot starts no scheduler workers", "[long-lived]") {
    const auto tasks = [] {
        size_t n = 0;
        for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
            n += entry.is_directory() ? 1 : 0;
        }
        return n;
    };
    constexpr int kThreads = 4;
    const ScopedThreadPin pin;
    size_t most = 0;
    size_t base = 0;
    std::atomic<bool> started{false};
    std::function<void(int, const std::string&)> on_callback = [&](int callback_type,
                                                                   const std::string& message) {
        // Only while the pump runs: the callback fires before it, too.
        if (callback_type == kCallbackMipInterrupt && started.load()) {
            most = std::max(most, tasks());
        } else if (callback_type == kCallbackLogging && message.contains("[LongLivedPump] ") &&
                   !started.load()) {
            base = tasks();
            started.store(true);
        }
    };
    auto trampoline = [](int callback_type, const std::string& message,
                         const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/,
                         void* data) {
        (*static_cast<decltype(on_callback)*>(data))(callback_type, message);
    };
    Highs h;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    pump_slots_on(h, 1);
    require_option(h, "threads", kThreads);
    require_option(h, "time_limit", 3.0);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(trampoline), &on_callback) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackMipInterrupt) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    REQUIRE(h.readModel(instances_dir() + "/issue-3166.mps") == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    // The pump's own thread on top.  One sided: at most that, whatever else
    // has come and gone.
    REQUIRE(most > 0);
    CHECK(most <= base + 1);
}
#endif

#ifdef MIP_HEURISTICS_HAS_GPU_FJ

namespace {

// Long-lived mode with the GPU race (#340) and `threads` CPU slots beside it.
void gpu_on(Highs& h, int threads) {
    slots_on(h, threads);
    require_option(h, "mip_heuristic_fj_gpu", true);
}

}  // namespace

// With a device the defaults are the arm (#457), and a solve that sets none
// of the three races the GPU beside an FJ and a LocalMIP slot (lseu is below
// the slots' size floor, so the floor is at 0).
TEST_CASE("long-lived gpu: the defaults are the GPU arm where CUDA finds a device",
          "[gpu][long-lived][options]") {
    REQUIRE(heuristics::long_lived_gpu_default());
    Highs h;
    h.setOptionValue("output_flag", false);
    REQUIRE(long_lived_options(h) == kGpuArm);
    REQUIRE(heuristics::long_lived_gpu_requested(h.getOptions()));

    const OwnerSolve solve = solve_with_owner("lseu.mps", [](Highs& h) {
        require_option(h, "log_dev_level", 3);
        slots_at_any_size(h);
    });
    REQUIRE(solve.status == HighsModelStatus::kOptimal);
    const auto gpu = gpu_lines(solve.lines);
    REQUIRE_FALSE(gpu.empty());
    // The race's lines carry FJ's name too.
    const auto slots = slot_lines(solve.lines);
    CHECK(count_field(slots, "name", "fj") > gpu.size());
    CHECK(count_field(slots, "name", "local_mip") > 0);
}

// `[no-device]`: ctest runs the case with `CUDA_VISIBLE_DEVICES` empty
// (CMakeLists.txt), where a CUDA build keeps the CPU defaults.
TEST_CASE("long-lived gpu: without a device the defaults are the CPU ones",
          "[gpu][no-device][long-lived][options]") {
    if (heuristics::long_lived_gpu_default()) {
        SKIP("a device is visible: run it through ctest");
    }
    Highs h;
    h.setOptionValue("output_flag", false);
    REQUIRE(long_lived_options(h) == kCpuDefaults);
}

// The race starts right after setup, before the presolve chain, and runs
// to the time limit, which stops it and joins it within a few replays
// (`kGridPollInterval`, `GridClimber::request_stop`).  The chain's FJ runs
// on the CPU meanwhile: one GPU owner.  The span is the mechanism here, not
// a `gpu_steps` differential across two time limits (CLAUDE.md, Testing).
TEST_CASE("long-lived gpu: the race spans the solve and the time limit stops it",
          "[gpu][long-lived]") {
    const OwnerSolve solve = solve_with_owner("issue-3166.mps", [](Highs& h) {
        gpu_on(h, 0);
        require_option(h, "mip_heuristic_fpr_effort", 0.0);
        require_option(h, "mip_heuristic_local_mip_effort", 0.0);
        require_option(h, "time_limit", 3.0);
    });
    REQUIRE(solve.run_status == HighsStatus::kWarning);
    REQUIRE(solve.status == HighsModelStatus::kTimeLimit);
    REQUIRE_FALSE(log_contains(solve.lines, "FeasibilityJump runs on the CPU only"));
    REQUIRE_FALSE(log_contains(solve.lines, "stopped mid-race"));

    // No CPU slot: every long-lived line is the race's.
    const auto lines = gpu_lines(solve.lines);
    REQUIRE(lines.size() == slot_lines(solve.lines).size());
    REQUIRE_FALSE(lines.empty());
    const std::string& last = lines.back();
    REQUIRE(field(last, "stopped_by") == "deadline");
    // A context still pending at the limit (devices shared under `ctest
    // -j`) took no step; one that came up did.
    if (field(last, "gpu_context") == "pending") {
        REQUIRE(field(last, "gpu_steps") == "0");
    } else {
        REQUIRE(std::stoull(field(last, "gpu_steps")) > 0);
    }
    // The join's latency is reported, not asserted against the clock: the
    // device side's bound is the grid climber's stop test's (CLAUDE.md,
    // Testing).
    REQUIRE_FALSE(field(last, "join_ms").empty());

    const auto chain = std::ranges::find_if(solve.lines, [](const std::string& l) {
        return l.contains("[Heur] name=fj phase=presolve ");
    });
    REQUIRE(chain != solve.lines.end());
    REQUIRE(field(*chain, "gpu_steps").empty());
    REQUIRE(std::stod(field(lines.front(), "start_s")) <= std::stod(field(*chain, "start_s")));
    // One-sided: whether the climbers beat the chain's finds in the time
    // left is not the mechanism; that an accepted find is submitted is.
    if (field(last, "found") == "1") {
        REQUIRE(solve.submitted > 0);
    }
}

// The race beside two slots, at the dev level that logs their finds: each
// producer logs from its own thread while B&B logs on the solving thread,
// so a log callback is called concurrently and must lock (#459: a test
// callback that did not is the likely cause of a hung solve).  The time
// limit stops every producer, in the race's launch when its context came
// up.
TEST_CASE("long-lived gpu: a solve with the race and two slots logging stops at the time limit",
          "[gpu][long-lived]") {
    const OwnerSolve solve = solve_with_owner("issue-3166.mps", [](Highs& h) {
        gpu_on(h, 2);
        // The chain cut to FJ's short dispatch, so it ends well inside the
        // limit and the slots (two FJ) start.
        require_option(h, "mip_heuristic_fpr_effort", 0.0);
        require_option(h, "mip_heuristic_local_mip_effort", 0.0);
        require_option(h, "time_limit", 3.0);
    });
    REQUIRE(solve.run_status == HighsStatus::kWarning);
    REQUIRE(solve.status == HighsModelStatus::kTimeLimit);
    REQUIRE_FALSE(log_contains(solve.lines, "stopped mid-race"));

    const auto gpu = gpu_lines(solve.lines);
    REQUIRE_FALSE(gpu.empty());
    const std::string& last = gpu.back();
    REQUIRE(field(last, "stopped_by") == "deadline");
    if (field(last, "gpu_context") == "pending") {
        REQUIRE(field(last, "gpu_steps") == "0");
    } else {
        REQUIRE(std::stoull(field(last, "gpu_steps")) > 0);
    }
    // One phase, as in the CPU sibling: two slots, then the race, all
    // stopped by the limit.
    const auto slots = slot_lines(solve.lines);
    REQUIRE(slots.size() == 3);
    for (const auto& s : slots) {
        REQUIRE(field(s, "stopped_by") == "deadline");
    }
    // One-sided: a producer's accepted find is logged on its own thread.
    if (std::ranges::any_of(slots, [](const std::string& l) { return field(l, "found") == "1"; })) {
        REQUIRE(solve.lines_off_solving_thread > 0);
    }
}

// The owner starts before the presolve-only exit, so a race there would
// span the chain alone: there is none (#423).  With a device the option is
// on by default, so the run names nothing and is not warned about (#457);
// "Options: fj_gpu's default follows the device and warns where no GPU race can run"
// pins the warning where it is off.
TEST_CASE("long-lived gpu: a presolve-only run has no race", "[gpu][long-lived]") {
    const OwnerSolve solve = solve_with_owner("lseu.mps", [](Highs& h) {
        gpu_on(h, 0);
        require_option(h, "mip_heuristic_presolve_only", true);
    });
    REQUIRE(solve.status == HighsModelStatus::kSolutionLimit);
    REQUIRE(gpu_lines(solve.lines).empty());
    REQUIRE(heuristics::long_lived_gpu_default());
    REQUIRE_FALSE(log_contains(solve.lines, "FeasibilityJump runs on the CPU only"));
}

// Each restart pauses the race (one line) and, when the solve goes on,
// starts it again over the new model, beside the CPU slots.
TEST_CASE("long-lived gpu: a restart pauses the race and it resumes in the new space",
          "[gpu][long-lived]") {
    const OwnerSolve solve = solve_with_owner("lseu.mps", [](Highs& h) { gpu_on(h, 1); });
    REQUIRE(solve.run_status == HighsStatus::kOk);
    REQUIRE(solve.status == HighsModelStatus::kOptimal);
    REQUIRE(solve.objective == Catch::Approx(1120.0));
    REQUIRE_FALSE(log_contains(solve.lines, "FeasibilityJump runs on the CPU only"));
    REQUIRE_FALSE(log_contains(solve.lines, "stopped mid-race"));

    const auto restarts =
        static_cast<size_t>(std::ranges::count_if(solve.lines, [](const std::string& l) {
            return l.contains(" inactive integer columns, restarting") ||
                   l.contains("Restarting search from the root node");
        }));
    REQUIRE(restarts >= 1);
    const auto setups = static_cast<size_t>(std::ranges::count_if(
        solve.lines, [](const std::string& l) { return l.contains("Model after restart has "); }));
    REQUIRE((setups == restarts || setups + 1 == restarts));
    // A slot's line and the race's, last, per phase.
    const auto slots = slot_lines(solve.lines);
    REQUIRE(slots.size() == 2 * (setups + 1));
    for (size_t i = 0; i < slots.size(); i += 2) {
        REQUIRE(field(slots[i], "name") == "fj");
        const std::string& gpu = slots[i + 1];
        REQUIRE(field(slots[i], "gpu_steps").empty());
        REQUIRE(field(gpu, "name") == "fj");
        // A phase too short for the context says so, and took no step.
        REQUIRE_FALSE(field(gpu, "gpu_steps").empty());
        REQUIRE_FALSE(field(gpu, "weights_applied").empty());
        // Nothing is published before a launch, so nothing is applied.
        if (field(gpu, "gpu_context") == "pending") {
            REQUIRE(field(gpu, "gpu_steps") == "0");
            REQUIRE(field(gpu, "weights_applied") == "0");
        }
        const std::string why = field(gpu, "stopped_by");
        if (i < 2 * restarts) {
            REQUIRE((why == "restart" || why == "done"));
        } else {
            REQUIRE(why != "restart");
        }
    }
    if (setups == 0) {
        SKIP("the only restart's presolve finished the solve: no resume to observe");
    }
}

// A restart's stop, and the end's, halts the launch in flight part way
// through a replay, #320's bound on a join (`GridClimber::request_stop`).
// On a row no point satisfies, a race below `minima_for_exit` steps takes
// whole replays unless the device was halted, so a step count off the replay
// length is a halted launch; past its first two replays, all `launch` itself
// enqueues, the stop came while the race polled it.  No clock decides it:
// the sleep only lets a launch start, and a phase stopped anywhere else is
// tried again, longer.  The hooks are HiGHS's own, at the restart and the end.
TEST_CASE("long-lived gpu: a restart's stop halts the launch in flight, and so does the end's",
          "[gpu][long-lived]") {
    fj::warm_gpu();
    fj::wait_gpu_warmup();
    BareOwner bare("lseu.mps", false);
    HighsMipSolver& mipsolver = *bare.mipsolver;
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    REQUIRE(mipsolver.model_ == &mipdata.presolvedModel);
    // Every column of lseu is binary: no point reaches this activity.
    double unreachable = 1.0;
    for (HighsInt k = mipdata.ARstart_[0]; k < mipdata.ARstart_[1]; ++k) {
        unreachable += std::abs(mipdata.ARvalue_[k]);
    }
    mipdata.presolvedModel.row_lower_[0] = unreachable;
    mipdata.presolvedModel.row_upper_[0] = unreachable;

    std::vector<std::string> lines;
    auto log_cb = [](int callback_type, const std::string& message,
                     const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/, void* data) {
        if (callback_type == kCallbackLogging) {
            static_cast<std::vector<std::string>*>(data)->push_back(message);
        }
    };
    Highs& h = bare.highs;
    h.setOptionValue("output_flag", true);
    h.setOptionValue("log_to_console", false);
    REQUIRE(h.setCallback(HighsCallbackFunctionType(log_cb), &lines) == HighsStatus::kOk);
    REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
    gpu_on(h, 0);

    // The race's own: `race_on_gpu` leaves both at their defaults.
    const gpu_fj::GridClimber::Options options;
    const auto per = static_cast<std::uint64_t>(options.steps_per_replay);
    const auto exits = static_cast<std::uint64_t>(options.minima_for_exit);
    mipsolver.long_lived_ = bare.owner.get();
    for (const auto& [stop, reason] : {std::pair{&heuristics::restart_long_lived, "restart"},
                                       std::pair{&heuristics::stop_long_lived, "end"}}) {
        INFO(reason);
        bool halted = false;
        for (int i = 1; i <= 100 && !halted; ++i) {
            lines.clear();
            bare.owner->start_gpu();
            // The race finds nothing, so it logs nothing: `lines` is this
            // thread's alone.
            std::this_thread::sleep_for(std::chrono::milliseconds(5 * i));
            stop(mipsolver);
            REQUIRE_FALSE(bare.owner->gpu_failed());
            const auto gpu = gpu_lines(lines);
            REQUIRE(gpu.size() == 1);
            REQUIRE(field(gpu[0], "stopped_by") == reason);
            const std::uint64_t steps = std::stoull(field(gpu[0], "gpu_steps"));
            halted = steps < exits && steps % per != 0 &&
                     steps % (fj::kGridLaunchReplays * per) > 2 * per;
            bare.owner->resume();
        }
        REQUIRE(halted);
    }
    mipsolver.long_lived_ = nullptr;
}

// The pump slot's device (#429): left out on the options alone, so the deal
// stays the same across restarts, and Scylla is back as soon as no race is
// requested.
TEST_CASE("long-lived gpu: the race leaves the pump slot out of the deal", "[gpu][long-lived]") {
    struct Case {
        const char* option;
        bool value;
        bool withheld;
    };
    for (const Case c :
         {Case{.option = "mip_heuristic_fj_gpu", .value = true, .withheld = true},
          Case{.option = "mip_heuristic_fj_gpu", .value = false, .withheld = false},
          Case{.option = "mip_heuristic_run_feasibility_jump", .value = false, .withheld = false},
          Case{.option = "mip_heuristic_presolve_only", .value = true, .withheld = false}}) {
        INFO(c.option << " = " << c.value);
        Highs h;
        h.setOptionValue("output_flag", false);
        enable_scylla(h);
        require_option(h, "mip_heuristic_long_lived", true);
        require_option(h, "mip_heuristic_long_lived_threads", 6);
        require_option(h, "mip_heuristic_fj_gpu", true);
        slots_at_any_size(h);
        require_option(h, c.option, c.value);
        CHECK(heuristics::long_lived_pump_withheld(h.getOptions()) == c.withheld);
        const auto specs = heuristics::long_lived_slot_specs(h.getOptions(), 100);
        REQUIRE(specs.size() == 6);
        CHECK(std::ranges::any_of(specs, [](const heuristics::LongLivedSlotSpec& spec) {
                  return spec.run == nullptr;
              }) == !c.withheld);
    }
    // Long-lived mode off, or FJ's effort at zero, leaves no race either.
    Highs h;
    h.setOptionValue("output_flag", false);
    enable_scylla(h);
    require_option(h, "mip_heuristic_long_lived", false);
    require_option(h, "mip_heuristic_fj_gpu", true);
    CHECK_FALSE(heuristics::long_lived_gpu_requested(h.getOptions()));
    require_option(h, "mip_heuristic_long_lived", true);
    CHECK(heuristics::long_lived_gpu_requested(h.getOptions()));
    require_option(h, "mip_heuristic_fj_effort", 0.0);
    CHECK_FALSE(heuristics::long_lived_pump_withheld(h.getOptions()));
}

TEST_CASE("long-lived gpu: a solve with the race runs no pump slot and says so once",
          "[gpu][long-lived]") {
    const OwnerSolve solve = solve_with_owner("lseu.mps", [](Highs& h) {
        gpu_on(h, 3);
        enable_scylla(h, 0.05);
    });
    REQUIRE(solve.run_status == HighsStatus::kOk);
    REQUIRE(solve.objective == Catch::Approx(1120.0));
    REQUIRE_FALSE(gpu_lines(solve.lines).empty());
    REQUIRE(count_field(slot_lines(solve.lines), "name", "scylla") == 0);
    REQUIRE(pump_setup_lines(solve.lines).empty());
    CHECK(std::ranges::count_if(solve.lines, [](const std::string& l) {
              return l.contains("no Scylla slot runs beside the GPU race");
          }) == 1);
    // The chain's Scylla is untouched.
    CHECK(log_contains(solve.lines, "[Heur] name=scylla phase=presolve "));
    if (!log_contains(solve.lines, "Model after restart has ")) {
        SKIP("no restart the solve went on after: nothing to warn about twice");
    }
}

// A device that failed in one phase is no producer in the next: a run whose
// race cannot start restarts from no pool (#362's review).  `[no-device]`:
// ctest runs the case with `CUDA_VISIBLE_DEVICES` empty (CMakeLists.txt).
TEST_CASE("long-lived gpu: a failed race is no producer when the pool resumes",
          "[gpu][no-device][long-lived]") {
    fj::warm_gpu();
    fj::wait_gpu_warmup();
    std::string reason;
    if (fj::gpu_context(reason) != fj::GpuContext::kFailed) {
        SKIP("a device is visible: run it through ctest");
    }
    const char* inst = "bell5.mps";
    const Optimum optimum = solve_for_optimum(inst);
    BareOwner bare(inst, false);
    HighsMipSolver& mipsolver = *bare.mipsolver;
    require_option(bare.highs, "mip_heuristic_long_lived", true);
    require_option(bare.highs, "mip_heuristic_fj_gpu", true);
    for (int i = 0; i < 100 && !bare.owner->gpu_failed(); ++i) {
        bare.owner->start_gpu();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        bare.owner->stop();
        bare.owner->charge_slots(heuristics::SlotStop::kRestart);
        bare.owner->resume();
    }
    REQUIRE(bare.owner->gpu_failed());

    // As "resume queues a member only when the new space made it better",
    // whose cheaper member at K = 2 is queued: no CPU slot here, so the
    // failed device is the only producer asked for.
    {
        IncumbentSink chain(mipsolver, kSolutionSourceFPR);
        REQUIRE(
            chain
                .offer(pool_objective(mipsolver, optimum.x), optimum.x, WorkerTrace{.worker = 0}, 0)
                .accepted);
        bare.owner->seed(chain);
    }
    bare.owner->stop();
    bare.owner->carry_pool();
    const auto used = std::ranges::find_if(optimum.x, [](double v) { return v >= 1.0; });
    REQUIRE(used != optimum.x.end());
    mipsolver.mipdata_->presolvedModel.col_cost_[static_cast<size_t>(used - optimum.x.begin())] -=
        1000.0;
    mipsolver.mipdata_->upper_bound = kHighsInf;
    bare.owner->resume();
    std::vector<heuristics::SolutionQueue::Entry> queued;
    bare.owner->queue().take(queued);
    CHECK(queued.empty());
}

#endif  // MIP_HEURISTICS_HAS_GPU_FJ
