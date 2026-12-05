// The CUDA context's creation must not outlive the process's `main` (#289,
// #424): the runtime tears itself down at exit, and a creation still in
// flight then runs into that teardown.  A solve waits for the creation it
// started (`EarlyFj`'s destructor); a test that calls `fj::race_long_lived`
// outside a solve has the listener below.  Compiled only in a `MIP_HEURISTICS_CUDA`
// tree.

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
#include "fj_race.h"
#include "Highs.h"
#include "test_common.h"
#include "test_paths.h"

#include <algorithm>
#include <catch2/catch_test_case_info.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>
#include <stdexcept>
#include <string>

namespace {

// Waits, after every case of the binary, for a creation the case started,
// as a solve's `EarlyFj` destructor does.  A case that calls
// `fj::race_long_lived` outside `HighsMipSolver::run` (directly, or through
// a bare owner) starts the creation and nothing of the solve waits for it.  #424's case
// passed and then aborted at exit in glibc (`e != ESRCH || !robust`), read
// as the creation locking a mutex in memory the teardown had released (the
// driver makes no robust mutex), or hung there.  The creation is slowest
// under a loaded `ctest -j`.
//
// It also refuses a case outside `[gpu]` that starts the GPU FJ race (#460).
// Where CUDA finds a device the long-lived defaults are the GPU arm (#457),
// so a case that solves without pinning the CPU ones
// (`cpu_long_lived_defaults`) races on the device beside the other
// processes of a `ctest -j`, which the `[gpu]` partition's `RUN_SERIAL`
// exists to prevent.  The context's creation is what gives the race away:
// only `fj::warm_gpu` starts it, which a solve calls exactly when it
// requests the race, and PDLP's own use of the device never does.  A
// creation that was not started before the case and has ended after it
// (the wait above) is one the case started.  The context is the process's,
// so a case run after another that created it is not checked; ctest runs
// each case in a process of its own.  A listener cannot fail a case, so it
// throws: the run ends, Catch prints its summary as it unwinds (passed, if
// the case's assertions did), then this message, and exits non-zero.
class GpuWarmupJoin : public Catch::EventListenerBase {
public:
    using Catch::EventListenerBase::EventListenerBase;

    void testCaseStarting(const Catch::TestCaseInfo& /*info*/) override {
        std::string error;
        pending_before_ = fj::gpu_context(error) == fj::GpuContext::kPending;
    }

    void testCaseEnded(const Catch::TestCaseStats& stats) override {
        fj::wait_gpu_warmup();
        std::string error;
        const bool started = pending_before_ && fj::gpu_context(error) != fj::GpuContext::kPending;
        const auto& tags = stats.testInfo->tags;
        const bool gpu = std::ranges::any_of(
            tags, [](const Catch::Tag& tag) { return tag.original == Catch::StringRef("gpu"); });
        if (started && !gpu) {
            throw std::runtime_error(
                "\"" + stats.testInfo->name +
                "\" started the GPU FJ race outside [gpu]: pin the CPU "
                "long-lived defaults (cpu_long_lived_defaults) or tag it [gpu]");
        }
    }

private:
    bool pending_before_ = false;
};

}  // namespace

CATCH_REGISTER_LISTENER(GpuWarmupJoin)

// The solve's own wait, which the listener would otherwise hide: once
// `Highs::run` returns, the creation its `EarlyFj` started has ended, so
// the process may exit.  The context is the process's, so the case says
// nothing when an earlier case in the same process created it; ctest runs
// each case in a process of its own.  It catches a lost wait only while the
// creation (about 0.1-0.9 s) outlasts flugpl's solve (milliseconds); with
// the wait in, it cannot fail.
TEST_CASE("fj_race: a solve ends the CUDA context's creation before it returns", "[gpu][fj_gpu]") {
    std::string error;
    if (fj::gpu_context(error) != fj::GpuContext::kPending) {
        SKIP("an earlier case in this process created the context");
    }
    Highs highs;
    highs.setOptionValue("output_flag", false);
    REQUIRE(highs.readModel(instances_dir() + "/flugpl.mps") == HighsStatus::kOk);
    select_heuristics(highs, "fj");
    require_option(highs, "mip_heuristic_fj_gpu", true);
    require_option(highs, "mip_heuristic_long_lived", true);
    REQUIRE(highs.run() == HighsStatus::kOk);
    CHECK(fj::gpu_context(error) != fj::GpuContext::kPending);
}
#endif
