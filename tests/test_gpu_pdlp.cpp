// A device failure in cuPDLP-C ends the solve with an error and leaves the
// process alive (#430, Patch F in third_party/highs_patch/apply_patch.cmake).
// The failures are injected: this binary defines `cudaMalloc`,
// `cudaMemcpyAsync`, `cusparseCreate` and `cusparseDestroy`, which
// interpose on libcudart's and libcusparse's for the cuPDLP-C library too, so
// no test depends on how much device memory the machine has free.  Compiled
// only in a `MIP_HEURISTICS_CUDA` tree.

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
#include "Highs.h"
#include "test_common.h"
#include "test_paths.h"

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

constexpr int kCudaOutOfMemory = 2;  // `cudaErrorMemoryAllocation`

// A cuPDLP-C solve on this thread is between its `cusparseCreate` and its
// `cusparseDestroy`.  The GPU race makes neither call, so a fault armed for
// PDLP leaves it alone.
thread_local bool in_pdlp = false;

// The 1-based ordinal, within PDLP, of the call to fail; 0 arms nothing.
// `kEvery` fails them all.
constexpr std::int64_t kEvery = -1;
std::atomic<std::int64_t> fail_malloc_at{0};
std::atomic<std::int64_t> fail_copy_at{0};
std::atomic<std::int64_t> mallocs{0};
std::atomic<std::int64_t> copies{0};
std::atomic<std::int64_t> faults{0};

bool should_fail(std::atomic<std::int64_t>& calls, const std::atomic<std::int64_t>& at) {
    if (!in_pdlp) {
        return false;
    }
    const std::int64_t n = calls.fetch_add(1) + 1;
    const std::int64_t target = at.load();
    if (target != kEvery && n != target) {
        return false;
    }
    faults.fetch_add(1);
    return true;
}

// Clears every counter and arms the two faults for its lifetime.
class FaultScope {
public:
    FaultScope(std::int64_t malloc_at, std::int64_t copy_at) {
        mallocs = 0;
        copies = 0;
        faults = 0;
        fail_malloc_at = malloc_at;
        fail_copy_at = copy_at;
    }
    ~FaultScope() {
        fail_malloc_at = 0;
        fail_copy_at = 0;
    }
    FaultScope(const FaultScope&) = delete;
    FaultScope& operator=(const FaultScope&) = delete;
};

template <typename Fn>
Fn next_symbol(const char* name) {
    return reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
}

struct LpOutcome {
    HighsStatus run;
    HighsModelStatus model;
    double objective;
    bool value_valid;
    bool dual_valid;
};

LpOutcome solve_afiro() {
    Highs h;
    h.setOptionValue("output_flag", false);
    require_option(h, "solver", std::string("pdlp"));
    require_option(h, "presolve", std::string("off"));
    REQUIRE(h.readModel(instances_dir() + "/afiro.mps") == HighsStatus::kOk);
    LpOutcome out{};
    out.run = h.run();
    out.model = h.getModelStatus();
    out.objective = h.getInfo().objective_function_value;
    out.value_valid = h.getSolution().value_valid;
    out.dual_valid = h.getSolution().dual_valid;
    return out;
}

}  // namespace

// NOLINTBEGIN(readability-identifier-naming): the names are the CUDA API's.
extern "C" int cudaMalloc(void** ptr, std::size_t size) {
    static const auto real = next_symbol<int (*)(void**, std::size_t)>("cudaMalloc");
    return should_fail(mallocs, fail_malloc_at) ? kCudaOutOfMemory : real(ptr, size);
}

extern "C" int cudaMemcpyAsync(void* dst, const void* src, std::size_t size, int kind,
                               void* stream) {
    static const auto real =
        next_symbol<int (*)(void*, const void*, std::size_t, int, void*)>("cudaMemcpyAsync");
    return should_fail(copies, fail_copy_at) ? kCudaOutOfMemory
                                             : real(dst, src, size, kind, stream);
}

extern "C" int cusparseCreate(void** handle) {
    static const auto real = next_symbol<int (*)(void**)>("cusparseCreate");
    const int status = real(handle);
    in_pdlp = true;
    return status;
}

extern "C" int cusparseDestroy(void* handle) {
    static const auto real = next_symbol<int (*)(void*)>("cusparseDestroy");
    in_pdlp = false;
    return real(handle);
}
// NOLINTEND(readability-identifier-naming)

// One fault per solve, at every allocation cuPDLP-C makes: each ends in an
// error with nothing valid to read.  The unfaulted solve before and after
// says the process and the context survived all of them.
TEST_CASE("cuPDLP-C: every failed device allocation ends the solve with an error", "[gpu][pdlp]") {
    std::int64_t total = 0;
    {
        const FaultScope count(0, 0);
        const LpOutcome good = solve_afiro();
        REQUIRE(good.model == HighsModelStatus::kOptimal);
        REQUIRE(good.objective == Catch::Approx(-464.753142857).epsilon(1e-4));
        total = mallocs.load();
    }
    REQUIRE(total > 0);
    for (std::int64_t at = 1; at <= total; ++at) {
        INFO("allocation " << at << " of " << total);
        const FaultScope fault(at, 0);
        const LpOutcome out = solve_afiro();
        CHECK(faults.load() == 1);
        CHECK(out.run == HighsStatus::kError);
        CHECK(out.model == HighsModelStatus::kSolveError);
        CHECK_FALSE(out.value_valid);
        CHECK_FALSE(out.dual_valid);
    }
    const FaultScope none(0, 0);
    REQUIRE(solve_afiro().model == HighsModelStatus::kOptimal);
}

// The movement kernel's copies, which upstream answers with `exit`.
TEST_CASE("cuPDLP-C: a failed kernel copy ends the solve with an error", "[gpu][pdlp]") {
    for (const std::int64_t at : {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}}) {
        INFO("copy " << at);
        const FaultScope fault(0, at);
        const LpOutcome out = solve_afiro();
        CHECK(faults.load() == 1);
        CHECK(out.run == HighsStatus::kError);
        CHECK(out.model == HighsModelStatus::kSolveError);
        CHECK_FALSE(out.value_valid);
    }
}

// The failure scenario of #430: the chain's Scylla and the sub-MIPs' cannot
// allocate beside the race, and the MIP solve goes on to the optimum.
TEST_CASE("cuPDLP-C: a failed allocation in Scylla leaves the MIP solve alone", "[gpu][pdlp]") {
    for (const bool race : {false, true}) {
        INFO("race: " << race);
        const FaultScope fault(kEvery, 0);
        HighsModelStatus status = HighsModelStatus::kNotset;
        double objective = 0.0;
        const auto lines = solve_capturing_log(
            "lseu.mps",
            [&](Highs& h) {
                require_option(h, "mip_rel_gap", 0.0);
                require_option(h, "log_dev_level", 3);
                enable_scylla(h, 0.05);
                if (race) {
                    require_option(h, "mip_heuristic_long_lived", true);
                    require_option(h, "mip_heuristic_fj_gpu", true);
                }
            },
            [&](Highs& h) {
                status = h.getModelStatus();
                h.getInfoValue("objective_function_value", objective);
            });
        CHECK(faults.load() > 0);
        CHECK(status == HighsModelStatus::kOptimal);
        CHECK(objective == Catch::Approx(1120.0));
        CHECK(log_contains(lines, "[Heur] name=scylla phase=presolve "));
    }
}
#endif
