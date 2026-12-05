// A device failure in cuPDLP-C ends the solve with an error and leaves the
// process alive (#430, Patch F in third_party/highs_patch/apply_patch.cmake).
// The failures are injected: this binary defines the CUDA, cuBLAS and cuSPARSE
// calls below, which interpose on the libraries' for the cuPDLP-C library too,
// so no test depends on how much device memory the machine has free.  Compiled
// only in a `MIP_HEURISTICS_CUDA` tree.

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
#include "Highs.h"
#include "test_common.h"
#include "test_paths.h"

#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kCudaOutOfMemory = 2;  // `cudaErrorMemoryAllocation`
constexpr int kSparseFailed = 2;     // `CUSPARSE_STATUS_ALLOC_FAILED`
constexpr int kBlasFailed = 3;       // `CUBLAS_STATUS_ALLOC_FAILED`

enum Call : std::uint8_t { kMalloc, kCopyAsync, kCopy, kSpmv, kNorm, kCalls };

// A cuPDLP-C solve on this thread is between its `cusparseCreate` and its
// `cusparseDestroy`.  The GPU race makes neither call, so a fault armed for
// PDLP leaves it alone.
thread_local bool in_pdlp = false;

// The call to fail, and the 1-based ordinal of it within PDLP; 0 arms
// nothing, `kEvery` fails them all.
constexpr std::int64_t kEvery = -1;
std::array<std::atomic<std::int64_t>, kCalls> fail_at{};
std::array<std::atomic<std::int64_t>, kCalls> calls{};
// What `calls[kCopyAsync]` was at the first fault, or -1.
std::atomic<std::int64_t> copies_at_fault{-1};
std::atomic<std::int64_t> faults{0};

// Writes NaNs where the movement kernel reads its result, on every call after
// the first fault, at most this often: a loop that spins on them ends.
constexpr std::int64_t kMaxNans = 50;
std::atomic<bool> nans{false};
std::atomic<std::int64_t> nans_written{0};

bool should_fail(Call call) {
    if (!in_pdlp) {
        return false;
    }
    const std::int64_t n = calls[call].fetch_add(1) + 1;
    const std::int64_t target = fail_at[call].load();
    if (target != kEvery && n != target) {
        return false;
    }
    std::int64_t none = -1;
    copies_at_fault.compare_exchange_strong(none, calls[kCopyAsync].load());
    faults.fetch_add(1);
    return true;
}

// Whether to give the movement kernel's result as NaNs instead of copying it.
bool poison(std::size_t size) {
    return nans && in_pdlp && faults > 0 && size == 3 * sizeof(double) &&
           nans_written.fetch_add(1) < kMaxNans;
}

// Clears every counter and arms one fault for its lifetime.
class FaultScope {
public:
    FaultScope(Call call, std::int64_t at, bool with_nans = false) {
        clear();
        fail_at[call] = at;
        nans = with_nans;
    }
    ~FaultScope() { clear(); }
    FaultScope(const FaultScope&) = delete;
    FaultScope& operator=(const FaultScope&) = delete;

private:
    static void clear() {
        for (std::size_t i = 0; i < kCalls; ++i) {
            fail_at[i] = 0;
            calls[i] = 0;
        }
        copies_at_fault = -1;
        faults = 0;
        nans = false;
        nans_written = 0;
    }
};

// The race's first graph capture and a PDLP solve's first device sync, made to
// meet (#458): the capture, once begun, waits for the sync, and the sync waits
// for a capture to begin, each at most `kRendezvous`.  Without the device gate
// the sync then lands inside the capture in every run; with it the race cannot
// capture while the PDLP solves, and the sync goes on after its wait.
constexpr auto kRendezvous = std::chrono::seconds(3);
constexpr int kCudaSuccess = 0;

struct Rendezvous {
    std::mutex mtx;
    std::condition_variable cv;
    bool armed = false;
    bool capturing = false;  // the race's first capture has begun
    bool sync_taken = false;
    bool synced = false;  // that PDLP sync has returned, with `sync_status`
    int sync_status = kCudaSuccess;
};
Rendezvous meet;

// Arms the rendezvous for its lifetime.
class RendezvousScope {
public:
    RendezvousScope() { reset(true); }
    ~RendezvousScope() { reset(false); }
    RendezvousScope(const RendezvousScope&) = delete;
    RendezvousScope& operator=(const RendezvousScope&) = delete;

private:
    static void reset(bool armed) {
        const std::scoped_lock lock(meet.mtx);
        meet.armed = armed;
        meet.capturing = false;
        meet.sync_taken = false;
        meet.synced = false;
        meet.sync_status = kCudaSuccess;
    }
};

void meet_capture() {
    std::unique_lock lock(meet.mtx);
    if (!meet.armed || meet.capturing) {
        return;
    }
    meet.capturing = true;
    meet.cv.notify_all();
    meet.cv.wait_for(lock, kRendezvous, [] { return meet.synced; });
}

template <typename Sync>
int meet_sync(Sync sync) {
    std::unique_lock lock(meet.mtx);
    if (!meet.armed || meet.sync_taken) {
        lock.unlock();
        return sync();
    }
    meet.sync_taken = true;
    meet.cv.wait_for(lock, kRendezvous, [] { return meet.capturing; });
    lock.unlock();
    const int status = sync();
    lock.lock();
    meet.synced = true;
    meet.sync_status = status;
    meet.cv.notify_all();
    return status;
}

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
    // An unfaulted solve needs far fewer; a loop that ignores the fault ends.
    require_option(h, "pdlp_iteration_limit", 5000);
    REQUIRE(h.readModel(instances_dir() + "/afiro.mps") == HighsStatus::kOk);
    LpOutcome out{};
    out.run = h.run();
    out.model = h.getModelStatus();
    out.objective = h.getInfo().objective_function_value;
    out.value_valid = h.getSolution().value_valid;
    out.dual_valid = h.getSolution().dual_valid;
    return out;
}

// The calls of each kind an unfaulted solve makes.
std::array<std::int64_t, kCalls> count_calls() {
    const FaultScope count(kMalloc, 0);
    const LpOutcome good = solve_afiro();
    REQUIRE(good.model == HighsModelStatus::kOptimal);
    REQUIRE(good.objective == Catch::Approx(-464.753142857).epsilon(1e-4));
    std::array<std::int64_t, kCalls> out{};
    for (std::size_t i = 0; i < kCalls; ++i) {
        out[i] = calls[i];
    }
    return out;
}

void check_error(const LpOutcome& out) {
    CHECK(out.run == HighsStatus::kError);
    CHECK(out.model == HighsModelStatus::kSolveError);
    CHECK_FALSE(out.value_valid);
    CHECK_FALSE(out.dual_valid);
}

}  // namespace

// NOLINTBEGIN(readability-identifier-naming): the names are the CUDA API's.
extern "C" int cudaMalloc(void** ptr, std::size_t size) {
    static const auto real = next_symbol<int (*)(void**, std::size_t)>("cudaMalloc");
    return should_fail(kMalloc) ? kCudaOutOfMemory : real(ptr, size);
}

extern "C" int cudaMemcpyAsync(void* dst, const void* src, std::size_t size, int kind,
                               void* stream) {
    static const auto real =
        next_symbol<int (*)(void*, const void*, std::size_t, int, void*)>("cudaMemcpyAsync");
    return should_fail(kCopyAsync) ? kCudaOutOfMemory : real(dst, src, size, kind, stream);
}

extern "C" int cudaMemcpy(void* dst, const void* src, std::size_t size, int kind) {
    static const auto real =
        next_symbol<int (*)(void*, const void*, std::size_t, int)>("cudaMemcpy");
    if (should_fail(kCopy)) {
        return kCudaOutOfMemory;
    }
    if (poison(size)) {
        std::memset(dst, 0xFF, size);
        return 0;
    }
    return real(dst, src, size, kind);
}

extern "C" int cusparseSpMV(void* handle, int op, const void* alpha, const void* a, const void* x,
                            const void* beta, void* y, int type, int alg, void* buffer) {
    static const auto real =
        next_symbol<int (*)(void*, int, const void*, const void*, const void*, const void*, void*,
                            int, int, void*)>("cusparseSpMV");
    return should_fail(kSpmv) ? kSparseFailed
                              : real(handle, op, alpha, a, x, beta, y, type, alg, buffer);
}

extern "C" int cublasDnrm2_v2(void* handle, int n, const double* x, int incx, double* result) {
    static const auto real =
        next_symbol<int (*)(void*, int, const double*, int, double*)>("cublasDnrm2_v2");
    return should_fail(kNorm) ? kBlasFailed : real(handle, n, x, incx, result);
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

extern "C" int cudaStreamBeginCaptureToGraph(void* stream, void* graph, const void* dependencies,
                                             const void* edge_data, std::size_t num_dependencies,
                                             int mode) {
    static const auto real =
        next_symbol<int (*)(void*, void*, const void*, const void*, std::size_t, int)>(
            "cudaStreamBeginCaptureToGraph");
    const int status = real(stream, graph, dependencies, edge_data, num_dependencies, mode);
    if (!in_pdlp && status == kCudaSuccess) {
        meet_capture();
    }
    return status;
}

// Only a PDLP thread's: the race's own setup syncs the device too.
extern "C" int cudaDeviceSynchronize() {
    static const auto real = next_symbol<int (*)()>("cudaDeviceSynchronize");
    return in_pdlp ? meet_sync(real) : real();
}
// NOLINTEND(readability-identifier-naming)

// One fault per solve, at every allocation cuPDLP-C makes: each ends in an
// error with nothing valid to read.  The unfaulted solve before and after
// says the process and the context survived all of them.
TEST_CASE("cuPDLP-C: every failed device allocation ends the solve with an error", "[gpu][pdlp]") {
    const std::int64_t total = count_calls()[kMalloc];
    REQUIRE(total > 0);
    for (std::int64_t at = 1; at <= total; ++at) {
        INFO("allocation " << at << " of " << total);
        const FaultScope fault(kMalloc, at);
        const LpOutcome out = solve_afiro();
        CHECK(faults.load() == 1);
        check_error(out);
    }
    count_calls();
}

// A copy, a norm and a product that fail in the middle of the solve, where
// upstream exits, reports a wrong status or goes on; the copies of the
// movement kernel fail at its first call too.  The main loop stops at the
// fault: at most the movement kernel's three copies of that iteration follow
// it, where an unfaulted solve makes hundreds more.
TEST_CASE("cuPDLP-C: a failed call in the solve ends it with an error", "[gpu][pdlp]") {
    const std::array<std::int64_t, kCalls> totals = count_calls();
    struct Case {
        Call call;
        std::int64_t at;
    };
    std::vector<Case> cases = {{.call = kCopyAsync, .at = 1},
                               {.call = kCopyAsync, .at = 2},
                               {.call = kCopyAsync, .at = 3}};
    for (const Call call : {kCopyAsync, kCopy, kSpmv, kNorm}) {
        cases.push_back({.call = call, .at = totals[call] / 2});
    }
    for (const Case& c : cases) {
        INFO("call " << static_cast<int>(c.call) << ", ordinal " << c.at);
        const FaultScope fault(c.call, c.at);
        const LpOutcome out = solve_afiro();
        CHECK(faults.load() == 1);
        check_error(out);
        REQUIRE(copies_at_fault.load() >= 0);
        CHECK(calls[kCopyAsync].load() - copies_at_fault.load() <= 3);
    }
}

// The step loop accepts no step whose movement is a NaN, so without its stop
// it would spin: the kernel gives NaNs from the first fault on.
TEST_CASE("cuPDLP-C: a failed call does not spin the step loop", "[gpu][pdlp]") {
    const std::int64_t at = count_calls()[kSpmv] / 2;
    const FaultScope fault(kSpmv, at, /*with_nans=*/true);
    const LpOutcome out = solve_afiro();
    CHECK(faults.load() == 1);
    check_error(out);
    CHECK(nans_written.load() <= 1);
}

// The failure scenario of #430 with no race: the chain's Scylla cannot
// allocate, and the MIP solve goes on to the optimum.  No sub-MIP runs a
// heuristic, so the fault is the chain's.
TEST_CASE("cuPDLP-C: a failed allocation in Scylla leaves the MIP solve alone", "[gpu][pdlp]") {
    const FaultScope fault(kMalloc, kEvery);
    HighsModelStatus status = HighsModelStatus::kNotset;
    double objective = 0.0;
    const auto lines = solve_capturing_log(
        "lseu.mps",
        [&](Highs& h) {
            require_option(h, "mip_rel_gap", 0.0);
            require_option(h, "log_dev_level", 3);
            require_option(h, "mip_heuristic_skip_submip_chain", true);
            cpu_long_lived_defaults(h);
            enable_scylla(h, 0.05);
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

// The same beside the race (#340): the chain's Scylla fails, and the race runs
// on to the time limit.
TEST_CASE("cuPDLP-C: a failed allocation in Scylla leaves the GPU race alone", "[gpu][pdlp]") {
    const FaultScope fault(kMalloc, kEvery);
    const auto lines = solve_capturing_log(
        "issue-3166.mps",
        [](Highs& h) {
            require_option(h, "random_seed", 0);
            require_option(h, "log_dev_level", 3);
            require_option(h, "time_limit", 3.0);
            require_option(h, "mip_heuristic_long_lived", true);
            require_option(h, "mip_heuristic_long_lived_threads", 0);
            require_option(h, "mip_heuristic_fj_gpu", true);
            require_option(h, "mip_heuristic_fpr_effort", 0.0);
            require_option(h, "mip_heuristic_local_mip_effort", 0.0);
            require_option(h, "mip_heuristic_skip_submip_chain", true);
            enable_scylla(h, 0.05);
        },
        [](Highs& h) { CHECK(h.getModelStatus() == HighsModelStatus::kTimeLimit); },
        HighsStatus::kWarning);
    CHECK(faults.load() > 0);
    CHECK(log_contains(lines, "[Heur] name=scylla phase=presolve "));
    CHECK_FALSE(log_contains(lines, "FeasibilityJump runs on the CPU only"));
    CHECK_FALSE(log_contains(lines, "stopped mid-race"));
    const auto races = gpu_lines(lines);
    REQUIRE_FALSE(races.empty());
    const std::string& last = races.back();
    CHECK(field(last, "stopped_by") == "deadline");
    // A context still pending at the limit (devices shared under `ctest
    // -j`) took no step; one that came up did.
    if (field(last, "gpu_context") == "pending") {
        CHECK(field(last, "gpu_steps") == "0");
    } else {
        CHECK(std::stoull(field(last, "gpu_steps")) > 0);
    }
}

// The race beside the chain's Scylla on the GPU PDLP, with the race's capture
// and the PDLP's sync made to meet (#458).  A sync inside the capture fails
// both and invalidates the capture, whose graph the driver crashed destroying;
// the device gate keeps the race from capturing while the PDLP solves, so the
// sync succeeds and the race captures after it.
TEST_CASE("cuPDLP-C: Scylla's GPU PDLP and the race's graph capture never overlap",
          "[gpu][pdlp][long-lived]") {
    const RendezvousScope rendezvous;
    HighsModelStatus status = HighsModelStatus::kNotset;
    const auto lines = solve_capturing_log(
        "flugpl.mps",
        [](Highs& h) {
            require_option(h, "threads", 1);
            require_option(h, "random_seed", 1);
            require_option(h, "log_dev_level", 3);
            require_option(h, "mip_heuristic_long_lived", true);
            require_option(h, "mip_heuristic_long_lived_threads", 2);
            require_option(h, "mip_heuristic_fj_gpu", true);
            require_option(h, "mip_heuristic_fpr_effort", 0.0);
            enable_scylla(h);
        },
        [&](Highs& h) { status = h.getModelStatus(); });
    CHECK(status == HighsModelStatus::kOptimal);
    CHECK(log_contains(lines, "[Heur] name=scylla phase=presolve "));
    CHECK_FALSE(log_contains(lines, "stopped mid-race"));
    {
        const std::scoped_lock lock(meet.mtx);
        CHECK(meet.capturing);
        CHECK(meet.synced);
        CHECK(meet.sync_status == kCudaSuccess);
    }
    const auto races = gpu_lines(lines);
    REQUIRE_FALSE(races.empty());
    CHECK(std::stoull(field(races.back(), "gpu_steps")) > 0);
}
#endif
