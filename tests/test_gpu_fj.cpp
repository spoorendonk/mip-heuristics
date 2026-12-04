// The GPU feasibility jump's host model, device model and race (#261, #318,
// #340); the grid climber's own cases are `test_gpu_grid.cpp`'s.  The host
// half runs in every tree: `GridHostModel` must hand the device the columns
// `FjWorker` hands upstream FJ.  The `[gpu]` cases, compiled only in a
// `MIP_HEURISTICS_CUDA` tree, fail, never skip, on a machine with no usable
// device.

#include "core_test_support.h"
#include "gpu/grid_climber.h"
#include "gpu/host_model.h"
#include "gpu_test_support.h"
#include "Highs.h"
#include "test_paths.h"

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
#include "fj_race.h"
#include "fj_start_weights.h"
#include "fj_worker.h"
#include "gpu/grid_model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#endif

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

using namespace core_test;
using gpu_test::kInstances;
using gpu_test::read;

TEST_CASE("gpu_fj: an empty integer domain is not legal for FJ", "[gpu_fj]") {
    Highs highs;
    read(highs, "egout.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    // `make_problem` refuses such a column itself, so the view is edited
    // after it: a caller building its own view could hand one over.
    ProblemView p = s.problem;
    HighsInt col = 0;
    while ((*p.integrality)[col] == HighsVarType::kContinuous) {
        ++col;
    }
    std::vector<double> lower = *p.col_lower;
    std::vector<double> upper = *p.col_upper;
    // Rounded inward, [0.2, 0.8] holds no integer.
    lower[col] = 0.2;
    upper[col] = 0.8;
    p.col_lower = &lower;
    p.col_upper = &upper;
    const gpu_fj::GridHostModel host(p);
    REQUIRE_FALSE(host.legal_bounds());
}

// #317: the grid climber's fit is the design note's formula on #315, the
// model once and each climber on top, before any upload; a size no model
// can have never fits.
TEST_CASE("gpu_fj: the grid climber's device bytes are the model plus each climber", "[gpu_fj]") {
    gpu_fj::GridClimber::Options options;
    // n = 10, m = 20, z = 100: model 4850 + 400 + 620, climber 2800 + 660 + 1410.
    CHECK(gpu_fj::GridClimber::device_bytes(10, 20, 100, options) == 5870 + 4870);
    options.climbers = 3;
    CHECK(gpu_fj::GridClimber::device_bytes(10, 20, 100, options) == 5870 + (3 * 4870));
    constexpr std::uint64_t kNever = std::numeric_limits<std::uint64_t>::max();
    CHECK(gpu_fj::GridClimber::device_bytes(-1, 20, 100, options) == kNever);
    options.climbers = 0;
    CHECK(gpu_fj::GridClimber::device_bytes(10, 20, 100, options) == kNever);
    // A total past 64 bits saturates rather than wrapping into a fit.
    options.climbers = std::numeric_limits<std::int32_t>::max();
    constexpr std::int64_t kHuge = std::int64_t{1} << 40U;
    CHECK(gpu_fj::GridClimber::device_bytes(kHuge, kHuge, kHuge, options) == kNever);
    CHECK(gpu_fj::GridClimber::device_bytes(0, 0, kHuge + 1, options) == kNever);
}

// #389: the grid model keeps every row as one `[lo, hi]` constraint and
// takes the columns as `FjWorker` hands them to upstream FJ; its binary
// columns are the integer ones on `[0, 1]`, listed apart from the rest.
TEST_CASE("gpu_fj: the grid host model keeps rows whole and lists binaries", "[gpu_fj]") {
    size_t negative = 0;
    size_t general_int = 0;
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const ProblemView& p = s.problem;
        const gpu_fj::GridHostModel host(p);
        REQUIRE(host.legal_bounds());
        const gpu_fj::GridModelData d = host.data();
        REQUIRE(d.ncol == p.ncol);
        REQUIRE(d.nrow == p.nrow);
        REQUIRE(std::cmp_equal(d.nnz, p.nnz));
        REQUIRE(d.equality_tol == p.epsilon);
        REQUIRE(d.violation_tol == p.feastol);
        REQUIRE(d.row_lower == p.row_lower->data());
        REQUIRE(d.row_upper == p.row_upper->data());
        REQUIRE(d.row_start == p.ar_start->data());
        REQUIRE(d.col_start == p.csc->col_start.data());
        std::vector<std::int32_t> bin;
        std::vector<std::int32_t> nonbin;
        for (std::int32_t j = 0; j < d.ncol; ++j) {
            const bool is_int = (*p.integrality)[j] != HighsVarType::kContinuous;
            double lower = (*p.col_lower)[j];
            double upper = (*p.col_upper)[j];
            if (is_int) {
                lower = std::ceil(lower - p.feastol);
                upper = std::floor(upper + p.feastol);
            }
            REQUIRE(d.col_is_int[j] == (is_int ? 1 : 0));
            REQUIRE(d.col_lower[j] == lower);
            REQUIRE(d.col_upper[j] == upper);
            const bool binary = is_int && lower == 0.0 && upper == 1.0;
            REQUIRE((d.col_is_bin[j] != 0) == binary);
            (binary ? bin : nonbin).push_back(j);
            general_int += is_int && !binary ? 1 : 0;
        }
        REQUIRE(std::cmp_equal(d.nbin, bin.size()));
        REQUIRE(std::vector<std::int32_t>(d.bin_cols, d.bin_cols + d.nbin) == bin);
        REQUIRE(std::vector<std::int32_t>(d.nonbin_cols, d.nonbin_cols + (d.ncol - d.nbin)) ==
                nonbin);
        for (std::int64_t k = 0; k < d.nnz; ++k) {
            negative += d.row_value[k] < 0.0 ? 1 : 0;
        }
    }
    // What `kInstances` promises.
    REQUIRE(negative > 0);
    REQUIRE(general_int > 0);
}

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
using gpu_test::bound_start;

// #409: setting the device flags on a context already live in the process
// succeeds (the runtime overwrites them), so a second `create_context`
// does too, and leaves no error for the next call to report.
TEST_CASE("gpu_fj: create_context succeeds on a context that is already live", "[gpu]") {
    std::string error;
    REQUIRE(gpu_fj::create_context(error));
    REQUIRE(error.empty());
    REQUIRE(gpu_fj::create_context(error));
    REQUIRE(error.empty());
}

namespace {

// A device call's result, with the error it reported.
void require_ok(bool ok, const std::string& error) {
    INFO(error);
    REQUIRE(ok);
}

template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

std::unique_ptr<gpu_fj::GridModel> grid_model(
    const gpu_fj::GridModelData& d,
    std::uint64_t max_related_bytes = std::numeric_limits<std::uint64_t>::max(),
    std::int64_t slice_cells = gpu_fj::kGridRelatedSliceCells,
    const std::function<bool()>& stopped = {}) {
    std::string error;
    auto model = gpu_fj::GridModel::build(d, gpu_fj::GridClimber::Options{}, error,
                                          max_related_bytes, slice_cells, stopped);
    INFO(error);
    REQUIRE(model != nullptr);
    return model;
}

template <typename T>
std::vector<T> host_array(const T* data, std::int64_t count) {
    return {data, data + count};
}

// Column `v`'s related columns, from the host arrays: every column of
// every row `v` is in, `v` included, ascending.
std::vector<std::vector<std::int32_t>> related_reference(const gpu_fj::GridModelData& d) {
    std::vector<std::vector<std::int32_t>> related(static_cast<size_t>(d.ncol));
    std::vector<std::uint8_t> seen(static_cast<size_t>(d.ncol), 0);
    for (std::int32_t v = 0; v < d.ncol; ++v) {
        std::vector<std::int32_t>& out = related[static_cast<size_t>(v)];
        for (std::int32_t p = d.col_start[v]; p < d.col_start[v + 1]; ++p) {
            const std::int32_t row = d.col_row[p];
            for (std::int32_t q = d.row_start[row]; q < d.row_start[row + 1]; ++q) {
                const std::int32_t u = d.row_index[q];
                if (seen[static_cast<size_t>(u)] == 0) {
                    seen[static_cast<size_t>(u)] = 1;
                    out.push_back(u);
                }
            }
        }
        for (const std::int32_t u : out) {
            seen[static_cast<size_t>(u)] = 0;
        }
        std::ranges::sort(out);
    }
    return related;
}

void require_related(const gpu_fj::GridModel& model, const gpu_fj::GridModel::Arrays& a,
                     const std::vector<std::vector<std::int32_t>>& want) {
    REQUIRE(model.has_related_table());
    REQUIRE(a.rel_start.size() == want.size() + 1);
    REQUIRE(a.rel_start.front() == 0);
    REQUIRE(a.rel_start.back() == model.related_cells());
    REQUIRE(a.rel_col.size() == static_cast<size_t>(model.related_cells()));
    REQUIRE(model.related_bytes() ==
            (want.size() + 1 + static_cast<size_t>(model.related_cells())) * sizeof(std::int32_t));
    for (size_t v = 0; v < want.size(); ++v) {
        const std::vector<std::int32_t> got(a.rel_col.begin() + a.rel_start[v],
                                            a.rel_col.begin() + a.rel_start[v + 1]);
        INFO("column " << v);
        REQUIRE(got == want[v]);
    }
}

// The cells a pass of `d`'s table build gathers: the sum over rows of
// their length squared.
std::int64_t gathered_cells(const gpu_fj::GridModelData& d) {
    std::int64_t cells = 0;
    for (std::int32_t row = 0; row < d.nrow; ++row) {
        const std::int64_t len = d.row_start[row + 1] - d.row_start[row];
        cells += len * len;
    }
    return cells;
}

// A slice size that splits `d`'s table build into several slices.
std::int64_t small_slices(const gpu_fj::GridModelData& d) {
    return std::max<std::int64_t>(gathered_cells(d) / 16, 1);
}

}  // namespace

// #389: what the device holds is the host model's, the per-cell arrays are
// the CSC's rows' bounds and reciprocals, and the related table is every
// column's row neighbourhood, whether it is built in one slice or many.
TEST_CASE("gpu_fj: the grid model's device arrays are the host model's", "[gpu]") {
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        const auto model = grid_model(d);
        REQUIRE(model->ncol() == d.ncol);
        REQUIRE(model->nrow() == d.nrow);
        REQUIRE(model->nnz() == d.nnz);
        gpu_fj::GridModel::Arrays a;
        std::string error;
        require_ok(model->download(a, error), error);
        REQUIRE(a.row_start == host_array(d.row_start, d.nrow + 1));
        REQUIRE(a.row_index == host_array(d.row_index, d.nnz));
        REQUIRE(same_bytes(a.row_value, host_array(d.row_value, d.nnz)));
        REQUIRE(a.col_start == host_array(d.col_start, d.ncol + 1));
        REQUIRE(a.col_row == host_array(d.col_row, d.nnz));
        REQUIRE(same_bytes(a.col_value, host_array(d.col_value, d.nnz)));
        REQUIRE(same_bytes(a.row_lower, host_array(d.row_lower, d.nrow)));
        REQUIRE(same_bytes(a.row_upper, host_array(d.row_upper, d.nrow)));
        REQUIRE(same_bytes(a.col_lower, host_array(d.col_lower, d.ncol)));
        REQUIRE(same_bytes(a.col_upper, host_array(d.col_upper, d.ncol)));
        REQUIRE(same_bytes(a.col_cost, host_array(d.col_cost, d.ncol)));
        REQUIRE(a.col_is_int == host_array(d.col_is_int, d.ncol));
        REQUIRE(a.col_is_bin == host_array(d.col_is_bin, d.ncol));
        REQUIRE(a.bin_cols == host_array(d.bin_cols, d.nbin));
        REQUIRE(a.nonbin_cols == host_array(d.nonbin_cols, d.ncol - d.nbin));
        std::vector<double> lower;
        std::vector<double> upper;
        std::vector<double> inverse;
        for (std::int64_t p = 0; p < d.nnz; ++p) {
            lower.push_back(d.row_lower[d.col_row[p]]);
            upper.push_back(d.row_upper[d.col_row[p]]);
            inverse.push_back(1.0 / d.col_value[p]);
        }
        REQUIRE(same_bytes(a.cell_lower, lower));
        REQUIRE(same_bytes(a.cell_upper, upper));
        REQUIRE(same_bytes(a.cell_inverse, inverse));

        const auto want = related_reference(d);
        require_related(*model, a, want);
        // One slice, visited by both passes; pass 2 reuses pass 1's sort.
        REQUIRE(model->related_slices() == 2);
        const auto sliced =
            grid_model(d, std::numeric_limits<std::uint64_t>::max(), small_slices(d));
        REQUIRE(sliced->related_slices() > 4);
        gpu_fj::GridModel::Arrays b;
        require_ok(sliced->download(b, error), error);
        require_related(*sliced, b, want);
    }
}

// #389: a table past its byte cap is not built, and the model still is.
TEST_CASE("gpu_fj: the grid model's related table stays within its byte cap", "[gpu]") {
    Highs highs;
    read(highs, "gesa2.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    const std::int64_t slice = small_slices(d);
    const auto full = grid_model(d, std::numeric_limits<std::uint64_t>::max(), slice);
    REQUIRE(full->has_related_table());
    REQUIRE(full->related_scratch_bytes() > 0);
    // The build's scratch plus the table is exactly enough; one cell less
    // stops the count pass, and no cap leaves anything.
    const std::uint64_t exact = full->related_scratch_bytes() + full->related_bytes();
    REQUIRE(grid_model(d, exact, slice)->related_cells() == full->related_cells());
    for (const std::uint64_t cap : {exact - sizeof(std::int32_t), std::uint64_t{0}}) {
        INFO(cap);
        const auto none = grid_model(d, cap, slice);
        REQUIRE_FALSE(none->has_related_table());
        REQUIRE(none->related_cells() == 0);
        REQUIRE(none->related_bytes() == 0);
        gpu_fj::GridModel::Arrays a;
        std::string error;
        require_ok(none->download(a, error), error);
        REQUIRE(a.rel_start.empty());
        REQUIRE(a.rel_col.empty());
        REQUIRE(a.row_start == host_array(d.row_start, d.nrow + 1));
    }
}

// #421: a table whose build would gather more than its work cap is not
// built, before the build looks at a slice, and the model still is.  The
// cap counts a pass's gathered cells, the sum over rows of their length
// squared, so the bound on the build's time is known before it starts.
TEST_CASE("gpu_fj: the grid model's related table stays within its work cap", "[gpu]") {
    Highs highs;
    read(highs, "gesa2.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    const std::int64_t work = gathered_cells(d);
    REQUIRE(work > 0);
    const std::int64_t slice = small_slices(d);
    const auto build = [&](std::int64_t max_work, int& polls) {
        std::string error;
        auto model = gpu_fj::GridModel::build(
            d, gpu_fj::GridClimber::Options{}, error, std::numeric_limits<std::uint64_t>::max(),
            slice,
            [&polls] {
                ++polls;
                return false;
            },
            max_work);
        INFO(error);
        REQUIRE(model != nullptr);
        return model;
    };
    int polls = 0;
    const auto exact = build(work, polls);
    REQUIRE(exact->has_related_table());
    REQUIRE(polls == exact->related_slices());
    REQUIRE(polls > 2);
    // #428: the work cap is decided before the build allocates anything on
    // the device, so a refused build allocates what the model alone does,
    // as one refused by a byte cap of 0 does.
    const std::uint64_t before_model = gpu_fj::device_allocations();
    {
        std::string error;
        const auto model_only =
            gpu_fj::GridModel::build(d, gpu_fj::GridClimber::Options{}, error, 0, slice);
        INFO(error);
        REQUIRE(model_only != nullptr);
        REQUIRE_FALSE(model_only->has_related_table());
    }
    const std::uint64_t model_allocations = gpu_fj::device_allocations() - before_model;
    for (const std::int64_t cap : {work - 1, std::int64_t{0}}) {
        INFO(cap);
        polls = 0;
        const std::uint64_t before = gpu_fj::device_allocations();
        const auto none = build(cap, polls);
        REQUIRE(gpu_fj::device_allocations() - before == model_allocations);
        REQUIRE_FALSE(none->has_related_table());
        REQUIRE(none->related_cells() == 0);
        REQUIRE(none->related_slices() == 0);
        REQUIRE(polls == 0);
    }
}

// #389: the table's build looks at its stop predicate before every slice,
// so a stop ends it within one; a stop is no failure, and leaves nothing.
TEST_CASE("gpu_fj: a stop ends the grid model's table build within one slice", "[gpu]") {
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        const std::int64_t slice = small_slices(d);
        int polls = 0;
        const auto built =
            grid_model(d, std::numeric_limits<std::uint64_t>::max(), slice, [&polls] {
                ++polls;
                return false;
            });
        REQUIRE(built->has_related_table());
        REQUIRE(polls == built->related_slices());
        REQUIRE(polls > 2);
        for (const int stop_at : {1, (polls + 1) / 2, polls}) {
            int seen = 0;
            std::string error;
            const auto stopped = gpu_fj::GridModel::build(
                d, gpu_fj::GridClimber::Options{}, error, std::numeric_limits<std::uint64_t>::max(),
                slice, [&seen, stop_at] { return ++seen == stop_at; });
            REQUIRE(stopped == nullptr);
            REQUIRE(error.empty());
            REQUIRE(seen == stop_at);
        }
    }
}

// #389: the fit is decided before any allocation, by the design note's
// formula: a model whose climbers cannot fit is refused, with the reason.
TEST_CASE("gpu_fj: a grid model that does not fit is refused", "[gpu]") {
    Highs highs;
    read(highs, "gesa2.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    gpu_fj::GridClimber::Options options;
    options.climbers = std::numeric_limits<std::int32_t>::max();
    std::string error;
    const auto model = gpu_fj::GridModel::build(host.data(), options, error);
    REQUIRE(model == nullptr);
    REQUIRE(error.starts_with("grid model: needs "));
}

// Long-lived mode's race (#340) on a thread of its own, as the owner runs
// it: it seeds from FJ's own start when the source has no point, offers a
// feasible find through its sink with its climber's slot, and returns once
// its stop is set.  No clock: the stop comes when the sink has a point.
TEST_CASE("fj_race: the long-lived race offers a feasible find and ends on its stop",
          "[gpu][fj_gpu]") {
    for (const char* instance : {"egout.mps", "bell5.mps"}) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        Setup s(highs.getLp(), highs.getOptions().log_options);
        std::atomic<bool> stop{false};
        s.exec.stop = &stop;
        BestSink sink(*s.problem.integrality, 0);
        const RestartSource none = [](Rng& /*rng*/, std::vector<double>& /*out*/) { return false; };
        fj::GpuRaceReport report;
        std::atomic<bool> returned{false};
        std::thread race([&] {
            fj::race_long_lived(s.problem, s.exec, 3, none, sink, report, nullptr);
            returned.store(true, std::memory_order_release);
        });
        // Until a find, or a race that ended on its own (a failure, which
        // the checks below then name).
        while (!returned.load(std::memory_order_acquire)) {
            {
                std::scoped_lock lock(sink.mtx);
                if (sink.found) {
                    break;
                }
            }
            std::this_thread::yield();
        }
        stop.store(true, std::memory_order_relaxed);
        race.join();
        INFO(report.error);
        REQUIRE(report.error.empty());
        REQUIRE(sink.found);
        REQUIRE(report.raced);
        REQUIRE_FALSE(report.context_pending);
        REQUIRE(report.steps > 0);
        REQUIRE(report.effort > 0);
        REQUIRE(is_feasible(highs.getLp(), sink.solution));
    }
}

// #376: the race publishes its climber's weights after a launch, one per
// model row on each side, equal on both (cuOpt's export), objective 0 in
// feasibility mode; a CPU FJ lane handed them starts from exactly those
// weights.  No clock: the stop comes once something is published.
TEST_CASE("fj_race: a CPU lane starts from the weights the race published",
          "[gpu][fj_gpu][fj_start_weights]") {
    for (const char* instance : {"egout.mps", "bell5.mps"}) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        Setup s(highs.getLp(), highs.getOptions().log_options);
        std::atomic<bool> stop{false};
        s.exec.stop = &stop;
        BestSink sink(*s.problem.integrality, 0);
        const RestartSource none = [](Rng& /*rng*/, std::vector<double>& /*out*/) { return false; };
        fj::GpuRaceReport report;
        SharedFjWeights shared;
        std::atomic<bool> returned{false};
        std::thread race([&] {
            fj::race_long_lived(s.problem, s.exec, 3, none, sink, report, &shared);
            returned.store(true, std::memory_order_release);
        });
        FjStartWeights polled;
        while (!returned.load(std::memory_order_acquire) && !shared.copy(polled)) {
            std::this_thread::yield();
        }
        stop.store(true, std::memory_order_relaxed);
        race.join();
        INFO(report.error);
        REQUIRE(report.error.empty());
        FjStartWeights published;
        REQUIRE(shared.copy(published));
        const auto nrow = static_cast<size_t>(s.problem.nrow);
        REQUIRE(published.left.size() == nrow);
        REQUIRE(published.right == published.left);
        REQUIRE(published.objective == 0);

        std::vector<double> weights;
        std::vector<std::int32_t> sides;
        double objective_weight = -1.0;
        FjWorker::set_weights_observer_for_test([&](const FjAppliedWeightsForTest& a) {
            weights = a.weights;
            sides.assign(a.constraint_side.begin(), a.constraint_side.end());
            objective_weight = a.objective_weight;
        });
        BestSink lane_sink(*s.problem.integrality, 0);
        s.exec.stop = nullptr;
        FjWorker lane(s.problem, s.exec, lane_sink, 1 << 20, 1 << 20, 11, {}, WorkerTrace{});
        lane.set_start_weights(&shared);
        static_cast<void>(lane.run_attempt(1 << 10));
        FjWorker::set_weights_observer_for_test({});
        REQUIRE(shared.applied() == 1);
        REQUIRE_FALSE(sides.empty());
        REQUIRE(weights.size() == sides.size());
        for (size_t k = 0; k < sides.size(); ++k) {
            const auto row = static_cast<size_t>(sides[k] / 2);
            CHECK(weights[k] == static_cast<double>(published.left[row]));
        }
        CHECK(objective_weight == 0.0);
    }
}

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// One bench run of one configuration from FJ's own start (#325), `seconds`
// long from its setup on.  Its throughput is counted past an untimed
// warm-up, as #278 counted it: the GPU's model build, seed and first launch
// (which captures the graph), the CPU's first attempt (which builds FJ's
// model); NaN when the warm-up took the whole run.  Its quality is counted
// from the setup on, the host model's build and the warm-up included.
struct BenchRun {
    double steps_per_s = std::numeric_limits<double>::quiet_NaN();  // NaN: the CPU counts none
    double effort_per_s =
        std::numeric_limits<double>::quiet_NaN();  // upstream's effort, the unit GPU and CPU share
    // Seconds from the setup to the first feasible point, seen at the end
    // of the launch or attempt that found it; NaN when none was found.
    double first_feasible_s = std::numeric_limits<double>::quiet_NaN();
    // The best feasible objective, offset included; +inf when none.
    double best_objective = std::numeric_limits<double>::infinity();
    // The fewest rows any point violated (`GridClimber::Stats`); -1 for
    // the CPU, whose FJ keeps that count private, and for a GPU run whose
    // model build the deadline cut short.
    std::int64_t min_violated = -1;
    // GPU seeds, the first included; 0 for the CPU.
    std::uint64_t seeds = 0;
};

// One grid climber under `options` on `problem`, driven as the long-lived
// race drives it (`fj_long_lived_gpu.cpp`) with a source that has no point:
// the model build stopped at the deadline (unless `stop_build` is false, as
// for a warm-up, which must reach a launch), launches of `kGridLaunchReplays`
// replays polled every `kGridPollInterval`, each aimed below the best so
// far, a finished climber seeded again from FJ's own start with its weights
// kept and the next seed, and the launch the deadline falls in stopped
// (`request_stop`), whose halted tail the timed window keeps, as the race
// pays it.  A model or climber the device refuses prints why to stderr and
// gives a row with no seed, so the bench goes on to the next model.
BenchRun grid_run(const ProblemView& problem, const gpu_fj::GridClimber::Options& options,
                  double seconds, bool stop_build = true) {
    std::string error;
    BenchRun out;
    const Clock::time_point origin = Clock::now();
    auto past = [&] { return seconds_since(origin) >= seconds; };
    const gpu_fj::GridHostModel host(problem);
    REQUIRE(host.legal_bounds());
    const gpu_fj::GridModelData d = host.data();
    const auto model = gpu_fj::GridModel::build(
        d, options, error, std::numeric_limits<std::uint64_t>::max(),
        gpu_fj::kGridRelatedSliceCells, [&] { return stop_build && past(); });
    // A null model with `error` empty is a build the deadline cut short.
    std::unique_ptr<gpu_fj::GridClimber> climber;
    if (model != nullptr) {
        climber = gpu_fj::GridClimber::create(*model, options, error);
    }
    if (climber == nullptr) {
        if (!error.empty()) {
            std::fprintf(stderr, "grid refused: %s\n", error.c_str());
        }
        return out;
    }
    const std::vector<double> start = bound_start(d);
    std::uint64_t seed = 0;
    require_ok(climber->seed(0, start, seed, false, error), error);
    out.seeds = 1;
    std::int64_t min_violated = std::numeric_limits<std::int64_t>::max();
    double best = std::numeric_limits<double>::infinity();  // the model's space
    // `Stats` restart at a seed: the seeds' before the current one.
    double steps_before = 0.0;
    double effort_before = 0.0;
    // Totals at the end of the warm-up, and when it ended.
    double steps_warm = 0.0;
    double effort_warm = 0.0;
    std::optional<Clock::time_point> t0;
    std::uint64_t timed_launches = 0;
    gpu_fj::GridClimber::Stats st;
    const auto per_launch =
        fj::kGridLaunchReplays * static_cast<std::uint64_t>(options.steps_per_replay);
    bool stopping = false;
    while (!stopping) {
        climber->set_target_objective(best);
        require_ok(climber->launch(per_launch, error), error);
        for (;;) {
            const gpu_fj::GridClimber::Poll poll = climber->poll(error);
            require_ok(poll != gpu_fj::GridClimber::Poll::kFailed, error);
            if (poll == gpu_fj::GridClimber::Poll::kDone) {
                break;
            }
            if (!stopping && past()) {
                climber->request_stop();
                stopping = true;
            }
            std::this_thread::sleep_for(fj::kGridPollInterval);
        }
        require_ok(climber->stats(0, st, error), error);
        // Every improvement beat the target, so the climber's best is the run's.
        if (st.improvements > 0 && st.best_objective < best) {
            best = st.best_objective;
            if (std::isnan(out.first_feasible_s)) {
                out.first_feasible_s = seconds_since(origin);
            }
        }
        min_violated = std::min(min_violated, st.min_violated_rows);
        if (t0) {
            ++timed_launches;
        } else {
            t0 = Clock::now();
            steps_warm = static_cast<double>(st.steps);
            effort_warm = static_cast<double>(st.effort);
        }
        stopping = stopping || past();
        if (st.finished && !stopping) {
            steps_before += static_cast<double>(st.steps);
            effort_before += static_cast<double>(st.effort);
            require_ok(climber->seed(0, start, ++seed, true, error), error);
            ++out.seeds;
        }
    }
    if (t0.has_value() && timed_launches > 0) {
        const double elapsed = seconds_since(*t0);
        out.steps_per_s = (steps_before + static_cast<double>(st.steps) - steps_warm) / elapsed;
        out.effort_per_s = (effort_before + static_cast<double>(st.effort) - effort_warm) / elapsed;
    }
    out.best_objective = problem.offset + best;
    out.min_violated = min_violated;
    return out;
}

// One CPU `FjWorker` from FJ's own start, in attempts of the tests' attempt
// budget, until `seconds` pass or it finishes: one FJ run, which ends at
// upstream FJ's own stall, where a grid row's quality is the best of its
// reseeds.
BenchRun cpu_run(const Setup& s, double seconds) {
    const Clock::time_point origin = Clock::now();
    BestSink sink(*s.problem.integrality, 0);
    constexpr size_t kUnlimited = std::numeric_limits<size_t>::max();
    FjWorker fj(s.problem, s.exec, sink, kUnlimited, kUnlimited, /*seed=*/0, /*start=*/{},
                WorkerTrace{0, 0});
    BenchRun out;
    auto look = [&] {
        if (std::isnan(out.first_feasible_s) && !fj.best_found().empty()) {
            out.first_feasible_s = seconds_since(origin);
        }
    };
    static_cast<void>(fj.run_attempt(kAttemptBudget));
    look();
    const Clock::time_point t0 = Clock::now();
    double effort = 0.0;
    std::uint64_t timed_attempts = 0;
    while (seconds_since(origin) < seconds && !fj.finished()) {
        effort += static_cast<double>(fj.run_attempt(kAttemptBudget).effort);
        ++timed_attempts;
        look();
    }
    if (timed_attempts > 0) {
        out.effort_per_s = effort / seconds_since(t0);
    }
    out.best_objective = fj.best_found_objective();
    return out;
}

// A bench's input, read from `file` in the working directory: one model
// path per line, and an optional `seconds=N` line.
struct BenchInput {
    std::vector<std::string> paths;
    double seconds = 5.0;
};

BenchInput read_bench_input(const char* file = "gpu_fj_bench.txt") {
    std::ifstream in(file);
    INFO(file << " in the working directory");
    REQUIRE(in.good());
    BenchInput out;
    std::string line;
    const std::string seconds_key = "seconds=";
    while (std::getline(in, line)) {
        if (line.starts_with(seconds_key)) {
            out.seconds = std::stod(line.substr(seconds_key.size()));
        } else if (!line.empty()) {
            out.paths.push_back(line);
        }
    }
    REQUIRE_FALSE(out.paths.empty());
    return out;
}

}  // namespace

// #325 (after #278): the grid climber, its tabu (#403) and its objective
// mode (#416) each on and off, and the objective mode with its moves and
// escapes (#404's `objective_moves`, the #418 smoke), against one CPU
// `FjWorker`, by steps/s and
// upstream's effort/s, the unit both count, and by time to the first
// feasible point and the best objective (or, without one, the fewest
// violated rows) at the end.  Hidden: run it by hand from a directory holding
// `gpu_fj_bench.txt` (see `read_bench_input`; `.mps.gz` reads too), three
// repeats of each run.  It prints one CSV line per instance, configuration
// and repeat.  Each model is presolved first, as FJ's dispatch sees it.
TEST_CASE("gpu_fj: throughput and quality of the grid climber against a CPU FjWorker",
          "[.gpu_fj_bench]") {
    constexpr int kRepeats = 3;
    constexpr double kWarmUpSeconds = 0.2;
    struct GridConfig {
        const char* name;
        bool objective;
        bool tabu;
        bool moves = false;  // `objective_moves`: lift, breakthrough and the escapes (#404)
    };
    constexpr std::array<GridConfig, 6> kGridConfigs{
        {{.name = "grid", .objective = false, .tabu = false},
         {.name = "grid_tabu", .objective = false, .tabu = true},
         {.name = "grid_obj", .objective = true, .tabu = false},
         {.name = "grid_obj_tabu", .objective = true, .tabu = true},
         {.name = "grid_obj_moves", .objective = true, .tabu = false, .moves = true},
         {.name = "grid_obj_tabu_moves", .objective = true, .tabu = true, .moves = true}}};
    const BenchInput input = read_bench_input();
    const double seconds = input.seconds;
    std::string error;
    const double context_s = gpu_fj::init_context_seconds(error);
    INFO(error);
    REQUIRE(context_s >= 0.0);
    std::printf(
        "instance,ncol,nrow,nnz,config,repeat,steps_per_s,effort_per_s,first_feasible_s,"
        "best_objective,min_violated,seeds\n");
    for (const std::string& path : input.paths) {
        INFO(path);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        REQUIRE(highs.readModel(path) == HighsStatus::kOk);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        REQUIRE(host.legal_bounds());
        const gpu_fj::GridModelData d = host.data();
        const std::string name = path.substr(path.find_last_of('/') + 1);
        auto print = [&](const char* config, int repeat, const BenchRun& r) {
            std::printf("%s,%d,%d,%lld,%s,%d,%.6g,%.6g,%.6g,%.17g,%lld,%llu\n", name.c_str(),
                        d.ncol, d.nrow, static_cast<long long>(d.nnz), config, repeat,
                        r.steps_per_s, r.effort_per_s, r.first_feasible_s, r.best_objective,
                        static_cast<long long>(r.min_violated),
                        static_cast<unsigned long long>(r.seeds));
            std::fflush(stdout);
        };
        auto options_of = [](const GridConfig& c) {
            gpu_fj::GridClimber::Options options;
            options.objective = c.objective;
            options.tabu = c.tabu;
            options.objective_moves = c.moves;
            return options;
        };
        // One short untimed run of each configuration first, so a kernel the
        // runtime loads at its first use is not charged to a timed one.
        for (const GridConfig& c : kGridConfigs) {
            static_cast<void>(grid_run(s.problem, options_of(c), kWarmUpSeconds, false));
        }
        for (int repeat = 0; repeat < kRepeats; ++repeat) {
            for (const GridConfig& c : kGridConfigs) {
                print(c.name, repeat, grid_run(s.problem, options_of(c), seconds));
            }
            print("cpu1", repeat, cpu_run(s, seconds));
        }
    }
}

// #322: the grid climber's steps/s with its refresh load-balanced and
// without, each driven as `grid_run` drives it, on each listed model
// presolved as FJ's dispatch sees it.  The two take the same steps bit for
// bit (the `[gpu]` test), so only speed tells them apart.  Hidden: run it by
// hand from a directory holding `grid_lb_bench.txt` (`read_bench_input`'s
// format), three repeats of each arm.  One CSV line per instance, arm and
// repeat.
TEST_CASE("gpu_fj: the grid climber's steps/s with and without load balancing",
          "[.grid_lb_bench]") {
    constexpr int kRepeats = 3;
    constexpr double kWarmUpSeconds = 0.2;
    const BenchInput input = read_bench_input("grid_lb_bench.txt");
    std::string error;
    REQUIRE(gpu_fj::init_context_seconds(error) >= 0.0);
    std::printf("instance,ncol,nrow,nnz,max_degree,load_balance,repeat,steps_per_s,seeds\n");
    for (const std::string& path : input.paths) {
        INFO(path);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        REQUIRE(highs.readModel(path) == HighsStatus::kOk);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        REQUIRE(host.legal_bounds());
        const gpu_fj::GridModelData d = host.data();
        std::int32_t max_degree = 0;
        for (std::int32_t j = 0; j < d.ncol; ++j) {
            max_degree = std::max(max_degree, d.col_start[j + 1] - d.col_start[j]);
        }
        const std::string name = path.substr(path.find_last_of('/') + 1);
        for (const bool balance : {false, true}) {
            gpu_fj::GridClimber::Options options;
            options.load_balance = balance;
            options.load_balance_min_degree = 0;
            static_cast<void>(grid_run(s.problem, options, kWarmUpSeconds, false));
        }
        for (int repeat = 0; repeat < kRepeats; ++repeat) {
            for (const bool balance : {false, true}) {
                gpu_fj::GridClimber::Options options;
                options.load_balance = balance;
                options.load_balance_min_degree = 0;  // the threshold is what this measures
                const BenchRun r = grid_run(s.problem, options, input.seconds);
                std::printf("%s,%d,%d,%lld,%d,%d,%d,%.6g,%llu\n", name.c_str(), d.ncol, d.nrow,
                            static_cast<long long>(d.nnz), max_degree, balance ? 1 : 0, repeat,
                            r.steps_per_s, static_cast<unsigned long long>(r.seeds));
                std::fflush(stdout);
            }
        }
    }
}

// #389: the grid model's build on each listed model, presolved as FJ's
// dispatch sees it: the whole build's and the table's seconds, slices,
// cells and bytes.
// Hidden: run it by hand from a directory holding `grid_model_bench.txt`
// (`read_bench_input`'s format; `seconds=` is ignored).  One CSV line per
// model.
TEST_CASE("gpu_fj: the grid model's build time and bytes", "[.grid_model_bench]") {
    const BenchInput input = read_bench_input("grid_model_bench.txt");
    std::string error;
    REQUIRE(gpu_fj::init_context_seconds(error) >= 0.0);
    std::printf(
        "instance,ncol,nrow,nnz,model_bytes,build_s,table_s,slices,table,cells,table_bytes,"
        "scratch_bytes\n");
    for (const std::string& path : input.paths) {
        INFO(path);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        REQUIRE(highs.readModel(path) == HighsStatus::kOk);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        REQUIRE(host.legal_bounds());
        const gpu_fj::GridModelData d = host.data();
        const Clock::time_point t0 = Clock::now();
        const auto model = gpu_fj::GridModel::build(d, gpu_fj::GridClimber::Options{}, error);
        const double build_s = seconds_since(t0);
        INFO(error);
        REQUIRE(model != nullptr);
        const std::string name = path.substr(path.find_last_of('/') + 1);
        std::printf(
            "%s,%d,%d,%lld,%llu,%.4f,%.4f,%lld,%d,%lld,%llu,%llu\n", name.c_str(), d.ncol, d.nrow,
            static_cast<long long>(d.nnz),
            static_cast<unsigned long long>(gpu_fj::GridClimber::device_bytes(
                d.ncol, d.nrow, d.nnz, gpu_fj::GridClimber::Options{})),
            build_s, model->related_seconds(), static_cast<long long>(model->related_slices()),
            model->has_related_table() ? 1 : 0, static_cast<long long>(model->related_cells()),
            static_cast<unsigned long long>(model->related_bytes()),
            static_cast<unsigned long long>(model->related_scratch_bytes()));
        std::fflush(stdout);
    }
}

// #395: one grid climber, feasibility mode, on each listed model presolved
// as FJ's dispatch sees it, from FJ's own start, in blocking chunks until it
// finishes or `seconds=` (a cap) passes: its steps, effort, minima and end
// state, and steps/s.  Hidden: run it by hand from a directory holding
// `grid_climber_bench.txt` (`read_bench_input`'s format).  One CSV line
// per model.
TEST_CASE("gpu_fj: a grid climber's steps per second", "[.grid_climber_bench]") {
    constexpr std::uint64_t kChunk = 1000;
    const BenchInput input = read_bench_input("grid_climber_bench.txt");
    std::string error;
    REQUIRE(gpu_fj::init_context_seconds(error) >= 0.0);
    std::printf(
        "instance,ncol,nrow,nnz,table,steps,effort,minima,improvements,violated,min_violated,"
        "finished,steps_per_s\n");
    for (const std::string& path : input.paths) {
        INFO(path);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        REQUIRE(highs.readModel(path) == HighsStatus::kOk);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        REQUIRE(host.legal_bounds());
        const gpu_fj::GridModelData d = host.data();
        gpu_fj::GridClimber::Options options;
        options.objective = false;
        const auto model = gpu_fj::GridModel::build(d, options, error);
        INFO(error);
        REQUIRE(model != nullptr);
        auto climber = gpu_fj::GridClimber::create(*model, options, error);
        REQUIRE(climber != nullptr);
        REQUIRE(climber->seed(0, bound_start(d), 0, false, error));
        gpu_fj::GridClimber::Stats st;
        const Clock::time_point t0 = Clock::now();
        double elapsed = 0.0;
        do {
            REQUIRE(climber->run(kChunk, error));
            REQUIRE(climber->stats(0, st, error));
            elapsed = seconds_since(t0);
        } while (!st.finished && elapsed < input.seconds);
        const std::string name = path.substr(path.find_last_of('/') + 1);
        std::printf(
            "%s,%d,%d,%lld,%d,%llu,%llu,%llu,%llu,%lld,%lld,%d,%.6g\n", name.c_str(), d.ncol,
            d.nrow, static_cast<long long>(d.nnz), model->has_related_table() ? 1 : 0,
            static_cast<unsigned long long>(st.steps), static_cast<unsigned long long>(st.effort),
            static_cast<unsigned long long>(st.minima),
            static_cast<unsigned long long>(st.improvements),
            static_cast<long long>(st.violated_rows), static_cast<long long>(st.min_violated_rows),
            st.finished ? 1 : 0, static_cast<double>(st.steps) / elapsed);
        std::fflush(stdout);
    }
}
#endif
