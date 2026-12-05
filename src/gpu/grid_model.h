#pragma once

// The grid climber's device model (#318, #389): a device copy of a
// `GridModelData`, with the related-variable table built on the device.
// Built once per presolved model and shared by every `GridClimber` on it
// (`grid_climber.h` says what the race does with it).  Included from `.cu`
// and host files alike, so it names no CUDA type; every call reports a CUDA
// failure through `error` and returns false (or null) rather than throwing.
// The design note on #315 (section 2) has the layout and the memory formula.

#include "gpu_fj_model.h"
#include "grid_climber.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace gpu_fj {

// The device memory a model build leaves free past the model and its
// climbers, as the design note's fit order has it: room for the CUDA
// runtime, `cudaMalloc`'s rounding and whatever else shares the device.
inline constexpr std::uint64_t kGridMemoryMargin = std::uint64_t{256} << 20U;

// The most cells one slice of the related table's build gathers: the sum,
// over the slice's columns' cells, of each cell's row length.  The build
// sorts one slice at a time, so this sets its scratch (about 8 bytes a
// cell plus CUB's sort storage, a lone column past it taking its own size)
// and how often it looks at its stop predicate.
inline constexpr std::int64_t kGridRelatedSliceCells = std::int64_t{1} << 22U;

// The most cells the related table's build gathers in a pass, summed over
// every column (the sum over rows of their length squared), so the build's
// time is bounded before it starts; a model past it gets no table, as one
// past the byte cap does (#421).  Each pass sorts all of them, and the
// byte cap does not bound them: a column's cells count a related column
// once per row they share.
inline constexpr std::int64_t kGridRelatedMaxWork = std::int64_t{1} << 33U;

// For tests of the race's per-epoch side (#317's ruling 7): the device and
// pinned host allocations every GPU FJ buffer has made in this process so
// far, and the grid models built (uploaded).  Relaxed counts; any thread.
[[nodiscard]] std::uint64_t device_allocations();
[[nodiscard]] std::uint64_t grid_model_builds();

// Creates the calling thread's current device's CUDA context (the default
// device on a fresh thread) with `cudaDeviceScheduleBlockingSync`, so a host
// thread waiting on the device blocks instead of spinning on a core the CPU
// FJ workers share (#289).  On a context that already exists the flags
// replace its own (`cudaSetDeviceFlags`).  False with `error` set on a CUDA
// failure.  Slow on a process's first call (about 0.1-0.9 s on the laptop
// RTX 3060) and uninterruptible, so `fj::warm_gpu` runs it off every
// dispatch's path.
[[nodiscard]] bool create_context(std::string& error);

// Whether CUDA finds a device: `cudaGetDeviceCount` succeeds with one or
// more, and device 0, the one a fresh thread's context lands on, is not in
// the prohibited compute mode.  Creates no context, so it is cheap beside
// `create_context`, though a process's first CUDA call still initializes
// the driver.  A failure is cleared from the calling thread's last error,
// so no later check reads it as its own.
[[nodiscard]] bool device_found();

// Seconds to create this process's CUDA context on the current device, or a
// negative value with `error` set.  Measured once, the first call in a
// process; a later call finds the context made and returns its own (small)
// cost.
double init_context_seconds(std::string& error);

class GridModel {
public:
    // Copies `host` to the device for `options.climbers` climbers, or
    // returns null with `error` set.  It first checks that the model, those
    // climbers (`GridClimber::device_bytes`) and `kGridMemoryMargin` fit in
    // the device's free memory, and allocates nothing if not.  What remains
    // past them, at most `max_related_bytes`, caps the related table's
    // bytes, its build's scratch included; a table past the cap is not
    // built, and the model has none; so is a table whose build would gather
    // more than `max_related_work` cells a pass, decided before any slice.
    // The build looks at `stopped` before each slice of `slice_cells`
    // gathered cells; once that returns true it gives up and returns null
    // with `error` empty.
    static std::unique_ptr<GridModel> build(
        const GridModelData& host, const GridClimber::Options& options, std::string& error,
        std::uint64_t max_related_bytes = std::numeric_limits<std::uint64_t>::max(),
        std::int64_t slice_cells = kGridRelatedSliceCells,
        const std::function<bool()>& stopped = {},
        std::int64_t max_related_work = kGridRelatedMaxWork);
    ~GridModel();
    GridModel(const GridModel&) = delete;
    GridModel& operator=(const GridModel&) = delete;
    GridModel(GridModel&&) = delete;
    GridModel& operator=(GridModel&&) = delete;

    [[nodiscard]] std::int32_t ncol() const;
    [[nodiscard]] std::int32_t nrow() const;
    [[nodiscard]] std::int64_t nnz() const;
    // The most nonzeros of any column; 0 without columns.
    [[nodiscard]] std::int32_t max_degree() const;

    // The related-variable table: column `v`'s related columns are those
    // sharing a row with it, `v` itself included when it has a nonzero,
    // ascending.  Without one, a step walks the moved column's rows instead
    // (#390).
    [[nodiscard]] bool has_related_table() const;
    // Its cells, `R`; 0 without one.
    [[nodiscard]] std::int64_t related_cells() const;
    // Its device bytes (cells and offsets); 0 without one.
    [[nodiscard]] std::uint64_t related_bytes() const;
    // Wall seconds its build took, both passes and the sorts; that of the
    // attempt when none was kept.
    [[nodiscard]] double related_seconds() const;
    // The slices its build visited, over both passes (a lone slice counts
    // twice): the stop predicate's looks that let it go on.
    [[nodiscard]] std::int64_t related_slices() const;
    // The device bytes its build needed past the table's own, the most a
    // cap must leave beside it; 0 when the plan did not get that far (no
    // nonzero, a pass's work past `max_related_work`, a slice past 32-bit
    // indices, or a failure), so 0
    // says nothing about what a build needs.
    [[nodiscard]] std::uint64_t related_scratch_bytes() const;

    // Every device array, copied back: for tests.  The per-cell arrays are
    // in CSC order: cell `p` is the row `col_row[p]`'s bounds and
    // `1 / col_value[p]`.  `rel_start` and `rel_col` are empty without a
    // table.
    struct Arrays {
        std::vector<std::int32_t> row_start, row_index, col_start, col_row;
        std::vector<double> row_value, col_value;
        std::vector<double> row_lower, row_upper;
        std::vector<double> col_lower, col_upper, col_cost;
        std::vector<std::uint8_t> col_is_int, col_is_bin;
        std::vector<std::int32_t> bin_cols, nonbin_cols;
        std::vector<double> cell_lower, cell_upper, cell_inverse;
        std::vector<std::int32_t> rel_start, rel_col;
    };
    [[nodiscard]] bool download(Arrays& out, std::string& error) const;

    // The device arrays, for the climber's kernels (`grid_internal.cuh`).
    struct Impl;
    [[nodiscard]] const Impl& impl() const { return *impl_; }

private:
    explicit GridModel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpu_fj
