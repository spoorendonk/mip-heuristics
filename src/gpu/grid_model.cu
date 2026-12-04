#include "grid_internal.cuh"
#include "grid_model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda_runtime.h>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// The grid climber's device model (#389).  The related-variable table is
// built on the device by sorting, after cuOpt's sliced device build
// (`problem.cu`, `compute_related_variables`; technique only, no code
// copied), with one change: cuOpt marks each slice's related columns in a
// dense `slice x ncol` matrix, which costs `ncol` cells per column however
// sparse it is, and stops past a size cap or a time limit.  Here a slice's
// columns gather their rows' columns, a segmented sort orders each
// column's, and the distinct ones are its table entries.  The work is the
// gathered cells, the sum over rows of their length squared, each pass:
// not bounded by the byte cap (a column's cells count a related column
// once per row they share, so a small table can take many), but known
// before the build, and the stop predicate is polled between slices of
// it.  A build whose work passes `kGridRelatedMaxWork` is not started
// (#421: square47 presolved gathers 4.7e10 cells a pass, minutes of
// sorting), cuOpt's size cap in the units of this build.  No time limit,
// so the table is the same on every run.

namespace gpu_fj {

namespace {

std::atomic<std::uint64_t>& model_builds() {
    static std::atomic<std::uint64_t> count{0};
    return count;
}

}  // namespace

std::uint64_t device_allocations() {
    return allocation_counter().load(std::memory_order_relaxed);
}

std::uint64_t grid_model_builds() {
    return model_builds().load(std::memory_order_relaxed);
}

bool create_context(std::string& error) {
    // `cudaSetDeviceFlags` initializes an uninitialized device with the
    // flags; `cudaFree(nullptr)` makes sure the context exists either way.
    // On a device already initialized the runtime overwrites the flags and
    // succeeds (#409); `cudaErrorSetOnActiveProcess` comes only from a
    // driver-API context current on the calling thread, which the warm-up's
    // own thread never has.
    return ok(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync), "create_context", error) &&
           ok(cudaFree(nullptr), "create_context", error);
}

double init_context_seconds(std::string& error) {
    const auto start = std::chrono::steady_clock::now();
    // `cudaFree(nullptr)` is the conventional no-op that forces the runtime
    // to create the primary context.
    if (!ok(cudaFree(nullptr), "init_context", error)) {
        return -1.0;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;

using BlockScan = cub::BlockScan<std::int32_t, kThreads>;
using BlockReduce = cub::BlockReduce<std::int32_t, kThreads>;

int grid_for(std::int64_t items) {
    constexpr std::int64_t kMaxBlocks = 4096;
    return static_cast<int>(
        std::clamp<std::int64_t>((items + kThreads - 1) / kThreads, 1, kMaxBlocks));
}

// Cell `p` of the CSC: its row's bounds and its coefficient's reciprocal.
__global__ void fill_cells(GridModelView m, double* lower, double* upper, double* inverse) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t p = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         p < m.nnz; p += stride) {
        const std::int32_t row = m.col_row[p];
        lower[p] = m.row_lower[row];
        upper[p] = m.row_upper[row];
        inverse[p] = 1.0 / m.col_value[p];
    }
}

// Column `v`'s gathered cells: the lengths of its rows, summed.
__global__ void column_work(GridModelView m, std::int64_t* work) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t v = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         v < m.ncol; v += stride) {
        std::int64_t cells = 0;
        for (std::int32_t p = m.col_start[v]; p < m.col_start[v + 1]; ++p) {
            const std::int32_t row = m.col_row[p];
            cells += m.row_start[row + 1] - m.row_start[row];
        }
        work[v] = cells;
    }
}

// The slice's segments, `offsets[i] = work_start[first + i] - work_start[first]`
// for `i <= count`.
__global__ void slice_offsets(const std::int64_t* work_start, std::int32_t first,
                              std::int32_t count, std::int32_t* offsets) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         i <= count; i += stride) {
        offsets[i] = static_cast<std::int32_t>(work_start[first + i] - work_start[first]);
    }
}

// One block per column of the slice: every column of every row the column
// is in, at the column's segment.  A chunk of the column's cells takes its
// rows' places by a block scan of their lengths, then a warp copies each
// row.
__global__ void gather(GridModelView m, std::int32_t first, const std::int32_t* offsets,
                       std::int32_t* keys) {
    __shared__ BlockScan::TempStorage scan;
    __shared__ std::int32_t place[kThreads];
    __shared__ std::int32_t row_of[kThreads];
    const std::int32_t v = first + static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t end = m.col_start[v + 1];
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    std::int32_t* out = keys + offsets[blockIdx.x];
    // 64-bit cursors: a chunk's step past the last cell must not wrap.
    for (std::int64_t chunk = m.col_start[v]; chunk < end; chunk += kThreads) {
        const std::int64_t p = chunk + threadIdx.x;
        std::int32_t row = 0;
        std::int32_t len = 0;
        if (p < end) {
            row = m.col_row[p];
            len = m.row_start[row + 1] - m.row_start[row];
        }
        std::int32_t at = 0;
        std::int32_t total = 0;
        BlockScan(scan).ExclusiveSum(len, at, total);
        place[threadIdx.x] = at;
        row_of[threadIdx.x] = row;
        __syncthreads();
        const auto cells =
            static_cast<std::int32_t>(min(static_cast<std::int64_t>(kThreads), end - chunk));
        for (std::int32_t c = warp; c < cells; c += kWarps) {
            const std::int64_t begin = m.row_start[row_of[c]];
            const std::int64_t stop = m.row_start[row_of[c] + 1];
            std::int32_t* to = out + place[c];
            for (std::int64_t q = begin + lane; q < stop; q += kWarp) {
                to[q - begin] = m.row_index[q];
            }
        }
        out += total;
        __syncthreads();
    }
}

// Whether sorted segment cell `k` starts a run, so it is a distinct column.
__device__ bool starts_run(const std::int32_t* keys, std::int64_t begin, std::int64_t k) {
    return k == begin || keys[k] != keys[k - 1];
}

// One block per column of the slice: its distinct columns, counted.
__global__ void count_distinct(const std::int32_t* keys, const std::int32_t* offsets,
                               std::int32_t first, std::int32_t* counts,
                               unsigned long long* total) {
    __shared__ BlockReduce::TempStorage reduce;
    const std::int32_t begin = offsets[blockIdx.x];
    const std::int32_t end = offsets[blockIdx.x + 1];
    std::int32_t distinct = 0;
    for (std::int64_t k = begin + static_cast<std::int64_t>(threadIdx.x); k < end; k += kThreads) {
        distinct += starts_run(keys, begin, k) ? 1 : 0;
    }
    const std::int32_t sum = BlockReduce(reduce).Sum(distinct);
    if (threadIdx.x == 0) {
        counts[first + static_cast<std::int32_t>(blockIdx.x)] = sum;
        atomicAdd(total, static_cast<unsigned long long>(sum));
    }
}

// One block per column of the slice: its distinct columns, ascending, at
// its table entries.
__global__ void write_distinct(const std::int32_t* keys, const std::int32_t* offsets,
                               std::int32_t first, const std::int32_t* rel_start,
                               std::int32_t* rel_col) {
    __shared__ BlockScan::TempStorage scan;
    const std::int32_t begin = offsets[blockIdx.x];
    const std::int32_t end = offsets[blockIdx.x + 1];
    std::int32_t* out = rel_col + rel_start[first + static_cast<std::int32_t>(blockIdx.x)];
    for (std::int64_t chunk = begin; chunk < end; chunk += kThreads) {
        const std::int64_t k = chunk + threadIdx.x;
        const std::int32_t flag = k < end && starts_run(keys, begin, k) ? 1 : 0;
        std::int32_t at = 0;
        std::int32_t total = 0;
        BlockScan(scan).ExclusiveSum(flag, at, total);
        if (flag != 0) {
            out[at] = keys[k];
        }
        out += total;
        __syncthreads();
    }
}

bool launched(const char* what, std::string& error) {
    return ok(cudaGetLastError(), what, error);
}

// A run of columns whose gathered cells the build sorts together.
struct Slice {
    std::int32_t first;
    std::int32_t count;
    std::int64_t cells;
};

// The related-variable table's build, both passes.
class RelatedBuild {
public:
    RelatedBuild(const GridModelView& m, std::int64_t slice_cells, std::int64_t max_work,
                 const std::function<bool()>& stopped, GridModel::Impl& out)
        : m_(m),
          slice_cells_(std::max<std::int64_t>(slice_cells, 1)),
          max_work_(max_work),
          stopped_(stopped),
          out_(out) {}

    enum class Result : std::uint8_t { kBuilt, kNone, kStopped, kFailed };

    // Within `cap` bytes, scratch included.
    Result run(std::uint64_t cap, std::string& error) {
        const auto ncol = static_cast<std::size_t>(m_.ncol);
        if (m_.nnz == 0) {
            // No column is related to any: every offset 0.
            const std::vector<std::int32_t> zeros(ncol + 1, 0);
            if ((ncol + 1) * sizeof(std::int32_t) > cap) {
                return Result::kNone;
            }
            return out_.rel_start.assign(zeros.data(), zeros.size(), "grid related: offsets", error)
                       ? Result::kBuilt
                       : Result::kFailed;
        }
        Result result = Result::kBuilt;
        if (!plan(cap, error, result)) {
            return result;
        }
        std::uint64_t cells = 0;
        if (!count(cells, error, result) || !offsets(cells, error, result) ||
            !write(error, result)) {
            return result;
        }
        out_.related_cells = static_cast<std::int64_t>(cells);
        return Result::kBuilt;
    }

private:
    static constexpr std::size_t kInt = sizeof(std::int32_t);

    // The slices and the scratch they need; false with `result` set when
    // the scratch and the offsets alone pass `cap`, when a pass's work
    // passes `max_work_`, when a slice passes 32-bit indices, or on a
    // failure.
    bool plan(std::uint64_t cap, std::string& error, Result& result) {
        const auto ncol = static_cast<std::size_t>(m_.ncol);
        std::size_t work_scan_bytes = 0;
        if (!ok(cub::DeviceScan::ExclusiveSum(nullptr, work_scan_bytes,
                                              static_cast<const std::int64_t*>(nullptr),
                                              static_cast<std::int64_t*>(nullptr), ncol + 1),
                "grid related: work scan", error)) {
            return fail(result);
        }
        work_scan_bytes = std::max<std::size_t>(work_scan_bytes, 1);
        // The plan's own buffers, priced before they are allocated: each
        // column's work, its starts and the scan's temporary storage.
        if ((2 * (ncol + 1) * sizeof(std::int64_t)) + work_scan_bytes > cap) {
            result = Result::kNone;
            return false;
        }
        std::vector<std::int64_t> work_host(ncol + 1, 0);
        {
            DeviceBuffer<std::int64_t> work;
            std::size_t scan_bytes = work_scan_bytes;
            if (!work.allocate(ncol + 1, "grid related: work", error) ||
                !work_start_.allocate(ncol + 1, "grid related: work starts", error) ||
                !ok(cudaMemset(work.get(), 0, (ncol + 1) * sizeof(std::int64_t)),
                    "grid related: work", error)) {
                return fail(result);
            }
            column_work<<<grid_for(m_.ncol), kThreads>>>(m_, work.get());
            DeviceBuffer<std::uint8_t> temp;
            if (!launched("grid related: column work", error) ||
                !temp.allocate(work_scan_bytes, "grid related: work scan", error) ||
                !ok(cub::DeviceScan::ExclusiveSum(temp.get(), scan_bytes, work.get(),
                                                  work_start_.get(), ncol + 1),
                    "grid related: work scan", error) ||
                !ok(cudaMemcpy(work_host.data(), work_start_.get(),
                               (ncol + 1) * sizeof(std::int64_t), cudaMemcpyDeviceToHost),
                    "grid related: work starts", error)) {
                return fail(result);
            }
        }
        // The pass's work, before any slice: `work[ncol]` is 0, so the
        // scan's last start is the total.
        if (work_host[ncol] > max_work_) {
            result = Result::kNone;
            return false;
        }
        // Greedy slices: a column joins the slice unless that takes it past
        // `slice_cells_`; a column past it alone is a slice of its own.
        std::int64_t widest = 0;
        for (std::int32_t v = 0; v < m_.ncol;) {
            Slice slice{.first = v, .count = 0, .cells = 0};
            while (v < m_.ncol) {
                const std::int64_t cells = work_host[v + 1] - work_host[v];
                if (slice.count > 0 && slice.cells + cells > slice_cells_) {
                    break;
                }
                slice.cells += cells;
                ++slice.count;
                ++v;
            }
            widest = std::max(widest, slice.cells);
            slices_.push_back(slice);
        }
        // A slice's cells are indexed by 32 bits, and the table's too.
        if (widest > std::numeric_limits<std::int32_t>::max()) {
            result = Result::kNone;
            return false;
        }
        std::int64_t most_segments = 0;
        for (const Slice& slice : slices_) {
            most_segments = std::max<std::int64_t>(most_segments, slice.count);
        }
        std::size_t sort_bytes = 0;
        std::size_t scan_bytes = 0;
        if (!ok(cub::DeviceSegmentedSort::SortKeys(
                    nullptr, sort_bytes, static_cast<const std::int32_t*>(nullptr),
                    static_cast<std::int32_t*>(nullptr), widest, most_segments,
                    static_cast<const std::int32_t*>(nullptr),
                    static_cast<const std::int32_t*>(nullptr)),
                "grid related: sort", error) ||
            !ok(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes,
                                              static_cast<const std::int32_t*>(nullptr),
                                              static_cast<std::int32_t*>(nullptr), ncol + 1),
                "grid related: offsets scan", error)) {
            return fail(result);
        }
        // At least the plan's scan, so `fixed` below is at least the plan's
        // peak: the work the plan frees is the counts' and the table
        // offsets' size together.
        temp_bytes_ = std::max<std::size_t>({sort_bytes, scan_bytes, work_scan_bytes});
        // The work starts, the gathered and the sorted cells, the segment
        // offsets, the counts and the sort's temporary storage; then the
        // table's own offsets.
        const std::uint64_t scratch = ((ncol + 1) * sizeof(std::int64_t)) +
                                      (2 * static_cast<std::uint64_t>(widest) * kInt) +
                                      ((static_cast<std::uint64_t>(most_segments) + 1) * kInt) +
                                      ((ncol + 1) * kInt) + temp_bytes_;
        out_.related_scratch_bytes = scratch;
        const std::uint64_t fixed = scratch + ((ncol + 1) * kInt);
        if (fixed > cap) {
            result = Result::kNone;
            return false;
        }
        max_cells_ =
            std::min<std::uint64_t>((cap - fixed) / kInt, std::numeric_limits<std::int32_t>::max());
        if (!keys_.allocate(static_cast<std::size_t>(widest), "grid related: cells", error) ||
            !sorted_.allocate(static_cast<std::size_t>(widest), "grid related: sorted cells",
                              error) ||
            !segments_.allocate(static_cast<std::size_t>(most_segments) + 1,
                                "grid related: segments", error) ||
            !counts_.allocate(ncol + 1, "grid related: counts", error) ||
            !temp_.allocate(temp_bytes_, "grid related: temporary", error) ||
            !total_.allocate(1, "grid related: total", error) ||
            !ok(cudaMemset(counts_.get(), 0, (ncol + 1) * kInt), "grid related: counts", error) ||
            !ok(cudaMemset(total_.get(), 0, sizeof(unsigned long long)), "grid related: total",
                error)) {
            return fail(result);
        }
        return true;
    }

    // The stop predicate, looked at before each slice of either pass;
    // false with `result` set once it says stop.
    bool look(Result& result) {
        if (stopped_ && stopped_()) {
            result = Result::kStopped;
            return false;
        }
        ++out_.related_slices;
        return true;
    }

    // `slice`'s cells gathered and sorted into `sorted_`, its segments in
    // `segments_`; false with `result` set on a stop or a failure.
    bool sort(const Slice& slice, std::string& error, Result& result) {
        if (!look(result)) {
            return false;
        }
        slice_offsets<<<grid_for(slice.count + 1), kThreads>>>(work_start_.get(), slice.first,
                                                               slice.count, segments_.get());
        if (!launched("grid related: segments", error)) {
            return fail(result);
        }
        gather<<<slice.count, kThreads>>>(m_, slice.first, segments_.get(), keys_.get());
        std::size_t bytes = temp_bytes_;
        if (!launched("grid related: gather", error) ||
            !ok(cub::DeviceSegmentedSort::SortKeys(temp_.get(), bytes, keys_.get(), sorted_.get(),
                                                   slice.cells, slice.count, segments_.get(),
                                                   segments_.get() + 1),
                "grid related: sort", error)) {
            return fail(result);
        }
        return true;
    }

    // Pass 1: every column's distinct related columns, counted into
    // `cells`; false with `result` set once the total passes the cap.
    bool count(std::uint64_t& cells, std::string& error, Result& result) {
        for (const Slice& slice : slices_) {
            if (!sort(slice, error, result)) {
                return false;
            }
            count_distinct<<<slice.count, kThreads>>>(sorted_.get(), segments_.get(), slice.first,
                                                      counts_.get(), total_.get());
            unsigned long long total = 0;
            if (!launched("grid related: count", error) ||
                !ok(cudaMemcpy(&total, total_.get(), sizeof(total), cudaMemcpyDeviceToHost),
                    "grid related: total", error)) {
                return fail(result);
            }
            if (total > max_cells_) {
                result = Result::kNone;
                return false;
            }
            cells = total;
        }
        return true;
    }

    // The table's offsets from the counts, and its cells allocated.
    bool offsets(std::uint64_t cells, std::string& error, Result& result) {
        const auto ncol = static_cast<std::size_t>(m_.ncol);
        std::size_t bytes = temp_bytes_;
        if (!out_.rel_start.allocate(ncol + 1, "grid related: offsets", error) ||
            !ok(cub::DeviceScan::ExclusiveSum(temp_.get(), bytes, counts_.get(),
                                              out_.rel_start.get(), ncol + 1),
                "grid related: offsets scan", error) ||
            !out_.rel_col.allocate(static_cast<std::size_t>(cells), "grid related: cells", error)) {
            return fail(result);
        }
        return true;
    }

    // Pass 2: the distinct columns written.  With one slice, pass 1's
    // sorted cells are still in place.  Each slice is waited for before
    // the next look, as pass 1's total read waits, so a stop is seen within
    // one slice: CUB's sort need not wait on its own.
    bool write(std::string& error, Result& result) {
        for (const Slice& slice : slices_) {
            if (slices_.size() > 1 ? !sort(slice, error, result) : !look(result)) {
                return false;
            }
            write_distinct<<<slice.count, kThreads>>>(sorted_.get(), segments_.get(), slice.first,
                                                      out_.rel_start.get(), out_.rel_col.get());
            if (!launched("grid related: write", error) ||
                !ok(cudaDeviceSynchronize(), "grid related: write", error)) {
                return fail(result);
            }
        }
        return true;
    }

    static bool fail(Result& result) {
        result = Result::kFailed;
        return false;
    }

    const GridModelView& m_;
    std::int64_t slice_cells_;
    std::int64_t max_work_;
    const std::function<bool()>& stopped_;
    GridModel::Impl& out_;
    std::vector<Slice> slices_;
    std::uint64_t max_cells_ = 0;
    std::size_t temp_bytes_ = 0;
    DeviceBuffer<std::int64_t> work_start_;
    DeviceBuffer<std::int32_t> keys_, sorted_, segments_, counts_;
    DeviceBuffer<std::uint8_t> temp_;
    DeviceBuffer<unsigned long long> total_;
};

}  // namespace

std::unique_ptr<GridModel> GridModel::build(const GridModelData& host,
                                            const GridClimber::Options& options, std::string& error,
                                            std::uint64_t max_related_bytes,
                                            std::int64_t slice_cells,
                                            const std::function<bool()>& stopped,
                                            std::int64_t max_related_work) {
    const auto ncol = static_cast<std::size_t>(host.ncol);
    const auto nrow = static_cast<std::size_t>(host.nrow);
    const auto nnz = static_cast<std::size_t>(host.nnz);
    const auto nbin = static_cast<std::size_t>(host.nbin);

    // The fit, before any allocation: the model and its climbers, then the
    // margin; the table gets what remains.
    std::size_t free = 0;
    std::size_t total = 0;
    if (!ok(cudaMemGetInfo(&free, &total), "grid model: memory", error)) {
        return nullptr;
    }
    const std::uint64_t model = GridClimber::device_bytes(host.ncol, host.nrow, host.nnz, options);
    const std::uint64_t need = model > std::numeric_limits<std::uint64_t>::max() - kGridMemoryMargin
                                   ? std::numeric_limits<std::uint64_t>::max()
                                   : model + kGridMemoryMargin;
    if (need > free) {
        const std::string bytes = model == std::numeric_limits<std::uint64_t>::max()
                                      ? std::string("more than any device's")
                                      : std::to_string(model);
        error = "grid model: needs " + bytes + " bytes for the model and " +
                std::to_string(options.climbers) + " climber(s) plus a " +
                std::to_string(kGridMemoryMargin) + "-byte margin, " + std::to_string(free) +
                " free";
        return nullptr;
    }
    const std::uint64_t related_cap = std::min<std::uint64_t>(free - need, max_related_bytes);

    std::vector<std::int32_t> obj_cols;
    for (std::int32_t j = 0; j < host.ncol; ++j) {
        if (host.col_cost[j] != 0.0) {
            obj_cols.push_back(j);
        }
    }
    auto impl = std::make_unique<Impl>();
    const bool uploaded =
        impl->row_start.assign(host.row_start, nrow + 1, "grid model: row_start", error) &&
        impl->row_index.assign(host.row_index, nnz, "grid model: row_index", error) &&
        impl->row_value.assign(host.row_value, nnz, "grid model: row_value", error) &&
        impl->col_start.assign(host.col_start, ncol + 1, "grid model: col_start", error) &&
        impl->col_row.assign(host.col_row, nnz, "grid model: col_row", error) &&
        impl->col_value.assign(host.col_value, nnz, "grid model: col_value", error) &&
        impl->row_lower.assign(host.row_lower, nrow, "grid model: row_lower", error) &&
        impl->row_upper.assign(host.row_upper, nrow, "grid model: row_upper", error) &&
        impl->col_lower.assign(host.col_lower, ncol, "grid model: col_lower", error) &&
        impl->col_upper.assign(host.col_upper, ncol, "grid model: col_upper", error) &&
        impl->col_cost.assign(host.col_cost, ncol, "grid model: col_cost", error) &&
        impl->col_is_int.assign(host.col_is_int, ncol, "grid model: col_is_int", error) &&
        impl->col_is_bin.assign(host.col_is_bin, ncol, "grid model: col_is_bin", error) &&
        impl->bin_cols.assign(host.bin_cols, nbin, "grid model: bin_cols", error) &&
        impl->nonbin_cols.assign(host.nonbin_cols, ncol - nbin, "grid model: nonbin_cols", error) &&
        impl->obj_cols.assign(obj_cols.data(), obj_cols.size(), "grid model: obj_cols", error) &&
        impl->cell_lower.allocate(nnz, "grid model: cell_lower", error) &&
        impl->cell_upper.allocate(nnz, "grid model: cell_upper", error) &&
        impl->cell_inverse.allocate(nnz, "grid model: cell_inverse", error);
    if (!uploaded) {
        return nullptr;
    }
    model_builds().fetch_add(1, std::memory_order_relaxed);
    for (std::size_t j = 0; j < ncol; ++j) {
        impl->max_degree = std::max(impl->max_degree, host.col_start[j + 1] - host.col_start[j]);
    }
    GridModelView& view = impl->view;
    view = GridModelView{
        .equality_tol = host.equality_tol,
        .violation_tol = host.violation_tol,
        .ncol = host.ncol,
        .nrow = host.nrow,
        .nnz = host.nnz,
        .row_start = impl->row_start.get(),
        .row_index = impl->row_index.get(),
        .row_value = impl->row_value.get(),
        .col_start = impl->col_start.get(),
        .col_row = impl->col_row.get(),
        .col_value = impl->col_value.get(),
        .row_lower = impl->row_lower.get(),
        .row_upper = impl->row_upper.get(),
        .col_lower = impl->col_lower.get(),
        .col_upper = impl->col_upper.get(),
        .col_cost = impl->col_cost.get(),
        .col_is_int = impl->col_is_int.get(),
        .col_is_bin = impl->col_is_bin.get(),
        .nbin = host.nbin,
        .bin_cols = impl->bin_cols.get(),
        .nonbin_cols = impl->nonbin_cols.get(),
        .nobj = static_cast<std::int32_t>(obj_cols.size()),
        .obj_cols = impl->obj_cols.get(),
        .cell_lower = impl->cell_lower.get(),
        .cell_upper = impl->cell_upper.get(),
        .cell_inverse = impl->cell_inverse.get(),
        .rel_start = nullptr,
        .rel_col = nullptr,
    };
    if (nnz > 0) {
        fill_cells<<<grid_for(host.nnz), kThreads>>>(
            view, impl->cell_lower.get(), impl->cell_upper.get(), impl->cell_inverse.get());
        if (!launched("grid model: cells", error)) {
            return nullptr;
        }
    }
    // The uploads and the cells done, so the table's seconds are its own.
    if (!ok(cudaDeviceSynchronize(), "grid model: cells", error)) {
        return nullptr;
    }

    const auto start = std::chrono::steady_clock::now();
    RelatedBuild::Result built = RelatedBuild::Result::kNone;
    {
        RelatedBuild related(view, slice_cells, max_related_work, stopped, *impl);
        built = related.run(related_cap, error);
    }
    impl->related_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    switch (built) {
        case RelatedBuild::Result::kFailed:
            return nullptr;
        case RelatedBuild::Result::kStopped:
            error.clear();
            return nullptr;
        case RelatedBuild::Result::kNone:
            // Decided before the table's own arrays are allocated, so no
            // partial table is left.
            break;
        case RelatedBuild::Result::kBuilt:
            view.rel_start = impl->rel_start.get();
            view.rel_col = impl->rel_col.get();
            break;
    }
    if (!ok(cudaDeviceSynchronize(), "grid model: build", error)) {
        return nullptr;
    }
    return std::unique_ptr<GridModel>(new GridModel(std::move(impl)));
}

GridModel::GridModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GridModel::~GridModel() = default;

std::int32_t GridModel::ncol() const {
    return impl_->view.ncol;
}
std::int32_t GridModel::nrow() const {
    return impl_->view.nrow;
}
std::int64_t GridModel::nnz() const {
    return impl_->view.nnz;
}
std::int32_t GridModel::max_degree() const {
    return impl_->max_degree;
}
bool GridModel::has_related_table() const {
    return impl_->view.rel_start != nullptr;
}
std::int64_t GridModel::related_cells() const {
    return impl_->related_cells;
}
std::uint64_t GridModel::related_bytes() const {
    if (!has_related_table()) {
        return 0;
    }
    return (static_cast<std::uint64_t>(impl_->view.ncol) + 1 +
            static_cast<std::uint64_t>(impl_->related_cells)) *
           sizeof(std::int32_t);
}
double GridModel::related_seconds() const {
    return impl_->related_seconds;
}
std::int64_t GridModel::related_slices() const {
    return impl_->related_slices;
}
std::uint64_t GridModel::related_scratch_bytes() const {
    return impl_->related_scratch_bytes;
}

namespace {

template <typename T>
bool copy_back(const T* device, std::size_t count, std::vector<T>& out, const char* what,
               std::string& error) {
    out.resize(count);
    return count == 0 ||
           ok(cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), what,
              error);
}

}  // namespace

bool GridModel::download(Arrays& out, std::string& error) const {
    const GridModelView& m = impl_->view;
    const auto ncol = static_cast<std::size_t>(m.ncol);
    const auto nrow = static_cast<std::size_t>(m.nrow);
    const auto nnz = static_cast<std::size_t>(m.nnz);
    const auto nbin = static_cast<std::size_t>(m.nbin);
    const auto cells = static_cast<std::size_t>(impl_->related_cells);
    const std::size_t starts = has_related_table() ? ncol + 1 : 0;
    return copy_back(m.row_start, nrow + 1, out.row_start, "download: row_start", error) &&
           copy_back(m.row_index, nnz, out.row_index, "download: row_index", error) &&
           copy_back(m.row_value, nnz, out.row_value, "download: row_value", error) &&
           copy_back(m.col_start, ncol + 1, out.col_start, "download: col_start", error) &&
           copy_back(m.col_row, nnz, out.col_row, "download: col_row", error) &&
           copy_back(m.col_value, nnz, out.col_value, "download: col_value", error) &&
           copy_back(m.row_lower, nrow, out.row_lower, "download: row_lower", error) &&
           copy_back(m.row_upper, nrow, out.row_upper, "download: row_upper", error) &&
           copy_back(m.col_lower, ncol, out.col_lower, "download: col_lower", error) &&
           copy_back(m.col_upper, ncol, out.col_upper, "download: col_upper", error) &&
           copy_back(m.col_cost, ncol, out.col_cost, "download: col_cost", error) &&
           copy_back(m.col_is_int, ncol, out.col_is_int, "download: col_is_int", error) &&
           copy_back(m.col_is_bin, ncol, out.col_is_bin, "download: col_is_bin", error) &&
           copy_back(m.bin_cols, nbin, out.bin_cols, "download: bin_cols", error) &&
           copy_back(m.nonbin_cols, ncol - nbin, out.nonbin_cols, "download: nonbin_cols", error) &&
           copy_back(m.cell_lower, nnz, out.cell_lower, "download: cell_lower", error) &&
           copy_back(m.cell_upper, nnz, out.cell_upper, "download: cell_upper", error) &&
           copy_back(m.cell_inverse, nnz, out.cell_inverse, "download: cell_inverse", error) &&
           copy_back(m.rel_start, starts, out.rel_start, "download: rel_start", error) &&
           copy_back(m.rel_col, has_related_table() ? cells : 0, out.rel_col, "download: rel_col",
                     error);
}

}  // namespace gpu_fj
