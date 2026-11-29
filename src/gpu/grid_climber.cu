#include "grid_climber.h"
#include "grid_internal.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

// The grid climber (#393, part 2b-i of #318): each climber's state, its
// `seed`, the full LHS recompute and the candidate scoring, in feasibility
// mode.  Selection, apply and the run come with #394, local minima, the
// best point and the counters with #395.  Technique after cuOpt's GPU FJ
// (the design note on #315, sections 3-5); no code copied.
//
// Readings taken here, beyond the design note:
//   - A side is violated past `violation_tol` and robust (the bonus's
//     `lhs < rhs - tol`) below minus it; the MTM's integer rounding uses
//     `equality_tol`.
//   - An MTM value moves up with `ceil(x + delta - tol)` and down with
//     `floor(x + delta + tol)`, the rounding that reaches the side, then is
//     clamped to the column's bounds (`objective = false`); a value equal to
//     `x` is no candidate.
//   - A climber's first `seed` resets its weights whatever `keep_weights`
//     says: there are none to keep.
//   - The MTM value and a move's new LHS are explicit `fma`s (the build
//     contracts nothing itself, `--fmad=false`), one rounding each, as a
//     host recomputation writes them with `std::fma`.

namespace gpu_fj {

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;
// Columns and rows per climber are padded to this many elements, so each
// climber's arrays start 128-byte aligned (the design note, section 3).
constexpr std::int64_t kPad = 32;
constexpr std::int64_t kNoScore = GridClimber::State::kNoMove;

std::int64_t padded(std::int64_t count) {
    return (count + kPad - 1) / kPad * kPad;
}
std::int64_t words(std::int64_t bits) {
    return padded((bits + kWarp - 1) / kWarp);
}

int grid_for(std::int64_t blocks) {
    constexpr std::int64_t kMaxBlocks = 65535;
    return static_cast<int>(std::clamp<std::int64_t>(blocks, 1, kMaxBlocks));
}

struct Score {
    std::int64_t base;
    std::int64_t bonus;
};

struct ScoreSum {
    __device__ Score operator()(const Score& a, const Score& b) const {
        return {a.base + b.base, a.bonus + b.bonus};
    }
};

// Every climber's arrays, climber-major: climber `k`'s column array starts
// at `k * col_stride`, its row array at `k * row_stride`, its bitmaps at
// `k * col_words` and `k * row_words`.
struct Climbers {
    std::int64_t col_stride;
    std::int64_t row_stride;
    std::int64_t col_words;
    std::int64_t row_words;
    double* x;
    double* cand_delta;
    std::int64_t* cand_base;
    std::int64_t* cand_bonus;
    std::uint32_t* refresh;
    double* lhs;
    double* lhs_comp;
    std::int32_t* weight_left;
    std::int32_t* weight_right;
    std::int32_t* violated;
    std::int32_t* violated_pos;
    std::uint32_t* violated_bits;
    std::int32_t* violated_count;
};

__device__ bool bit(const std::uint32_t* bits, std::int32_t i) {
    return ((bits[i / kWarp] >> static_cast<unsigned>(i % kWarp)) & 1U) != 0;
}

__device__ bool violated_side(double lhs, double lo, double hi, double tol) {
    return lhs > hi + tol || lhs < lo - tol;
}

// One side's `{base, bonus}` as the design note's section 5 has it, the
// side written as `excess <= 0`: `old_excess` before the move, `new_excess`
// after, `w` its weight.
__device__ Score side_score(double old_excess, double new_excess, std::int64_t w, double tol) {
    const bool was = old_excess > tol;
    const bool is = new_excess > tol;
    Score s{0, 0};
    if (was && !is) {
        s.base = w;
    } else if (!was && is) {
        s.base = -w;
    } else if (was && is) {
        if (new_excess < old_excess) {
            s.base = w / 2;
        } else if (new_excess > old_excess) {
            s.base = -(w / 2);
        }
    }
    const bool was_robust = old_excess < -tol;
    const bool is_robust = new_excess < -tol;
    if (is_robust && !was_robust) {
        s.bonus = w;
    } else if (was_robust && !is_robust) {
        s.bonus = -w;
    }
    return s;
}

// Each row's LHS from the point, a warp per row in a fixed order: each lane
// sums its stride with Kahan compensation, then the lanes' pairs combine
// down a fixed shuffle tree with an exact two-sum, so the result is the
// same on every run.  `lhs - lhs_comp` is the compensated sum.
__global__ void recompute_lhs(GridModelView m, Climbers c, std::int32_t first) {
    const std::int64_t k = first + blockIdx.y;
    const double* x = c.x + (k * c.col_stride);
    const auto lane = static_cast<std::int32_t>(threadIdx.x % kWarp);
    const std::int64_t warps = static_cast<std::int64_t>(gridDim.x) * kWarps;
    for (std::int64_t r = (static_cast<std::int64_t>(blockIdx.x) * kWarps) + (threadIdx.x / kWarp);
         r < m.nrow; r += warps) {
        double s = 0.0;
        double comp = 0.0;
        // 64-bit, so a lane's step past a row ending near `INT32_MAX` cells
        // does not wrap.
        for (std::int64_t p = std::int64_t{m.row_start[r]} + lane; p < m.row_start[r + 1];
             p += kWarp) {
            const double y = (m.row_value[p] * x[m.row_index[p]]) - comp;
            const double t = s + y;
            comp = (t - s) - y;
            s = t;
        }
        for (int offset = kWarp / 2; offset > 0; offset /= 2) {
            const double s2 = __shfl_down_sync(0xffffffffU, s, offset);
            const double c2 = __shfl_down_sync(0xffffffffU, comp, offset);
            const double t = s + s2;
            const double z = t - s;
            const double e = (s - (t - z)) + (s2 - z);
            comp = comp + c2 - e;
            s = t;
        }
        if (lane == 0) {
            c.lhs[(k * c.row_stride) + r] = s;
            c.lhs_comp[(k * c.row_stride) + r] = comp;
        }
    }
}

using BlockScan = cub::BlockScan<std::int32_t, kThreads>;

// The violated set from the LHS, a block per climber: the list in row
// order, each row's position in it (-1 when satisfied), and the bitmap.
__global__ void rebuild_violated(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ BlockScan::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    const double* lhs = c.lhs + (k * c.row_stride);
    std::int32_t* list = c.violated + (k * c.row_stride);
    std::int32_t* pos = c.violated_pos + (k * c.row_stride);
    std::uint32_t* bits = c.violated_bits + (k * c.row_words);
    std::int32_t count = 0;
    for (std::int64_t tile = 0; tile < m.nrow; tile += kThreads) {
        const std::int64_t r = tile + threadIdx.x;
        const std::int32_t flag =
            r < m.nrow && violated_side(lhs[r], m.row_lower[r], m.row_upper[r], m.violation_tol)
                ? 1
                : 0;
        const unsigned word = __ballot_sync(0xffffffffU, flag != 0);
        if (threadIdx.x % kWarp == 0 && r < m.nrow) {
            bits[r / kWarp] = word;
        }
        std::int32_t at = 0;
        std::int32_t total = 0;
        BlockScan(tmp).ExclusiveSum(flag, at, total);
        if (r < m.nrow) {
            pos[r] = flag != 0 ? count + at : -1;
            if (flag != 0) {
                list[count + at] = static_cast<std::int32_t>(r);
            }
        }
        count += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        c.violated_count[k] = count;
    }
}

__global__ void fill_weights(Climbers c, std::int32_t k, std::int32_t nrow, std::int32_t w) {
    for (std::int64_t r = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         r < nrow; r += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        c.weight_left[(k * c.row_stride) + r] = w;
        c.weight_right[(k * c.row_stride) + r] = w;
    }
}

// Flags every column of climber `k` for the next refresh.
__global__ void mark_all(Climbers c, std::int32_t k, std::int32_t ncol) {
    const std::int64_t n = (static_cast<std::int64_t>(ncol) + kWarp - 1) / kWarp;
    for (std::int64_t w = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; w < n;
         w += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t rest = ncol - (w * kWarp);
        c.refresh[(k * c.col_words) + w] =
            rest >= kWarp ? 0xffffffffU : ((1U << static_cast<unsigned>(rest)) - 1U);
    }
}

using BlockReduce = cub::BlockReduce<Score, kThreads>;

// Candidate `value` for column `j` scored over the column's every cell:
// each finite side of each of its rows (`side_score`).  Valid on thread 0.
__device__ Score score_candidate(const GridModelView& m, const double* lhs,
                                 const std::int32_t* weight_left, const std::int32_t* weight_right,
                                 std::int32_t j, double delta, BlockReduce::TempStorage& tmp) {
    Score s{0, 0};
    for (std::int64_t p = std::int64_t{m.col_start[j]} + threadIdx.x; p < m.col_start[j + 1];
         p += kThreads) {
        const std::int32_t r = m.col_row[p];
        const double old_lhs = lhs[r];
        const double new_lhs = fma(m.col_value[p], delta, old_lhs);
        if (m.cell_upper[p] < INFINITY) {
            const Score t = side_score(old_lhs - m.cell_upper[p], new_lhs - m.cell_upper[p],
                                       weight_right[r], m.violation_tol);
            s.base += t.base;
            s.bonus += t.bonus;
        }
        if (m.cell_lower[p] > -INFINITY) {
            const Score t = side_score(m.cell_lower[p] - old_lhs, m.cell_lower[p] - new_lhs,
                                       weight_left[r], m.violation_tol);
            s.base += t.base;
            s.bonus += t.bonus;
        }
    }
    return BlockReduce(tmp).Reduce(s, ScoreSum{});
}

// The MTM value of column `j` for its violated cell `p`: the value that
// brings the cell's row to its violated side, rounded on an integer column
// and clamped to the bounds.
__device__ double mtm_value(const GridModelView& m, double lhs, std::int32_t j, std::int32_t p,
                            double x) {
    const double target =
        lhs > m.cell_upper[p] + m.violation_tol ? m.cell_upper[p] : m.cell_lower[p];
    double v = fma(target - lhs, m.cell_inverse[p], x);
    if (m.col_is_int[j] != 0) {
        v = (target - lhs) * m.cell_inverse[p] > 0.0 ? ceil(v - m.equality_tol)
                                                     : floor(v + m.equality_tol);
    }
    return fmin(fmax(v, m.col_lower[j]), m.col_upper[j]);
}

// A block per flagged column: its candidates (the flip of a binary column
// at an integral value, else one MTM value per violated row), each scored
// over the column, the best kept, ties to the smaller value.  A column with
// no candidate keeps delta 0 and the `kNoScore` score.
__global__ void __launch_bounds__(kThreads)
    refresh_candidates(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ BlockReduce::TempStorage tmp;
    __shared__ Score best;
    __shared__ double best_value;
    const std::int64_t k = first + blockIdx.y;
    std::uint32_t* refresh = c.refresh + (k * c.col_words);
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::int32_t* weight_left = c.weight_left + (k * c.row_stride);
    const std::int32_t* weight_right = c.weight_right + (k * c.row_stride);
    const std::uint32_t* vbits = c.violated_bits + (k * c.row_words);
    for (std::int32_t j = static_cast<std::int32_t>(blockIdx.x); j < m.ncol;
         j += static_cast<std::int32_t>(gridDim.x)) {
        if (!bit(refresh, j)) {
            continue;
        }
        const double x = c.x[(k * c.col_stride) + j];
        if (threadIdx.x == 0) {
            best = {kNoScore, kNoScore};
            best_value = x;
        }
        __syncthreads();
        const auto consider = [&](double v) {
            if (v == x) {
                return;
            }
            const double delta = v - x;
            const Score s = score_candidate(m, lhs, weight_left, weight_right, j, delta, tmp);
            if (threadIdx.x == 0 &&
                (s.base > best.base || (s.base == best.base && s.bonus > best.bonus) ||
                 (s.base == best.base && s.bonus == best.bonus && v < best_value))) {
                best = s;
                best_value = v;
            }
            __syncthreads();
        };
        if (m.col_is_bin[j] != 0 && (x == 0.0 || x == 1.0)) {
            consider(1.0 - x);
        } else {
            for (std::int32_t p = m.col_start[j]; p < m.col_start[j + 1]; ++p) {
                const std::int32_t r = m.col_row[p];
                if (bit(vbits, r)) {
                    consider(mtm_value(m, lhs[r], j, p, x));
                }
            }
        }
        if (threadIdx.x == 0) {
            c.cand_base[(k * c.col_stride) + j] = best.base;
            c.cand_bonus[(k * c.col_stride) + j] = best.bonus;
            c.cand_delta[(k * c.col_stride) + j] = best.base == kNoScore ? 0.0 : best_value - x;
            atomicAnd(&refresh[j / kWarp], ~(1U << static_cast<unsigned>(j % kWarp)));
        }
        __syncthreads();
    }
}

}  // namespace

struct GridClimber::Impl {
    const GridModelView* model = nullptr;
    Options options;
    cudaStream_t stream = nullptr;
    Climbers view{};
    DeviceBuffer<double> x, cand_delta, lhs, lhs_comp;
    DeviceBuffer<std::int64_t> cand_base, cand_bonus;
    DeviceBuffer<std::uint32_t> refresh, violated_bits;
    DeviceBuffer<std::int32_t> weight_left, weight_right, violated, violated_pos, violated_count;
    // Per climber: whether its last `seed` succeeded, and whether its
    // weights hold values to keep.
    std::vector<std::uint8_t> seeded, weighted;
    double target_objective = std::numeric_limits<double>::infinity();
    // Any thread may set it (`request_stop`); #394's step reads it.
    std::atomic<bool> stop_requested{false};

    ~Impl() {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }
    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    bool allocate(std::string& error) {
        const GridModelView& m = *model;
        const auto cl = static_cast<std::size_t>(options.climbers);
        view.col_stride = padded(m.ncol);
        view.row_stride = padded(m.nrow);
        view.col_words = words(m.ncol);
        view.row_words = words(m.nrow);
        const std::size_t cols = cl * static_cast<std::size_t>(view.col_stride);
        const std::size_t rows = cl * static_cast<std::size_t>(view.row_stride);
        const char* what = "grid climber: cudaMalloc";
        if (!x.allocate(cols, what, error) || !cand_delta.allocate(cols, what, error) ||
            !cand_base.allocate(cols, what, error) || !cand_bonus.allocate(cols, what, error) ||
            !refresh.allocate(cl * static_cast<std::size_t>(view.col_words), what, error) ||
            !lhs.allocate(rows, what, error) || !lhs_comp.allocate(rows, what, error) ||
            !weight_left.allocate(rows, what, error) || !weight_right.allocate(rows, what, error) ||
            !violated.allocate(rows, what, error) || !violated_pos.allocate(rows, what, error) ||
            !violated_bits.allocate(cl * static_cast<std::size_t>(view.row_words), what, error) ||
            !violated_count.allocate(cl, what, error)) {
            return false;
        }
        view.x = x.get();
        view.cand_delta = cand_delta.get();
        view.cand_base = cand_base.get();
        view.cand_bonus = cand_bonus.get();
        view.refresh = refresh.get();
        view.lhs = lhs.get();
        view.lhs_comp = lhs_comp.get();
        view.weight_left = weight_left.get();
        view.weight_right = weight_right.get();
        view.violated = violated.get();
        view.violated_pos = violated_pos.get();
        view.violated_bits = violated_bits.get();
        view.violated_count = violated_count.get();
        seeded.assign(cl, 0);
        weighted.assign(cl, 0);
        return ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "grid climber: cudaStreamCreateWithFlags", error);
    }

    // Climber `k`'s LHS and violated set from its point, and every one of
    // its candidates.
    bool recompute(std::int32_t k, std::string& error) {
        const GridModelView& m = *model;
        if (m.nrow > 0) {
            recompute_lhs<<<dim3(grid_for((m.nrow + kWarps - 1) / kWarps), 1), kThreads, 0,
                            stream>>>(m, view, k);
            rebuild_violated<<<1, kThreads, 0, stream>>>(m, view, k);
        } else {
            if (!ok(cudaMemsetAsync(view.violated_count + k, 0, sizeof(std::int32_t), stream),
                    "grid climber: recompute", error)) {
                return false;
            }
        }
        if (m.ncol > 0) {
            mark_all<<<grid_for((view.col_words + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                view, k, m.ncol);
            refresh_candidates<<<dim3(grid_for(m.ncol), 1), kThreads, 0, stream>>>(m, view, k);
        }
        return ok(cudaGetLastError(), "grid climber: recompute", error);
    }

    template <typename T>
    bool copy_out(std::vector<T>& out, const T* device, std::int64_t count,
                  std::string& error) const {
        out.resize(static_cast<std::size_t>(count));
        return count == 0 || ok(cudaMemcpyAsync(out.data(), device, out.size() * sizeof(T),
                                                cudaMemcpyDeviceToHost, stream),
                                "grid climber: read_state", error);
    }
};

GridClimber::GridClimber(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

GridClimber::~GridClimber() = default;

std::unique_ptr<GridClimber> GridClimber::create(const GridModel& model, const Options& options,
                                                 std::string& error) {
    if (options.objective) {
        error = kGridNoObjective;
        return nullptr;
    }
    if (options.climbers < 1 || options.initial_weight < 0) {
        error = "grid climber: climbers must be at least 1 and initial_weight at least 0";
        return nullptr;
    }
    const GridModelView& m = model.impl().view;
    Options one = options;
    one.climbers = 1;
    Options two = options;
    two.climbers = 2;
    // A climber's share of the formula, at the padded sizes it allocates,
    // plus the bitmaps' padding words.
    const std::int64_t n = padded(m.ncol);
    const std::int64_t r = padded(m.nrow);
    const std::uint64_t each = device_bytes(n, r, m.nnz, two) - device_bytes(n, r, m.nnz, one) +
                               (2 * kPad * sizeof(std::uint32_t));
    if (!fits(0, each, static_cast<std::size_t>(options.climbers), "grid climber", error)) {
        return nullptr;
    }
    // A grid's y extent, which carries the climber; checked past the fit,
    // which refuses every count a device could not hold anyway.
    constexpr std::int32_t kMaxClimbers = 65535;
    if (options.climbers > kMaxClimbers) {
        error = "grid climber: at most 65535 climbers";
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    impl->model = &m;
    impl->options = options;
    if (!impl->allocate(error)) {
        return nullptr;
    }
    return std::unique_ptr<GridClimber>(new GridClimber(std::move(impl)));
}

std::int32_t GridClimber::count() const {
    return impl_->options.climbers;
}

// `seed` keys the random draws, which come with #394's selection.
bool GridClimber::seed(std::int32_t climber, std::span<const double> point, std::uint64_t /*seed*/,
                       bool keep_weights, std::string& error) {
    Impl& s = *impl_;
    const GridModelView& m = *s.model;
    if (climber < 0 || climber >= s.options.climbers ||
        point.size() != static_cast<std::size_t>(m.ncol)) {
        error = "grid climber: seed takes a climber index and ncol values";
        return false;
    }
    const auto k = static_cast<std::size_t>(climber);
    // Unseeded until this one succeeds: a failure part way leaves state
    // `read_state` must not read.
    s.seeded[k] = 0;
    const bool reset = !keep_weights || s.weighted[k] == 0;
    if (reset) {
        s.weighted[k] = 0;
    }
    if (m.ncol > 0 &&
        !ok(cudaMemcpyAsync(s.view.x + (static_cast<std::int64_t>(climber) * s.view.col_stride),
                            point.data(), point.size_bytes(), cudaMemcpyHostToDevice, s.stream),
            "grid climber: seed", error)) {
        return false;
    }
    if (reset && m.nrow > 0) {
        fill_weights<<<grid_for((m.nrow + kThreads - 1) / kThreads), kThreads, 0, s.stream>>>(
            s.view, climber, m.nrow, s.options.initial_weight);
    }
    if (!s.recompute(climber, error) ||
        !ok(cudaStreamSynchronize(s.stream), "grid climber: seed", error)) {
        return false;
    }
    s.seeded[k] = 1;
    s.weighted[k] = 1;
    return true;
}

bool GridClimber::read_state(std::int32_t climber, State& out, std::string& error) const {
    const Impl& s = *impl_;
    const GridModelView& m = *s.model;
    if (climber < 0 || climber >= s.options.climbers ||
        s.seeded[static_cast<std::size_t>(climber)] == 0) {
        error = "grid climber: read_state takes a seeded climber";
        return false;
    }
    const std::int64_t k = climber;
    const Climbers& v = s.view;
    std::int32_t count = 0;
    std::vector<std::uint32_t> refresh;
    std::vector<std::uint32_t> vbits;
    const std::int64_t col = k * v.col_stride;
    const std::int64_t row = k * v.row_stride;
    if (!s.copy_out(out.x, v.x + col, m.ncol, error) ||
        !s.copy_out(out.cand_delta, v.cand_delta + col, m.ncol, error) ||
        !s.copy_out(out.cand_base, v.cand_base + col, m.ncol, error) ||
        !s.copy_out(out.cand_bonus, v.cand_bonus + col, m.ncol, error) ||
        !s.copy_out(refresh, v.refresh + (k * v.col_words), (m.ncol + kWarp - 1) / kWarp, error) ||
        !s.copy_out(out.lhs, v.lhs + row, m.nrow, error) ||
        !s.copy_out(out.lhs_comp, v.lhs_comp + row, m.nrow, error) ||
        !s.copy_out(out.weight_left, v.weight_left + row, m.nrow, error) ||
        !s.copy_out(out.weight_right, v.weight_right + row, m.nrow, error) ||
        !s.copy_out(out.violated_pos, v.violated_pos + row, m.nrow, error) ||
        !s.copy_out(vbits, v.violated_bits + (k * v.row_words), (m.nrow + kWarp - 1) / kWarp,
                    error) ||
        !ok(cudaMemcpyAsync(&count, v.violated_count + k, sizeof(count), cudaMemcpyDeviceToHost,
                            s.stream),
            "grid climber: read_state", error) ||
        !ok(cudaStreamSynchronize(s.stream), "grid climber: read_state", error)) {
        return false;
    }
    if (!s.copy_out(out.violated, v.violated + row, count, error) ||
        !ok(cudaStreamSynchronize(s.stream), "grid climber: read_state", error)) {
        return false;
    }
    const auto unpack = [](const std::vector<std::uint32_t>& w, std::int32_t n) {
        std::vector<std::uint8_t> b(static_cast<std::size_t>(n));
        for (std::int32_t i = 0; i < n; ++i) {
            b[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(
                (w[static_cast<std::size_t>(i / kWarp)] >> static_cast<unsigned>(i % kWarp)) & 1U);
        }
        return b;
    };
    out.refresh = unpack(refresh, m.ncol);
    out.violated_bit = unpack(vbits, m.nrow);
    return true;
}

void GridClimber::set_target_objective(double objective) {
    impl_->target_objective = objective;
}

void GridClimber::request_stop() {
    impl_->stop_requested.store(true, std::memory_order_relaxed);
}

bool GridClimber::launch(std::uint64_t /*max_steps*/, std::string& error) {
    error = kGridNotYet;
    return false;
}

GridClimber::Poll GridClimber::poll(std::string& /*error*/) {
    return Poll::kDone;
}

bool GridClimber::read_best(std::int32_t /*climber*/, std::vector<double>& /*x*/,
                            std::string& error) const {
    error = kGridNotYet;
    return false;
}

bool GridClimber::stats(std::int32_t /*climber*/, Stats& /*out*/, std::string& error) const {
    error = kGridNotYet;
    return false;
}

bool GridClimber::export_weights(std::int32_t /*climber*/, Weights& /*out*/,
                                 std::string& error) const {
    error = kGridNotYet;
    return false;
}

bool GridClimber::import_weights(std::int32_t /*climber*/, const Weights& /*in*/,
                                 std::string& error) {
    error = kGridNotYet;
    return false;
}

}  // namespace gpu_fj
