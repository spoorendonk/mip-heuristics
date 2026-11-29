#include "grid_climber.h"
#include "grid_internal.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thrust/iterator/counting_iterator.h>
#include <vector>

// The grid climber (parts 2b-i and 2b-ii of #318, #393 and #394): each
// climber's state, its `seed`, the full LHS recompute, the candidate
// scoring, and the step without tabu: compact, select, apply, mark the
// related columns, refresh them.  Local minima, the best point and the
// counters come with #395.  Technique after cuOpt's GPU FJ (the design note
// on #315, sections 3-5); no code copied.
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
//   - Admissible is `base > 0` (the design note, 4.5), not #319's
//     "score > 0": a move that only gains robustness is no move.
//   - A step refreshes candidates last, after it marks the moved column's
//     related columns, not first: the same cycle, so the state between two
//     steps has every candidate current.
//   - The scan takes the admissible list cyclically from a drawn offset;
//     the no-move chance, then the random pick, are drawn after the argmax
//     and override it.  The moved column takes its candidate's value itself
//     (`x + (v - x)` can miss an integral `v`), and its rows' LHS
//     `+= a * (v - x)`, the delta the candidate was scored with, under Kahan
//     compensation.
//   - The violated list's order is the order rows enter it (appended, a
//     leaving row swapped with the last), processed in the moved column's
//     cell order, so it is deterministic but not row-ordered between full
//     recomputes.  Nothing reads its order: the escape's draw (#395) goes
//     through the bitmap.

namespace gpu_fj {

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;
// Columns and rows per climber are padded to this many elements, so each
// climber's arrays start 128-byte aligned (the design note, section 3).
constexpr std::int64_t kPad = 32;
constexpr std::int64_t kNoScore = GridClimber::State::kNoMove;
// Blocks per climber in a step's grid-wide kernels (the selection's scan,
// the related marking): each grid-strides over its range.
constexpr int kStepBlocks = 64;
// Blocks per climber in a step's candidate refresh, a column per block at
// a time.
constexpr int kRefreshBlocks = 1024;
static_assert(kStepBlocks <= kThreads, "select_reduce takes one key per thread");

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

// A selection's key, compared lexicographically: ties go to the larger
// column, so the argmax is a total order and any reduction tree finds it.
struct Key {
    std::int64_t base;
    std::int64_t bonus;
    std::int32_t index;
};

constexpr Key kNoKey{kNoScore, kNoScore, -1};

__device__ bool greater(const Key& a, const Key& b) {
    if (a.base != b.base) {
        return a.base > b.base;
    }
    if (a.bonus != b.bonus) {
        return a.bonus > b.bonus;
    }
    return a.index > b.index;
}

struct KeyMax {
    __device__ Key operator()(const Key& a, const Key& b) const { return greater(b, a) ? b : a; }
};

// Every climber's arrays, climber-major: climber `k`'s column array starts
// at `k * col_stride`, its row array at `k * row_stride`, its bitmaps at
// `k * col_words` and `k * row_words`, its selection keys at
// `k * kStepBlocks`, its scalars at `k`.
struct Climbers {
    std::int64_t col_stride;
    std::int64_t row_stride;
    std::int64_t col_words;
    std::int64_t row_words;
    double* x;
    // Each column's best candidate value, its own value without one.
    double* cand_value;
    std::int64_t* cand_base;
    std::int64_t* cand_bonus;
    // The columns waiting for a refresh: a flag per column, and the
    // flagged ones listed once each, with their count.
    std::uint32_t* refresh;
    std::int32_t* refresh_list;
    std::int32_t* refresh_count;
    double* lhs;
    double* lhs_comp;
    std::int32_t* weight_left;
    std::int32_t* weight_right;
    std::int32_t* violated;
    std::int32_t* violated_pos;
    std::uint32_t* violated_bits;
    std::int32_t* violated_count;
    // The admissible columns of the step, ascending, and their count.
    std::int32_t* admissible;
    std::int32_t* admissible_count;
    // Each block's best key of the selection's scan.
    Key* keys;
    // The step's move: its column (-1 for none) and new value.
    std::int32_t* move_col;
    double* move_value;
    // The seed and the steps taken since it, which key the draws.
    std::uint64_t* seeds;
    std::uint64_t* steps;
};

// What a selection reads from `Options`.
struct Choice {
    std::int32_t max_scanned;
    std::int32_t no_move_below;
    double no_move_probability;
    double random_pick_probability;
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

// Flags every column of climber `k` for the next refresh, its list in
// column order.
__global__ void mark_all(Climbers c, std::int32_t k, std::int32_t ncol) {
    const std::int64_t n = (static_cast<std::int64_t>(ncol) + kWarp - 1) / kWarp;
    const std::int64_t at = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t w = at; w < n; w += stride) {
        const std::int64_t rest = ncol - (w * kWarp);
        c.refresh[(k * c.col_words) + w] =
            rest >= kWarp ? 0xffffffffU : ((1U << static_cast<unsigned>(rest)) - 1U);
    }
    for (std::int64_t j = at; j < ncol; j += stride) {
        c.refresh_list[(k * c.col_stride) + j] = static_cast<std::int32_t>(j);
    }
    if (at == 0) {
        c.refresh_count[k] = ncol;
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

// A block per listed column (`refresh_list`): its candidates (the flip of
// a binary column at an integral value, else one MTM value per violated
// row), each scored over the column, the best kept, ties to the smaller
// value.  A column with no candidate keeps its own value and the
// `kNoScore` score.  Clears each column's flag; the list's count is reset
// by the next `apply_move`.
__global__ void __launch_bounds__(kThreads)
    refresh_candidates(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ BlockReduce::TempStorage tmp;
    __shared__ Score best;
    __shared__ double best_value;
    const std::int64_t k = first + blockIdx.y;
    std::uint32_t* refresh = c.refresh + (k * c.col_words);
    const std::int32_t* list = c.refresh_list + (k * c.col_stride);
    const std::int32_t count = c.refresh_count[k];
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::int32_t* weight_left = c.weight_left + (k * c.row_stride);
    const std::int32_t* weight_right = c.weight_right + (k * c.row_stride);
    const std::uint32_t* vbits = c.violated_bits + (k * c.row_words);
    for (std::int32_t i = static_cast<std::int32_t>(blockIdx.x); i < count;
         i += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t j = list[i];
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
            c.cand_value[(k * c.col_stride) + j] = best_value;
            atomicAnd(&refresh[j / kWarp], ~(1U << static_cast<unsigned>(j % kWarp)));
        }
        __syncthreads();
    }
}

// Admissible: a candidate whose base is positive (`kNoScore` is not).
struct Admissible {
    const std::int64_t* base;
    __device__ bool operator()(std::int32_t j) const { return base[j] > 0; }
};

using KeyReduce = cub::BlockReduce<Key, kThreads>;

// Each block's best key over its share of the scan: `min(max_scanned, A)`
// admissible columns, taken cyclically from the drawn offset.
__global__ void __launch_bounds__(kThreads)
    select_block(Climbers c, std::int32_t first, Choice ch) {
    __shared__ KeyReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.y;
    const std::int32_t a = c.admissible_count[k];
    const std::int64_t scanned = min(a, ch.max_scanned);
    Key best = kNoKey;
    if (a > 0) {
        const std::int64_t offset = grid_below(
            grid_draw(c.seeds[k], static_cast<std::int32_t>(k), c.steps[k], GridDraw::kOffset), a);
        const std::int32_t* list = c.admissible + (k * c.col_stride);
        const std::int64_t col = k * c.col_stride;
        for (std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * kThreads) + threadIdx.x;
             i < scanned; i += static_cast<std::int64_t>(gridDim.x) * kThreads) {
            const std::int64_t at = offset + i < a ? offset + i : offset + i - a;
            const std::int32_t j = list[at];
            const Key key{c.cand_base[col + j], c.cand_bonus[col + j], j};
            if (greater(key, best)) {
                best = key;
            }
        }
    }
    const Key b = KeyReduce(tmp).Reduce(best, KeyMax{});
    if (threadIdx.x == 0) {
        c.keys[(k * kStepBlocks) + blockIdx.x] = b;
    }
}

// A block per climber: the scan's argmax, then the no-move chance (fewer
// than `no_move_below` admissible) and the random pick, in the design
// note's order (4.6), each overriding it.  Writes the step's move.
__global__ void __launch_bounds__(kThreads)
    select_reduce(Climbers c, std::int32_t first, Choice ch) {
    __shared__ KeyReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    const Key key = threadIdx.x < kStepBlocks ? c.keys[(k * kStepBlocks) + threadIdx.x] : kNoKey;
    const Key best = KeyReduce(tmp).Reduce(key, KeyMax{});
    if (threadIdx.x != 0) {
        return;
    }
    const std::int32_t a = c.admissible_count[k];
    const std::uint64_t seed = c.seeds[k];
    const std::uint64_t step = c.steps[k];
    const auto climber = static_cast<std::int32_t>(k);
    std::int32_t j = -1;
    if (a > 0) {
        const bool no_move = a < ch.no_move_below &&
                             grid_uniform(grid_draw(seed, climber, step, GridDraw::kNoMove)) <
                                 ch.no_move_probability;
        if (!no_move) {
            j = grid_uniform(grid_draw(seed, climber, step, GridDraw::kRandomPick)) <
                        ch.random_pick_probability
                    ? c.admissible[(k * c.col_stride) +
                                   grid_below(
                                       grid_draw(seed, climber, step, GridDraw::kRandomIndex), a)]
                    : best.index;
        }
    }
    c.move_col[k] = j;
    if (j >= 0) {
        c.move_value[k] = c.cand_value[(k * c.col_stride) + j];
    }
}

// A block per climber: the move's column takes its candidate value `v`, and
// its rows `+= a * (v - x)`, the delta its candidate was scored with, as
// their new LHS (Kahan) and violated bits; then the violated list takes its
// entering and leaving rows, in the column's cell order, a tile at a time.
// Counts the step, moved or not, and empties the refresh list the last
// step's refresh read.
__global__ void __launch_bounds__(kThreads)
    apply_move(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ BlockScan::TempStorage tmp;
    __shared__ std::int32_t changed[kThreads];
    const std::int64_t k = first + blockIdx.x;
    const std::int32_t j = c.move_col[k];
    if (j >= 0) {
        const double value = c.move_value[k];
        const double delta = value - c.x[(k * c.col_stride) + j];
        double* lhs = c.lhs + (k * c.row_stride);
        double* comp = c.lhs_comp + (k * c.row_stride);
        std::int32_t* list = c.violated + (k * c.row_stride);
        std::int32_t* pos = c.violated_pos + (k * c.row_stride);
        std::uint32_t* bits = c.violated_bits + (k * c.row_words);
        const std::int64_t begin = m.col_start[j];
        const std::int64_t end = m.col_start[j + 1];
        for (std::int64_t p = begin + threadIdx.x; p < end; p += kThreads) {
            const std::int32_t r = m.col_row[p];
            const double y = fma(m.col_value[p], delta, -comp[r]);
            const double t = lhs[r] + y;
            comp[r] = (t - lhs[r]) - y;
            lhs[r] = t;
            const unsigned mask = 1U << static_cast<unsigned>(r % kWarp);
            if (violated_side(t, m.row_lower[r], m.row_upper[r], m.violation_tol)) {
                atomicOr(&bits[r / kWarp], mask);
            } else {
                atomicAnd(&bits[r / kWarp], ~mask);
            }
        }
        __syncthreads();
        // A row is in the list exactly when its bit is set, so only a row
        // whose bit disagrees with its position changes; a swap moves
        // another row's position, never whether it has one.
        for (std::int64_t tile = begin; tile < end; tile += kThreads) {
            const std::int64_t p = tile + threadIdx.x;
            std::int32_t r = -1;
            if (p < end) {
                r = m.col_row[p];
                if (bit(bits, r) == (pos[r] >= 0)) {
                    r = -1;
                }
            }
            std::int32_t at = 0;
            std::int32_t total = 0;
            BlockScan(tmp).ExclusiveSum(r >= 0 ? 1 : 0, at, total);
            if (r >= 0) {
                changed[at] = r;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                std::int32_t count = c.violated_count[k];
                for (std::int32_t i = 0; i < total; ++i) {
                    const std::int32_t row = changed[i];
                    if (pos[row] < 0) {
                        list[count] = row;
                        pos[row] = count;
                        ++count;
                    } else {
                        const std::int32_t last = list[count - 1];
                        list[pos[row]] = last;
                        pos[last] = pos[row];
                        pos[row] = -1;
                        --count;
                    }
                }
                c.violated_count[k] = count;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            c.x[(k * c.col_stride) + j] = value;
        }
    }
    if (threadIdx.x == 0) {
        ++c.steps[k];
        c.refresh_count[k] = 0;
    }
}

// Flags column `j` for the next refresh, listing it once: only the thread
// that sets its flag appends it.
__device__ void mark(std::uint32_t* refresh, std::int32_t* list, std::int32_t* count,
                     std::int32_t j) {
    const unsigned mask = 1U << static_cast<unsigned>(j % kWarp);
    if ((atomicOr(&refresh[j / kWarp], mask) & mask) == 0) {
        list[atomicAdd(count, 1)] = j;
    }
}

// Flags the columns whose candidates the move changed: those sharing a row
// with the moved column, from the related table, else by walking its rows
// (a block per row, its threads over the row's cells), and the column
// itself.  The list's order varies from run to run; each listed column's
// refresh does not depend on it.
__global__ void mark_related(GridModelView m, Climbers c, std::int32_t first) {
    const std::int64_t k = first + blockIdx.y;
    const std::int32_t j = c.move_col[k];
    if (j < 0) {
        return;
    }
    std::uint32_t* refresh = c.refresh + (k * c.col_words);
    std::int32_t* list = c.refresh_list + (k * c.col_stride);
    std::int32_t* count = c.refresh_count + k;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        mark(refresh, list, count, j);
    }
    if (m.rel_start != nullptr) {
        for (std::int64_t q = std::int64_t{m.rel_start[j]} +
                              (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             q < m.rel_start[j + 1]; q += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
            mark(refresh, list, count, m.rel_col[q]);
        }
        return;
    }
    for (std::int64_t p = std::int64_t{m.col_start[j]} + blockIdx.x; p < m.col_start[j + 1];
         p += gridDim.x) {
        const std::int32_t r = m.col_row[p];
        for (std::int64_t q = std::int64_t{m.row_start[r]} + threadIdx.x; q < m.row_start[r + 1];
             q += blockDim.x) {
            mark(refresh, list, count, m.row_index[q]);
        }
    }
}

}  // namespace

struct GridClimber::Impl {
    const GridModelView* model = nullptr;
    Options options;
    cudaStream_t stream = nullptr;
    Climbers view{};
    DeviceBuffer<double> x, cand_value, lhs, lhs_comp;
    DeviceBuffer<std::int64_t> cand_base, cand_bonus;
    DeviceBuffer<std::uint32_t> refresh, violated_bits;
    DeviceBuffer<std::int32_t> weight_left, weight_right, violated, violated_pos, violated_count;
    DeviceBuffer<std::int32_t> refresh_list, refresh_count, admissible, admissible_count, move_col;
    DeviceBuffer<double> move_value;
    DeviceBuffer<std::uint64_t> seeds, steps;
    DeviceBuffer<Key> keys;
    // `cub::DeviceSelect`'s scratch for one climber's compaction.
    DeviceBuffer<std::uint8_t> select_temp;
    std::size_t select_temp_bytes = 0;
    // Per climber: whether its last `seed` succeeded, and whether its
    // weights hold values to keep.
    std::vector<std::uint8_t> seeded, weighted;
    // Per climber, the steps since its `seed`, as the device counts them.
    std::vector<std::uint64_t> host_steps;
    double target_objective = std::numeric_limits<double>::infinity();
    // Any thread may set it (`request_stop`); `launch`'s step will read it
    // (#318); the blocking `run` does not.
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
        if (!x.allocate(cols, what, error) || !cand_value.allocate(cols, what, error) ||
            !cand_base.allocate(cols, what, error) || !cand_bonus.allocate(cols, what, error) ||
            !refresh.allocate(cl * static_cast<std::size_t>(view.col_words), what, error) ||
            !refresh_list.allocate(cols, what, error) || !refresh_count.allocate(cl, what, error) ||
            !lhs.allocate(rows, what, error) || !lhs_comp.allocate(rows, what, error) ||
            !weight_left.allocate(rows, what, error) || !weight_right.allocate(rows, what, error) ||
            !violated.allocate(rows, what, error) || !violated_pos.allocate(rows, what, error) ||
            !violated_bits.allocate(cl * static_cast<std::size_t>(view.row_words), what, error) ||
            !violated_count.allocate(cl, what, error) || !admissible.allocate(cols, what, error) ||
            !admissible_count.allocate(cl, what, error) || !move_col.allocate(cl, what, error) ||
            !move_value.allocate(cl, what, error) || !seeds.allocate(cl, what, error) ||
            !steps.allocate(cl, what, error) ||
            !keys.allocate(cl * static_cast<std::size_t>(kStepBlocks), what, error)) {
            return false;
        }
        if (!ok(cub::DeviceSelect::If(nullptr, select_temp_bytes,
                                      thrust::counting_iterator<std::int32_t>(0), admissible.get(),
                                      admissible_count.get(), m.ncol, Admissible{cand_base.get()}),
                "grid climber: cub::DeviceSelect::If", error) ||
            !select_temp.allocate(std::max<std::size_t>(select_temp_bytes, 1), what, error)) {
            return false;
        }
        view.x = x.get();
        view.cand_value = cand_value.get();
        view.cand_base = cand_base.get();
        view.cand_bonus = cand_bonus.get();
        view.refresh = refresh.get();
        view.refresh_list = refresh_list.get();
        view.refresh_count = refresh_count.get();
        view.lhs = lhs.get();
        view.lhs_comp = lhs_comp.get();
        view.weight_left = weight_left.get();
        view.weight_right = weight_right.get();
        view.violated = violated.get();
        view.violated_pos = violated_pos.get();
        view.violated_bits = violated_bits.get();
        view.violated_count = violated_count.get();
        view.admissible = admissible.get();
        view.admissible_count = admissible_count.get();
        view.keys = keys.get();
        view.move_col = move_col.get();
        view.move_value = move_value.get();
        view.seeds = seeds.get();
        view.steps = steps.get();
        seeded.assign(cl, 0);
        weighted.assign(cl, 0);
        host_steps.assign(cl, 0);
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

    // Every climber's next step, enqueued: compact the admissible columns,
    // select, apply, mark the related columns, refresh them.
    bool step(std::string& error) {
        const GridModelView& m = *model;
        const std::int32_t cl = options.climbers;
        // No columns: `seed` left every admissible count 0.  One compaction
        // per climber: fine at the few climbers of cuOpt's design; #327's
        // many-climber mode batches it.
        for (std::int32_t k = 0; k < cl && m.ncol > 0; ++k) {
            const std::int64_t col = k * view.col_stride;
            std::size_t bytes = select_temp_bytes;
            if (!ok(cub::DeviceSelect::If(select_temp.get(), bytes,
                                          thrust::counting_iterator<std::int32_t>(0),
                                          view.admissible + col, view.admissible_count + k, m.ncol,
                                          Admissible{view.cand_base + col}, stream),
                    "grid climber: cub::DeviceSelect::If", error)) {
                return false;
            }
        }
        const Choice ch{options.max_scanned_candidates, options.no_move_below,
                        options.no_move_probability, options.random_pick_probability};
        select_block<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(view, 0, ch);
        select_reduce<<<cl, kThreads, 0, stream>>>(view, 0, ch);
        apply_move<<<cl, kThreads, 0, stream>>>(m, view, 0);
        mark_related<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0);
        // A fixed grid: the kernel strides over the listed columns, which
        // the host does not know, and an ncol-sized grid would schedule
        // blocks per column for a handful of them.
        refresh_candidates<<<dim3(kRefreshBlocks, cl), kThreads, 0, stream>>>(m, view, 0);
        return ok(cudaGetLastError(), "grid climber: step", error);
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
    const auto probability = [](double p) { return p >= 0.0 && p <= 1.0; };
    if (options.lhs_refresh_period < 1 || options.max_scanned_candidates < 1 ||
        !probability(options.no_move_probability) ||
        !probability(options.random_pick_probability)) {
        error =
            "grid climber: lhs_refresh_period and max_scanned_candidates must be at least 1, "
            "and the move probabilities in [0, 1]";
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

bool GridClimber::seed(std::int32_t climber, std::span<const double> point, std::uint64_t seed,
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
    // From pageable memory: the copy has read `seed` when the call returns.
    const char* what = "grid climber: seed";
    if (!ok(cudaMemcpyAsync(s.view.seeds + climber, &seed, sizeof(seed), cudaMemcpyHostToDevice,
                            s.stream),
            what, error) ||
        !ok(cudaMemsetAsync(s.view.steps + climber, 0, sizeof(std::uint64_t), s.stream), what,
            error) ||
        !ok(cudaMemsetAsync(s.view.admissible_count + climber, 0, sizeof(std::int32_t), s.stream),
            what, error) ||
        !ok(cudaMemsetAsync(s.view.move_col + climber, 0xff, sizeof(std::int32_t), s.stream), what,
            error)) {
        return false;
    }
    s.host_steps[k] = 0;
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
        !s.copy_out(out.cand_value, v.cand_value + col, m.ncol, error) ||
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
        !ok(cudaMemcpyAsync(&out.last_move, v.move_col + k, sizeof(out.last_move),
                            cudaMemcpyDeviceToHost, s.stream),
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

bool GridClimber::run(std::uint64_t steps, std::string& error) {
    Impl& s = *impl_;
    if (std::find(s.seeded.begin(), s.seeded.end(), 0) != s.seeded.end()) {
        error = "grid climber: run takes seeded climbers";
        return false;
    }
    const auto period = static_cast<std::uint64_t>(s.options.lhs_refresh_period);
    const auto steps_all = [&] {
        for (std::uint64_t i = 0; i < steps; ++i) {
            if (!s.step(error)) {
                return false;
            }
            for (std::int32_t k = 0; k < s.options.climbers; ++k) {
                std::uint64_t& taken = s.host_steps[static_cast<std::size_t>(k)];
                ++taken;
                if (taken % period == 0 && !s.recompute(k, error)) {
                    return false;
                }
            }
        }
        return ok(cudaStreamSynchronize(s.stream), "grid climber: run", error);
    };
    if (!steps_all()) {
        // Part of a step may have run: nothing is read until a new `seed`.
        std::ranges::fill(s.seeded, std::uint8_t{0});
        std::ranges::fill(s.weighted, std::uint8_t{0});
        return false;
    }
    return true;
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
