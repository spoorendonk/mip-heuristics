#include "grid_climber.h"
#include "grid_internal.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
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

// The grid climber (parts 2b-i to 2b-iii of #318, #393-#395): each
// climber's state, its `seed`, the full LHS recompute, the candidate
// scoring, and the step: count the admissible columns, select, at a local minimum
// the weights and the escape move, apply, the best point, mark the related
// columns (every column after a minimum), refresh them.  Technique after
// cuOpt's GPU FJ (the design note on #315, sections 3-9); no code copied.
//
// Readings taken here, beyond the design note:
//   - A side is violated past `violation_tol` and robust (the bonus's
//     `lhs < rhs - tol`) below minus it; the MTM's integer rounding uses
//     `equality_tol`.
//   - An MTM value moves up with `ceil(x + delta - tol)` and down with
//     `floor(x + delta + tol)`, the rounding that reaches the side, then is
//     clamped to the column's bounds in either mode (`mtm_value`); a value
//     equal to `x` is no candidate.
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
//   - The scan takes the admissible columns, ascending, cyclically from a
//     drawn offset, ranked from a bitmap (`count_admissible`);
//     the no-move chance, then the random pick, are drawn after the argmax
//     and override it.  The moved column takes its candidate's value itself
//     (`x + (v - x)` can miss an integral `v`), and its rows' LHS
//     `+= a * (v - x)`, the delta the candidate was scored with, under Kahan
//     compensation.
//   - The violated list's order is the order rows enter it (appended, a
//     leaving row swapped with the last), processed in the moved column's
//     cell order, so it is deterministic but not row-ordered between full
//     recomputes.  Nothing reads its order: the escape's draw goes through
//     the bitmap.
//   - A local minimum is a step whose selection takes no move.  One draw
//     decides smoothing against the bump.  The escape takes the best
//     `{base, bonus}` over the drawn row's columns, each column's one MTM
//     value for that row (from the row's own coefficient), whatever its
//     score, ties to the later cell of the row; it forbids only moving the
//     last applied move's column back the way it came.  A minimum's
//     weights change before its escape is scored.
//   - The minimum that passes `minima_for_exit` still takes its escape; the
//     climber is finished from the next step on.  A finished climber's step
//     changes nothing and counts nothing.
//   - Every step ends in a feasibility check of its point (so a feasible
//     `seed` point is found by the first step, a minimum).  A feasible
//     point is an improvement when its objective, summed in a fixed order,
//     is below `min(target, best) - 1e-4` (`target_of`), the sum taken only
//     when the kept objective is (`check_best`); without the objective the
//     climber finishes at its first feasible point, improvement or not
//     (cuOpt's `feasibility_run`).
//   - The objective mode (#416): each candidate's score adds the objective's
//     base share (`objective_share`) at the climber's objective weight; the
//     scan and the escape add its bonus for crossing the target
//     (`objective_bonus`) from the point's objective as it then is, kept
//     move by move (summed again at a `seed`, at each full LHS recompute and
//     at a feasible point below the target).  Only an improvement, as above,
//     resets the minima-since-improvement count.  cuOpt's rule (#416's
//     scope) resets it at a feasible minimum `max(1e-4, 1e-4 |objective|)`
//     under its last saved point, but it saves every feasible step below
//     its best minus 1e-4, so a minimum is never that far under the saved
//     point and, read literally, the count never resets in objective mode;
//     the reading taken counts each improvement instead.  No refresh reads the target, so a
//     `set_target_objective` reaches the scan, the weights and `check_best` at the next `launch`.
//   - The lift and breakthrough moves (#417, `Options::objective_moves`): weighed at each step's
//     start, before the admissible columns are counted, for every objective column, as
//     cuOpt's, under `lifts` and `breaks`; a substitute is written over the column's
//     candidate after the count and
//     stays it until the column's next refresh, as cuOpt's `admits_move` overwrites its jump
//     move.  The scan adds the crossing bonus to a substitute as to any candidate: cuOpt's lift
//     score carries none, its breakthrough score the one its scoring gave that step, which is
//     the scan's while it is fresh.
//   - Effort is the design note's section 9, per step: a move's column
//     cells, plus `min(25, A)` on the scan's own pick (not a random pick or
//     an escape); a bump's violated rows, a smoothing's changed rows (the
//     note leaves smoothing's charge to us).  A seed charges upstream's
//     `init` on its split model: twice each row's cells per finite side.
//   - Smoothing is per row, as the design note has it (every satisfied
//     row's two weights): upstream's FJ smooths per split constraint, so it
//     also lowers the satisfied side of a violated equality or ranged row.
//   - The move memory (#403, `Options::tabu`, `GridTabuRule`): a move's
//     stamp is the step it is applied in, counted from the `seed`.  The
//     direction tabu admits a reversal at step `s` of a move stamped `t`
//     only when `s - t` passes the move's tenure, drawn again from `t`
//     rather than stored (cuOpt keeps `t + tenure`); the weak tabu forbids
//     only `s == t + 1`; the scan skips a small move while `s - last_small`
//     is within `small_tenure`, `last_small = -1` after a `seed`, as cuOpt
//     zeroes its stamp.  A `seed` leaves the direction stamps `kGridNever`:
//     cuOpt fills its last-move stamps with -1 and its until-stamps with 0,
//     which in its numbering (our step + 1) never forbid a move either.  The count admits
//     under the direction tabu, the scan filters small moves among those admitted, and with the
//     tabu the escape's weak tabu replaces the last-move reversal rule.  The scan still charges
//     `min(25, A)` when the small-move filter leaves it nothing.  The stamps are written whether or
//     not the tabu reads them.

namespace gpu_fj {

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kWarps = kThreads / kWarp;
// Columns and rows per climber are padded to this many elements, so each
// climber's arrays start 128-byte aligned (the design note, section 3).
constexpr std::int64_t kPad = 32;
constexpr std::int64_t kNoScore = GridClimber::State::kNoMove;
// Blocks per climber in a step's grid-wide kernels: the substitution, the
// related marking, a minimum's weights and its escape's scoring grid-stride
// over their ranges; the selection's count and scan take a contiguous share
// of the columns each (`word_share`).
constexpr int kStepBlocks = 64;
// Blocks per climber in a step's candidate refresh, a column per block at
// a time (load-balanced: a column or a 32-cell slice per warp).
constexpr int kRefreshBlocks = 1024;
// The admissible candidates upstream's `selectScalarVariable` samples, the
// share of a scan's own pick in its effort (the design note, section 9).
constexpr std::int32_t kEffortSample = 25;
// The satisfied rows a satisfied-row escape samples per objective column, in
// expectation (cuOpt's literal, K:288-291).
constexpr double kSatisfiedRowSample = 20.0;
static_assert(kStepBlocks <= kThreads,
              "select_reduce and the escapes' reduces take one key per thread, select_block one "
              "block's count");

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

// The load-balanced refresh's work (`Options::load_balance`), in warp
// items, each a 32-cell slice of one candidate's column: the binary flips'
// and the other columns' MTM candidates', kept apart for their two kernels.
struct Work {
    std::int64_t flip;
    std::int64_t general;
};

struct WorkSum {
    __device__ Work operator()(const Work& a, const Work& b) const {
        return {a.flip + b.flip, a.general + b.general};
    }
};

// A climber's counters and its step's flags, on the device.  The first
// seven fields are `Stats`' own.
struct Tally {
    unsigned long long effort;
    std::uint64_t minima;
    std::uint64_t since_improvement;
    std::uint64_t improvements;
    double best_objective;
    std::int64_t min_violated;
    std::int32_t finished;
    // This step's: whether the climber steps at all (unfinished as it
    // began), whether it is at a local minimum, whether it ends in a full
    // refresh, and the escape's violated row (-1 for none).
    std::int32_t active;
    std::int32_t minimum;
    std::int32_t full_refresh;
    std::int32_t escape_row;
    // The last applied move's column (-1 for none) and direction (+1 up,
    // -1 down): the one reversal the escape forbids without `Options::tabu`.
    std::int32_t last_col;
    std::int32_t last_dir;
    // The step of the last small move, -1 after a `seed` (`GridTabuStamps`).
    std::int64_t last_small;
    // The objective mode's (#416): the point's objective, kept by each move
    // and summed again at a `seed`, each full LHS recompute and a feasible
    // point below the target, and the objective weight.
    double objective;
    std::int32_t objective_weight;
    // A local minimum's escapes (#418), as its step left them: each one's
    // best score, the MTM over a violated row's, the breakthrough's and the
    // satisfied-row MTM's (`kNoScore` for none or not run), and which of
    // them gave the move (1 to 3, 0 for none).  Stale on any other step.
    std::int64_t escape_base[3];
    std::int64_t escape_bonus[3];
    std::int32_t escape_taken;
};

// A launch's control block, on the device: the steps it may take and the
// steps it has begun, the target objective its steps read (a graph bakes
// its kernels' arguments, so the target cannot be one), and whether its
// steps halted.  `launch` and `run` write it before their first step.
struct Control {
    std::uint64_t budget;
    std::uint64_t taken;
    double target_objective;
    // Set by `begin_step` once a stop is seen or the budget is spent, or by
    // `set_live` once a stop is seen, and then kept to the launch's end:
    // every later kernel of every later step returns at once.
    std::int32_t halt;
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
    // `Options::lhs_refresh_period`, which the step's periodic recompute
    // reads on the device.
    std::int64_t refresh_period;
    // `Options::objective`: the objective weight's moves, the scan's and
    // the escape's target bonus and the first feasible point's exit read it.
    bool objective;
    // `Options::objective_moves`: the lift and breakthrough moves' kernel
    // and the substitution read it.
    bool objective_moves;
    Control* control;
    // `request_stop`'s flag, in mapped pinned host memory: read over the
    // bus by each launched step's first kernel and each replay's `set_live`.
    const volatile std::int32_t* stop;
    double* x;
    // Each column's best candidate value, its own value without one.
    double* cand_value;
    std::int64_t* cand_base;
    std::int64_t* cand_bonus;
    // Per objective column, its lift move (value, base; its bonus is 0) and
    // its breakthrough move (value, base, bonus), written by each step that
    // weighs them (`objective_moves`); null without `objective_moves`.
    double* lift_value;
    std::int64_t* lift_base;
    double* break_value;
    std::int64_t* break_base;
    std::int64_t* break_bonus;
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
    // The admissible columns of the step: a bit per column, the count of
    // each block's share (climber `k`'s at `k * kStepBlocks`), their sum,
    // and the column at the random pick's rank, which the step's
    // selection reads only when it has one.  Stale for a finished
    // climber and a halted step, which read none of them.
    std::uint32_t* admissible_bits;
    std::int32_t* block_admissible;
    std::int32_t* admissible_count;
    std::int32_t* random_col;
    // Each block's best key of the selection's scan.
    Key* keys;
    // Each block's best key's value, where the key's column does not give
    // it back: the satisfied-row escape's (#418).
    double* key_value;
    // The step's move: its column (-1 for none) and new value.
    std::int32_t* move_col;
    double* move_value;
    // The seed and the steps taken since it, which key the draws.
    std::uint64_t* seeds;
    std::uint64_t* steps;
    // Per column, the steps it last moved up and down (`GridTabuStamps`).
    std::int64_t* tabu_up;
    std::int64_t* tabu_down;
    // The best feasible point since the seed, and the counters.
    double* best_x;
    Tally* tally;
    // The load-balanced refresh's (null without `Options::load_balance`),
    // climber `k`'s per-cell arrays at `k * cell_stride`.  Per listed column,
    // as the refresh list orders them: its candidate count (1 for a flip),
    // the inclusive prefix sums of its work, and a flip's score.  Per
    // climber, the work's totals.  Per cell, a non-binary column's MTM
    // candidates, at the column's own cells in order: each value and its
    // score.
    std::int64_t cell_stride;
    std::int32_t* lb_count;
    Work* lb_end;
    Score* lb_flip;
    Work* lb_total;
    double* lb_value;
    Score* lb_score;
};

// What a step reads from `Options`.
struct Choice {
    std::int32_t max_scanned;
    std::int32_t no_move_below;
    double no_move_probability;
    double random_pick_probability;
    double smoothing_probability;
    std::int64_t minima_for_exit;
    // `Options::tabu`, and the rule it reads; the stamps are kept either way.
    bool tabu;
    GridTabuRule rule;
};

// Climber `k`'s memory of column `j` (its column array's base `col`).
__device__ GridTabuStamps stamps(const Climbers& c, std::int64_t k, std::int64_t col,
                                 std::int32_t j) {
    return {c.tabu_up[col + j], c.tabu_down[col + j], c.tally[k].last_small};
}

// Whether climber `k` may move column `j` by `delta` this step under `how`:
// the one rule (`GridTabuRule::admits`).  Callers test `ch.tabu` first, so
// without the tabu no delta is loaded.
__device__ bool admitted(const GridModelView& m, const Climbers& c, const Choice& ch,
                         std::int64_t k, std::int32_t j, double delta, GridTabu how) {
    return ch.rule.admits(how, c.seeds[k], static_cast<std::int32_t>(k),
                          static_cast<std::int64_t>(c.steps[k]), delta, m.col_lower[j],
                          m.col_upper[j], stamps(c, k, k * c.col_stride, j));
}

// Which calls a kernel runs in: a `seed`'s or an import's (always), a
// step's (not once the launch halted), or the periodic recompute at a
// step's end (also only for an unfinished climber whose steps since its
// `seed` are a multiple of `lhs_refresh_period`).
enum class Gate : std::int32_t { kSeed, kStep, kPeriodic };

__device__ bool halted(const Climbers& c) {
    return c.control->halt != 0;
}

__device__ bool runs(const Climbers& c, std::int64_t k, Gate gate) {
    switch (gate) {
        case Gate::kSeed:
            return true;
        case Gate::kStep:
            return !halted(c);
        case Gate::kPeriodic:
            // An unfinished climber counted this step (`apply_move`), so its
            // count is at least 1 here.
            return !halted(c) && c.tally[k].finished == 0 &&
                   c.steps[k] % static_cast<std::uint64_t>(c.refresh_period) == 0;
    }
    return true;
}

// `atomicAdd` on a climber's effort, never with nothing to add.
__device__ void charge(Tally& t, unsigned long long cells) {
    if (cells != 0) {
        atomicAdd(&t.effort, cells);
    }
}

// Row `r`'s cells, its share of a move's or a bump's effort.
__device__ unsigned long long row_length(const GridModelView& m, std::int32_t r) {
    return static_cast<unsigned long long>(m.row_start[r + 1] - m.row_start[r]);
}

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

// The objective a climber's next improvement must beat: `min(target, best)
// - 1e-4` (`set_target_objective`), +inf while neither is known.
__device__ double target_of(const Climbers& c, const Tally& t) {
    return fmin(c.control->target_objective, t.best_objective) - 1e-4;
}

// The objective's share of climber `k`'s move of column `j` by `delta`, at
// its objective weight `w`, the design note's section 5 (Local-MIP's
// two-level score): base `+w` for an improving move, `-w` for a worsening
// one.  Zero at weight 0, so feasibility mode scores as it did.  A
// candidate's stored score holds it.
__device__ Score objective_share(const GridModelView& m, const Climbers& c, std::int64_t k,
                                 std::int32_t j, double delta) {
    const double diff = m.col_cost[j] * delta;
    const std::int64_t w = c.tally[k].objective_weight;
    return {diff < 0.0 ? w : (diff > 0.0 ? -w : 0), 0};
}

// The objective's bonus for that move: `+w` when it takes the point's
// objective below the target (`target_of`), `-w` when it takes it back
// above.  It reads the objective as it is now, which every move changes,
// so the scan and the escape add it when they weigh a move rather than the
// refresh storing it: a stored one would go stale for every column the move
// did not touch (cuOpt stores it, and leaves it stale until the column is
// refreshed).  A column's choice among its own candidates leaves it out.
__device__ std::int64_t objective_bonus(const GridModelView& m, const Climbers& c, std::int64_t k,
                                        std::int32_t j, double delta) {
    const Tally& t = c.tally[k];
    const double target = target_of(c, t);
    const bool was = t.objective < target;
    const bool is = t.objective + (m.col_cost[j] * delta) < target;
    const std::int64_t w = t.objective_weight;
    return was == is ? 0 : (is ? w : -w);
}

// Each row's LHS from the point, a warp per row in a fixed order: each lane
// sums its stride with Kahan compensation, then the lanes' pairs combine
// down a fixed shuffle tree with an exact two-sum, so the result is the
// same on every run.  `lhs - lhs_comp` is the compensated sum.
__global__ void recompute_lhs(GridModelView m, Climbers c, std::int32_t first, Gate gate) {
    const std::int64_t k = first + blockIdx.y;
    if (!runs(c, k, gate)) {
        return;
    }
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
__global__ void rebuild_violated(GridModelView m, Climbers c, std::int32_t first, Gate gate) {
    __shared__ BlockScan::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    if (!runs(c, k, gate)) {
        return;
    }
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
// column order: this thread's share, `at` of `stride`.
__device__ void flag_all(Climbers& c, std::int64_t k, std::int32_t ncol, std::int64_t at,
                         std::int64_t stride) {
    const std::int64_t n = (static_cast<std::int64_t>(ncol) + kWarp - 1) / kWarp;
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

__global__ void mark_all(Climbers c, std::int32_t first, std::int32_t ncol, Gate gate) {
    const std::int64_t k = first + blockIdx.y;
    if (!runs(c, k, gate)) {
        return;
    }
    flag_all(c, k, ncol, (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x,
             static_cast<std::int64_t>(gridDim.x) * blockDim.x);
}

using BlockReduce = cub::BlockReduce<Score, kThreads>;

// Cell `p`'s share of a move of its column by `delta`: each finite side of
// the cell's row (`side_score`).
__device__ Score cell_score(const GridModelView& m, const double* lhs,
                            const std::int32_t* weight_left, const std::int32_t* weight_right,
                            std::int64_t p, double delta) {
    const std::int32_t r = m.col_row[p];
    const double old_lhs = lhs[r];
    const double new_lhs = fma(m.col_value[p], delta, old_lhs);
    Score s{0, 0};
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
    return s;
}

// Candidate `value` for column `j` scored over the column's every cell.
// Valid on thread 0.
__device__ Score score_candidate(const GridModelView& m, const double* lhs,
                                 const std::int32_t* weight_left, const std::int32_t* weight_right,
                                 std::int32_t j, double delta, BlockReduce::TempStorage& tmp) {
    Score s{0, 0};
    for (std::int64_t p = std::int64_t{m.col_start[j]} + threadIdx.x; p < m.col_start[j + 1];
         p += kThreads) {
        const Score t = cell_score(m, lhs, weight_left, weight_right, p, delta);
        s.base += t.base;
        s.bonus += t.bonus;
    }
    return BlockReduce(tmp).Reduce(s, ScoreSum{});
}

// The MTM value of column `j`, at `x`, for a violated row `[lo, hi]` at
// `lhs` where the column's coefficient's reciprocal is `inverse`: the value
// that brings the row to its violated side, rounded on an integer column.
// Out of the column's bounds it is clamped to them, in either mode: cuOpt's
// objective-mode fallback (the design note's 4.2) takes the bound the move
// heads for, which from an in-bounds `x` is the bound the value passed, the
// clamp's own; from a point seeded out of bounds it could take the far,
// possibly infinite, bound, so the clamp is kept there too.
__device__ double mtm_value(const GridModelView& m, double lhs, double lo, double hi,
                            double inverse, std::int32_t j, double x) {
    const double target = lhs > hi + m.violation_tol ? hi : lo;
    const bool up = (target - lhs) * inverse > 0.0;
    double v = fma(target - lhs, inverse, x);
    if (m.col_is_int[j] != 0) {
        v = up ? ceil(v - m.equality_tol) : floor(v + m.equality_tol);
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
    refresh_candidates(GridModelView m, Climbers c, std::int32_t first, Gate gate) {
    __shared__ BlockReduce::TempStorage tmp;
    __shared__ Score best;
    __shared__ double best_value;
    const std::int64_t k = first + blockIdx.y;
    if (!runs(c, k, gate)) {
        return;
    }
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
            const Score s =
                ScoreSum{}(score_candidate(m, lhs, weight_left, weight_right, j, delta, tmp),
                           objective_share(m, c, k, j, delta));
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
                    consider(mtm_value(m, lhs[r], m.cell_lower[p], m.cell_upper[p],
                                       m.cell_inverse[p], j, x));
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

// The load-balanced refresh (`Options::load_balance`, #322): the block
// path's candidates and choice, with each candidate's column cut into
// 32-cell slices that are a warp's work item each, so a long column is
// spread over the grid rather than held by one block.  Technique after
// cuOpt's load-balanced FJ path; no code copied.  Four kernels:
// `lb_gather` lists each column's candidates, `lb_scan` sums their work,
// `lb_slice` scores a slice per warp (flips and MTM values in two
// launches, on two streams), `lb_finish` keeps each column's best.
//
// Exact and order-free: a score's parts are sums of `int32` weights and
// their halves, in `int64`, so the slices' `atomicAdd`s give the sum the
// block path's reduction does in any order.  The choice is the block
// path's total order: the larger `{base, bonus}`, then the smaller value,
// then the earlier candidate in cell order.  Readings taken here:
//   - Equal MTM values within one 32-cell chunk are scored once (the first
//     cell's, by `__match_any_sync` on the value's bits; from sm_70 on,
//     below which every candidate is kept), as cuOpt dedupes them.  Equal
//     values score alike, so the choice is the
//     block path's either way; across chunks they are scored again.
//   - The sums run in a fixed block per climber, not cuOpt's device-wide
//     scan: the refresh list's length is known only on the device, and a
//     step's list is the moved column's related columns.

constexpr unsigned kFullMask = 0xffffffffU;

__device__ std::int32_t lane_id() {
    return static_cast<std::int32_t>(threadIdx.x % kWarp);
}

// This warp's index in the grid's x extent, and the warps in it.
__device__ std::int64_t warp_id() {
    return ((static_cast<std::int64_t>(blockIdx.x) * kThreads) + threadIdx.x) / kWarp;
}
__device__ std::int64_t warp_count() {
    return static_cast<std::int64_t>(gridDim.x) * kWarps;
}

// Column `j`'s 32-cell slices.
__device__ std::int64_t slices(const GridModelView& m, std::int32_t j) {
    return (std::int64_t{m.col_start[j + 1]} - m.col_start[j] + kWarp - 1) / kWarp;
}

// Whether column `j` at `x` has only its flip, as `refresh_candidates`.
__device__ bool flips(const GridModelView& m, std::int32_t j, double x) {
    return m.col_is_bin[j] != 0 && (x == 0.0 || x == 1.0);
}

__device__ Score warp_sum(Score s) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        s.base += __shfl_down_sync(kFullMask, s.base, offset);
        s.bonus += __shfl_down_sync(kFullMask, s.bonus, offset);
    }
    return s;
}

// A warp per listed column: its candidate count, and a non-binary column's
// MTM candidates at its own cells, their scores zeroed; a flip's score
// zeroed.
__global__ void __launch_bounds__(kThreads)
    lb_gather(GridModelView m, Climbers c, std::int32_t first, Gate gate) {
    const std::int64_t k = first + blockIdx.y;
    if (!runs(c, k, gate)) {
        return;
    }
    const std::int32_t lane = lane_id();
    const std::int32_t count = c.refresh_count[k];
    const std::int32_t* list = c.refresh_list + (k * c.col_stride);
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::uint32_t* vbits = c.violated_bits + (k * c.row_words);
    double* value = c.lb_value + (k * c.cell_stride);
    Score* score = c.lb_score + (k * c.cell_stride);
    for (std::int64_t i = warp_id(); i < count; i += warp_count()) {
        const std::int32_t j = list[i];
        const double x = c.x[(k * c.col_stride) + j];
        std::int32_t n = 0;
        if (flips(m, j, x)) {
            n = 1;
            // Each score starts from its objective share; the slices add
            // the rows'.
            if (lane == 0) {
                c.lb_flip[(k * c.col_stride) + i] = objective_share(m, c, k, j, 1.0 - (2.0 * x));
            }
        } else {
            const std::int64_t start = m.col_start[j];
            const std::int64_t end = m.col_start[j + 1];
            for (std::int64_t q = start; q < end; q += kWarp) {
                const std::int64_t p = q + lane;
                bool candidate = false;
                double v = 0.0;
                if (p < end) {
                    const std::int32_t r = m.col_row[p];
                    if (bit(vbits, r)) {
                        v = mtm_value(m, lhs[r], m.cell_lower[p], m.cell_upper[p],
                                      m.cell_inverse[p], j, x);
                        candidate = v != x;
                    }
                }
                const unsigned any = __ballot_sync(kFullMask, candidate);
                bool keep = candidate;
#if __CUDA_ARCH__ >= 700
                if (candidate) {
                    const unsigned same = __match_any_sync(
                        any, static_cast<unsigned long long>(__double_as_longlong(v)));
                    keep = lane == __ffs(static_cast<int>(same)) - 1;
                }
#else
                static_cast<void>(any);
#endif
                const unsigned kept = __ballot_sync(kFullMask, keep);
                if (keep) {
                    const std::int64_t at =
                        start + n + __popc(kept & ((1U << static_cast<unsigned>(lane)) - 1U));
                    value[at] = v;
                    score[at] = objective_share(m, c, k, j, v - x);
                }
                n += __popc(kept);
            }
        }
        if (lane == 0) {
            c.lb_count[(k * c.col_stride) + i] = n;
        }
    }
}

// The scan's carry from tile to tile, called by the block's first warp.
struct WorkCarry {
    Work total;
    __device__ Work operator()(const Work& tile) {
        const Work before = total;
        total = WorkSum{}(total, tile);
        return before;
    }
};

using WorkScan = cub::BlockScan<Work, kThreads>;

// A block per climber: each listed column's work, a flip's slices or its
// candidates' slices, summed inclusively in list order, and the totals.
__global__ void __launch_bounds__(kThreads)
    lb_scan(GridModelView m, Climbers c, std::int32_t first, Gate gate) {
    __shared__ WorkScan::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    if (!runs(c, k, gate)) {
        return;
    }
    const std::int32_t count = c.refresh_count[k];
    const std::int32_t* list = c.refresh_list + (k * c.col_stride);
    WorkCarry carry{{0, 0}};
    for (std::int32_t tile = 0; tile < count; tile += kThreads) {
        const std::int32_t i = tile + static_cast<std::int32_t>(threadIdx.x);
        Work w{0, 0};
        if (i < count) {
            const std::int32_t j = list[i];
            const std::int64_t s = slices(m, j);
            if (flips(m, j, c.x[(k * c.col_stride) + j])) {
                w.flip = s;
            } else {
                w.general = c.lb_count[(k * c.col_stride) + i] * s;
            }
        }
        Work end;
        WorkScan(tmp).InclusiveScan(w, end, WorkSum{}, carry);
        if (i < count) {
            c.lb_end[(k * c.col_stride) + i] = end;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        c.lb_total[k] = carry.total;
    }
}

// The listed column, of `count`, whose work holds item `w`: the first
// whose inclusive end passes it.  `w` is below the total, so one does.
__device__ std::int32_t owner(const Work* end, std::int32_t count, std::int64_t w, bool flip) {
    std::int32_t lo = 0;
    std::int32_t hi = count - 1;
    while (lo < hi) {
        const std::int32_t mid = lo + ((hi - lo) / 2);
        if ((flip ? end[mid].flip : end[mid].general) > w) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

// A warp per work item, the flips' (`flip`) or the MTM candidates': the
// item's slice of its candidate's column, a cell per lane, summed over the
// warp and added into the candidate's score.
__global__ void __launch_bounds__(kThreads)
    lb_slice(GridModelView m, Climbers c, std::int32_t first, Gate gate, bool flip) {
    const std::int64_t k = first + blockIdx.y;
    if (!runs(c, k, gate)) {
        return;
    }
    const std::int32_t lane = lane_id();
    const std::int32_t count = c.refresh_count[k];
    const std::int32_t* list = c.refresh_list + (k * c.col_stride);
    const Work* ends = c.lb_end + (k * c.col_stride);
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::int32_t* weight_left = c.weight_left + (k * c.row_stride);
    const std::int32_t* weight_right = c.weight_right + (k * c.row_stride);
    const Work total = c.lb_total[k];
    const std::int64_t items = flip ? total.flip : total.general;
    for (std::int64_t w = warp_id(); w < items; w += warp_count()) {
        const std::int32_t i = owner(ends, count, w, flip);
        const Work before = i > 0 ? ends[i - 1] : Work{0, 0};
        const std::int64_t local = w - (flip ? before.flip : before.general);
        const std::int32_t j = list[i];
        const double x = c.x[(k * c.col_stride) + j];
        const std::int64_t start = m.col_start[j];
        std::int64_t slice = local;
        double v = 1.0 - x;
        Score* into = c.lb_flip + (k * c.col_stride) + i;
        if (!flip) {
            const std::int64_t s = slices(m, j);
            const std::int64_t at = (k * c.cell_stride) + start + (local / s);
            slice = local % s;
            v = c.lb_value[at];
            into = c.lb_score + at;
        }
        const std::int64_t p = start + (slice * kWarp) + lane;
        Score s{0, 0};
        if (p < m.col_start[j + 1]) {
            s = cell_score(m, lhs, weight_left, weight_right, p, v - x);
        }
        s = warp_sum(s);
        if (lane == 0) {
            // Two's complement: the unsigned sum is the signed one.
            atomicAdd(reinterpret_cast<unsigned long long*>(&into->base),
                      static_cast<unsigned long long>(s.base));
            atomicAdd(reinterpret_cast<unsigned long long*>(&into->bonus),
                      static_cast<unsigned long long>(s.bonus));
        }
    }
}

// A candidate in `lb_finish`'s choice: its score, value and place in cell
// order.
struct Pick {
    Score score;
    double value;
    std::int32_t index;
};

__device__ bool better(const Pick& a, const Pick& b) {
    if (a.score.base != b.score.base) {
        return a.score.base > b.score.base;
    }
    if (a.score.bonus != b.score.bonus) {
        return a.score.bonus > b.score.bonus;
    }
    if (a.value != b.value) {
        return a.value < b.value;
    }
    return a.index < b.index;
}

// A warp per listed column: its best candidate kept, or its own value and
// `kNoScore` without one, and its flag cleared, as `refresh_candidates`.
__global__ void __launch_bounds__(kThreads)
    lb_finish(GridModelView m, Climbers c, std::int32_t first, Gate gate) {
    const std::int64_t k = first + blockIdx.y;
    if (!runs(c, k, gate)) {
        return;
    }
    const std::int32_t lane = lane_id();
    const std::int32_t count = c.refresh_count[k];
    const std::int32_t* list = c.refresh_list + (k * c.col_stride);
    std::uint32_t* refresh = c.refresh + (k * c.col_words);
    for (std::int64_t i = warp_id(); i < count; i += warp_count()) {
        const std::int32_t j = list[i];
        const std::int64_t col = (k * c.col_stride) + j;
        const double x = c.x[col];
        Pick best{{kNoScore, kNoScore}, x, std::numeric_limits<std::int32_t>::max()};
        if (flips(m, j, x)) {
            if (lane == 0) {
                best = {c.lb_flip[(k * c.col_stride) + i], 1.0 - x, 0};
            }
        } else {
            const std::int32_t n = c.lb_count[(k * c.col_stride) + i];
            const std::int64_t at = (k * c.cell_stride) + m.col_start[j];
            for (std::int32_t t = lane; t < n; t += kWarp) {
                const Pick p{c.lb_score[at + t], c.lb_value[at + t], t};
                if (better(p, best)) {
                    best = p;
                }
            }
        }
        for (int offset = kWarp / 2; offset > 0; offset /= 2) {
            Pick other;
            other.score.base = __shfl_down_sync(kFullMask, best.score.base, offset);
            other.score.bonus = __shfl_down_sync(kFullMask, best.score.bonus, offset);
            other.value = __shfl_down_sync(kFullMask, best.value, offset);
            other.index = __shfl_down_sync(kFullMask, best.index, offset);
            if (better(other, best)) {
                best = other;
            }
        }
        if (lane == 0) {
            c.cand_base[col] = best.score.base;
            c.cand_bonus[col] = best.score.bonus;
            c.cand_value[col] = best.value;
            atomicAnd(&refresh[j / kWarp], ~(1U << static_cast<unsigned>(j % kWarp)));
        }
    }
}

// The lift and breakthrough moves (`Options::objective_moves`, #417;
// Local-MIP's, Lin et al., after cuOpt's `update_lift_moves` and
// `update_breakthrough_moves`).  Whether climber `k`'s step weighs lift moves
// (no row violated) and breakthrough moves (a finite target the point's
// objective is above, cuOpt's `incumbent > best`, its best being its saved
// objective minus 1e-4 as `target_of`'s is).  The kernel that writes the
// moves and the count that reads them ask in the same step, and nothing
// between them changes the answer, so every move the count reads was
// written that step: cuOpt's per-move stamp (`last_update == iteration`),
// kept in no memory.  cuOpt's compaction admits a breakthrough move from
// `incumbent >= best + 1e-6 - 1e-4` on, but only one stamped that step, which
// its kernel wrote only above `best`: the same test.
__device__ bool lifts(const Climbers& c, std::int64_t k) {
    return c.violated_count[k] == 0;
}

__device__ bool breaks(const Climbers& c, std::int64_t k) {
    const Tally& t = c.tally[k];
    const double target = target_of(c, t);
    return isfinite(target) && t.objective > target;
}

// `round(v)`, half away from zero as cuOpt's, as an `int64`, saturating short
// of `kNoScore`.
__device__ std::int64_t saturate(double v) {
    constexpr double kTop = 9223372036854775808.0;  // 2^63
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    const double r = round(v);
    if (r >= kTop) {
        return kMax;
    }
    if (r <= -kTop) {
        return -kMax;
    }
    return static_cast<std::int64_t>(r);
}

// cuOpt's `check_variable_within_bounds`: within column `j`'s bounds, give or
// take the integrality tolerance (`equality_tol`, as the MTM's rounding).
__device__ bool within(const GridModelView& m, std::int32_t j, double v) {
    return v <= m.col_upper[j] + m.equality_tol && v >= m.col_lower[j] - m.equality_tol;
}

struct DoubleMax {
    __device__ double operator()(double a, double b) const { return a > b ? a : b; }
};
struct DoubleMin {
    __device__ double operator()(double a, double b) const { return a < b ? a : b; }
};
using DoubleReduce = cub::BlockReduce<double, kThreads>;

// Column `j`'s lift move at `x`, a block's: the delta to the improving end
// of its lift-feasible interval, in which every row stays satisfied, 0 for
// none.  The interval starts at the column's bounds; each finite side of each
// of its rows, at slack `s` (signed so the side is `s >= 0`), ends it at the
// side's delta, floored or ceiled on an integer column towards `x`, or at 0
// when `|s|` is within `violation_tol`, the side tight; a delta that leaves
// the column's bounds ends nothing.  Crossing ends make it empty, and an end
// out of bounds is 0.  Valid on thread 0.  Readings: cuOpt's corrected
// tolerance is `violation_tol`; an infinite side, which cuOpt processes, is
// skipped, which ends nothing either way (its delta is infinite, out of a
// finite bound and no end inside an infinite one); a thread stops at a
// crossing, as cuOpt's, which tightening only keeps crossed.  At a point
// within its bounds violating no row a lower end's delta is at most 0 and an
// upper end's at least 0, so zeroing and tightening commute, and the result
// does not depend on which thread takes which cell, nor in what order.  A
// point past a bound by at most `equality_tol` (where a move may leave it)
// moves the ends by at most that, within the no-move test either way.
__device__ double lift_delta(const GridModelView& m, const double* lhs, std::int32_t j, double x,
                             DoubleReduce::TempStorage& tmp) {
    double lower = m.col_lower[j] - x;
    double upper = m.col_upper[j] - x;
    const bool integer = m.col_is_int[j] != 0;
    for (std::int64_t p = std::int64_t{m.col_start[j]} + threadIdx.x;
         p < m.col_start[j + 1] && lower < upper; p += kThreads) {
        const double a = m.col_value[p];
        const double l = lhs[m.col_row[p]];
        for (int side = 0; side < 2; ++side) {
            const bool upper_side = side == 1;
            const double bound = upper_side ? m.cell_upper[p] : m.cell_lower[p];
            if (!isfinite(bound)) {
                continue;
            }
            // cuOpt's `get_mtm_for_bound`: slack `sign (bound - lhs)` and
            // delta `slack / (a sign)`, the same `(bound - lhs) / a`.
            const double slack = upper_side ? bound - l : l - bound;
            // The side bounds the move from below: cuOpt's `a * sign < 0`.
            const bool from_below = upper_side ? a < 0.0 : a > 0.0;
            double delta = (bound - l) / a;
            if (integer) {
                delta = from_below ? ceil(delta) : floor(delta);
            }
            if (fabs(slack) <= m.violation_tol) {
                (from_below ? lower : upper) = 0.0;
            } else if (!within(m, j, x + delta)) {
                continue;
            } else if (from_below) {
                lower = fmax(lower, delta);
            } else {
                upper = fmin(upper, delta);
            }
        }
    }
    lower = DoubleReduce(tmp).Reduce(lower, DoubleMax{});
    __syncthreads();
    upper = DoubleReduce(tmp).Reduce(upper, DoubleMin{});
    if (lower >= upper) {
        lower = 0.0;
        upper = 0.0;
    }
    if (!within(m, j, x + lower)) {
        lower = 0.0;
    }
    if (!within(m, j, x + upper)) {
        upper = 0.0;
    }
    const double delta = m.col_cost[j] < 0.0 ? upper : lower;
    return isfinite(delta) ? delta : 0.0;
}

// Column `j`'s breakthrough value at `x` (cuOpt's `get_breakthrough_move`):
// the step `(target - objective) / c` that takes the point's objective to
// the target, floored (`c > 0`) or ceiled past the integrality tolerance on
// an integer column, and the bound the step heads for when it leaves the
// column's bounds.
__device__ double breakthrough_value(const GridModelView& m, const Tally& t, double target,
                                     std::int32_t j, double x) {
    const double cost = m.col_cost[j];
    const double step = (target - t.objective) / cost;
    double v = x + step;
    if (m.col_is_int[j] != 0) {
        v = cost > 0.0 ? floor(x + step + m.equality_tol) : ceil(x + step - m.equality_tol);
    }
    if (!within(m, j, v)) {
        v = cost > 0.0 ? m.col_lower[j] : m.col_upper[j];
    }
    return v;
}

// A block per objective column at a time: each step's lift moves (while no
// row is violated) and breakthrough moves (non-binary columns, while the
// point is above a finite target), as `lifts` and `breaks` decide.  A lift
// move scores `round(-c delta)` (saturating, bonus 0), the objective's raw
// gain as cuOpt's; a breakthrough move scores over the column as a
// candidate, with the objective's base share.  No move is the value `x` and
// `kNoScore`: cuOpt leaves a move of a delta within the integrality tolerance
// unstamped.  The kernel strides the model's objective columns
// (`obj_cols`, cuOpt's `objective_vars`), so a column without a cost is
// never weighed.  Charges nothing: a substitute charges as
// the move it is (the design note on #315, section 9).
__global__ void __launch_bounds__(kThreads)
    objective_moves(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ BlockReduce::TempStorage tmp;
    __shared__ DoubleReduce::TempStorage interval;
    const std::int64_t k = first + blockIdx.y;
    if (!c.objective_moves || halted(c) || c.tally[k].finished != 0) {
        return;
    }
    const bool lift = lifts(c, k);
    const bool breakthrough = breaks(c, k);
    if (!lift && !breakthrough) {
        return;
    }
    const double target = target_of(c, c.tally[k]);
    const std::int64_t base = k * c.col_stride;
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::int32_t* weight_left = c.weight_left + (k * c.row_stride);
    const std::int32_t* weight_right = c.weight_right + (k * c.row_stride);
    for (std::int32_t o = static_cast<std::int32_t>(blockIdx.x); o < m.nobj;
         o += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t j = m.obj_cols[o];
        const double cost = m.col_cost[j];
        const std::int64_t col = base + j;
        const double x = c.x[col];
        if (lift) {
            const double delta = lift_delta(m, lhs, j, x, interval);
            if (threadIdx.x == 0) {
                const bool moves = fabs(delta) > m.equality_tol;
                c.lift_value[col] = moves ? x + delta : x;
                c.lift_base[col] = moves ? saturate(-cost * delta) : kNoScore;
            }
        }
        if (breakthrough && m.col_is_bin[j] == 0) {
            const double v = breakthrough_value(m, c.tally[k], target, j, x);
            if (fabs(v - x) <= m.equality_tol || !isfinite(v)) {
                if (threadIdx.x == 0) {
                    c.break_value[col] = x;
                    c.break_base[col] = kNoScore;
                    c.break_bonus[col] = kNoScore;
                }
            } else {
                const double delta = v - x;
                const Score s =
                    ScoreSum{}(score_candidate(m, lhs, weight_left, weight_right, j, delta, tmp),
                               objective_share(m, c, k, j, delta));
                if (threadIdx.x == 0) {
                    c.break_value[col] = v;
                    c.break_base[col] = s.base;
                    c.break_bonus[col] = s.bonus;
                }
            }
        }
        __syncthreads();
    }
}

enum class Substitute : std::uint8_t { kNone, kLift, kBreakthrough };

// The move climber `k`'s step admits column `j` with in its
// candidate's place, once the tabu admitted the candidate and its base did
// not (cuOpt's `admits_move`): its lift move, else its breakthrough move, the
// first weighed this step whose base is positive.
__device__ Substitute substitute(const GridModelView& m, const Climbers& c, std::int64_t k,
                                 std::int32_t j) {
    if (!c.objective_moves || m.col_cost[j] == 0.0) {
        return Substitute::kNone;
    }
    const std::int64_t col = (k * c.col_stride) + j;
    if (lifts(c, k) && c.lift_base[col] > 0) {
        return Substitute::kLift;
    }
    if (m.col_is_bin[j] == 0 && breaks(c, k) && c.break_base[col] > 0) {
        return Substitute::kBreakthrough;
    }
    return Substitute::kNone;
}

// Admissible: climber `k`'s column whose candidate, with the tabu, the
// direction tabu admits, and whose candidate's base is positive (`kNoScore`
// is not) or which has a substitute (`substitute`, which takes no tabu test of
// its own, as cuOpt's).  Asked once a column a step, by `count_admissible`,
// before `substitute_moves` overwrites what it reads: every later reader goes
// by the bitmap.
__device__ bool admissible(const GridModelView& m, const Climbers& c, const Choice& ch,
                           std::int64_t k, std::int32_t j) {
    const std::int64_t col = (k * c.col_stride) + j;
    if (c.cand_base[col] <= 0 && substitute(m, c, k, j) == Substitute::kNone) {
        return false;
    }
    return !ch.tabu || admitted(m, c, ch, k, j, c.cand_value[col] - c.x[col], GridTabu::kStrong);
}

// This block's share of a climber's admissible bitmap, whole words `[lo, hi)`
// so no word spans two blocks: the shares are contiguous and in block order,
// so a column's rank among the admissible ones is the earlier blocks' counts
// plus its rank in its own share, the place a compacted ascending list would
// give it.
struct WordShare {
    std::int64_t lo;
    std::int64_t hi;
};

__device__ WordShare word_share(std::int32_t ncol) {
    const std::int64_t n = (static_cast<std::int64_t>(ncol) + kWarp - 1) / kWarp;
    const std::int64_t share = (n + kStepBlocks - 1) / kStepBlocks;
    const std::int64_t lo = min(static_cast<std::int64_t>(blockIdx.x) * share, n);
    return {lo, min(lo + share, n)};
}

using CountReduce = cub::BlockReduce<std::int32_t, kThreads>;

// A grid per climber, a warp per bitmap word at a time: the step's admissible
// columns (`admissible`), as a bitmap and a count per block.  A finished
// climber's step and a halted one write neither.
__global__ void __launch_bounds__(kThreads)
    count_admissible(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    __shared__ CountReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.y;
    if (halted(c) || c.tally[k].finished != 0) {
        return;
    }
    const WordShare share = word_share(m.ncol);
    std::uint32_t* words = c.admissible_bits + (k * c.col_words);
    std::int32_t count = 0;
    for (std::int64_t w = share.lo + (threadIdx.x / kWarp); w < share.hi; w += kWarps) {
        const std::int64_t j = (w * kWarp) + lane_id();
        const bool in = j < m.ncol && admissible(m, c, ch, k, static_cast<std::int32_t>(j));
        const std::uint32_t word = __ballot_sync(kFullMask, in);
        if (lane_id() == 0) {
            words[w] = word;
        }
        count += in ? 1 : 0;
    }
    const std::int32_t total = CountReduce(tmp).Sum(count);
    if (threadIdx.x == 0) {
        c.block_admissible[(k * kStepBlocks) + blockIdx.x] = total;
    }
}

// A grid per climber over its admissible bitmap, a thread per word at a time:
// each column admitted by a substitute takes it as its candidate, value and
// score (a lift move's bonus 0), as cuOpt's `admits_move` overwrites the
// column's jump move.  It stays the column's candidate until the column's
// next refresh, so a later step tests the tabu on it and may take it, as
// cuOpt's does.
__global__ void __launch_bounds__(kThreads)
    substitute_moves(GridModelView m, Climbers c, std::int32_t first) {
    const std::int64_t k = first + blockIdx.y;
    if (!c.objective_moves || halted(c) || c.tally[k].finished != 0) {
        return;
    }
    const std::uint32_t* words = c.admissible_bits + (k * c.col_words);
    const std::int64_t n = (static_cast<std::int64_t>(m.ncol) + kWarp - 1) / kWarp;
    for (std::int64_t w = (static_cast<std::int64_t>(blockIdx.x) * kThreads) + threadIdx.x; w < n;
         w += static_cast<std::int64_t>(gridDim.x) * kThreads) {
        for (std::uint32_t word = words[w]; word != 0; word &= word - 1U) {
            const auto j =
                static_cast<std::int32_t>((w * kWarp) + __ffs(static_cast<int>(word)) - 1);
            const std::int64_t col = (k * c.col_stride) + j;
            if (c.cand_base[col] > 0) {
                continue;
            }
            switch (substitute(m, c, k, j)) {
                case Substitute::kLift:
                    c.cand_value[col] = c.lift_value[col];
                    c.cand_base[col] = c.lift_base[col];
                    c.cand_bonus[col] = 0;
                    break;
                case Substitute::kBreakthrough:
                    c.cand_value[col] = c.break_value[col];
                    c.cand_base[col] = c.break_base[col];
                    c.cand_bonus[col] = c.break_bonus[col];
                    break;
                case Substitute::kNone:
                    break;
            }
        }
    }
}

using KeyReduce = cub::BlockReduce<Key, kThreads>;

// Each block's best key over its share of the columns (`word_share`) in the
// scan: `min(max_scanned, A)` admissible columns, taken cyclically from the
// drawn offset, a small move skipped within the small-move tenure (with the
// tabu).  A column's rank is the earlier blocks' counts plus the block scan of
// its tile's bits.  The block whose share holds the random pick's drawn rank
// writes its column for `select_reduce`, whether or not the step takes it.
__global__ void __launch_bounds__(kThreads)
    select_block(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    __shared__ KeyReduce::TempStorage tmp;
    __shared__ BlockScan::TempStorage scan;
    __shared__ std::int32_t shared_before;
    __shared__ std::int32_t shared_own;
    const std::int64_t k = first + blockIdx.y;
    if (halted(c) || c.tally[k].finished != 0) {
        return;
    }
    // The earlier blocks' counts, this block's own and the climber's.
    const std::int32_t counted =
        threadIdx.x < kStepBlocks ? c.block_admissible[(k * kStepBlocks) + threadIdx.x] : 0;
    std::int32_t at = 0;
    std::int32_t a = 0;
    BlockScan(scan).ExclusiveSum(counted, at, a);
    if (threadIdx.x == blockIdx.x) {
        shared_before = at;
        shared_own = counted;
    }
    __syncthreads();
    const std::int32_t before = shared_before;
    const std::int32_t own = shared_own;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        c.admissible_count[k] = a;
    }
    Key best = kNoKey;
    if (own > 0) {
        const auto climber = static_cast<std::int32_t>(k);
        const std::int32_t scanned = min(a, ch.max_scanned);
        const std::int32_t offset =
            grid_below(grid_draw(c.seeds[k], climber, c.steps[k], GridDraw::kOffset), a);
        const std::int32_t random =
            grid_below(grid_draw(c.seeds[k], climber, c.steps[k], GridDraw::kRandomIndex), a);
        const std::uint32_t* words = c.admissible_bits + (k * c.col_words);
        const std::int64_t col = k * c.col_stride;
        const WordShare share = word_share(m.ncol);
        std::int32_t seen = 0;
        for (std::int64_t tile = share.lo; tile < share.hi && seen < own; tile += kWarps) {
            const std::int64_t w = tile + (threadIdx.x / kWarp);
            const bool in =
                w < share.hi && ((words[w] >> static_cast<unsigned>(lane_id())) & 1U) != 0;
            std::int32_t total = 0;
            BlockScan(scan).ExclusiveSum(in ? 1 : 0, at, total);
            const std::int32_t rank = before + seen + at;
            seen += total;
            __syncthreads();
            if (!in) {
                continue;
            }
            const auto j = static_cast<std::int32_t>((w * kWarp) + lane_id());
            if (rank == random) {
                c.random_col[k] = j;
            }
            const std::int32_t from = rank < offset ? rank - offset + a : rank - offset;
            if (from >= scanned ||
                (ch.tabu && !admitted(m, c, ch, k, j, c.cand_value[col + j] - c.x[col + j],
                                      GridTabu::kScan))) {
                continue;
            }
            std::int64_t bonus = c.cand_bonus[col + j];
            if (c.objective) {
                bonus += objective_bonus(m, c, k, j, c.cand_value[col + j] - c.x[col + j]);
            }
            const Key key{c.cand_base[col + j], bonus, j};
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
// note's order (4.6), each overriding it.  Writes the step's move and
// flags: no move is a local minimum; a finished climber does not step.
// Charges the scan's sample when its own pick is taken, also when the
// small-move filter left it nothing, a minimum (cuOpt's scan then finds no
// variable and its random pick alone can still move).
__global__ void __launch_bounds__(kThreads)
    select_reduce(Climbers c, std::int32_t first, Choice ch) {
    __shared__ KeyReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    if (halted(c)) {
        return;
    }
    const Key key = threadIdx.x < kStepBlocks ? c.keys[(k * kStepBlocks) + threadIdx.x] : kNoKey;
    const Key best = KeyReduce(tmp).Reduce(key, KeyMax{});
    if (threadIdx.x != 0) {
        return;
    }
    Tally& t = c.tally[k];
    t.full_refresh = 0;
    c.move_col[k] = -1;
    t.active = t.finished == 0 ? 1 : 0;
    t.minimum = 0;
    if (t.active == 0) {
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
            if (grid_uniform(grid_draw(seed, climber, step, GridDraw::kRandomPick)) <
                ch.random_pick_probability) {
                j = c.random_col[k];
            } else {
                j = best.index;
                charge(t, static_cast<unsigned long long>(min(kEffortSample, a)));
            }
        }
    }
    c.move_col[k] = j;
    if (j >= 0) {
        c.move_value[k] = c.cand_value[(k * c.col_stride) + j];
    } else {
        t.minimum = 1;
    }
}

// A local minimum's weights, a grid per climber: with the smoothing
// chance, every satisfied row's weights `-1`, floored at 0; else each
// violated row's violated side `+1`, saturating at `INT32_MAX`.  Charges
// the rows whose weights changed.  In the objective mode the objective
// weight moves too, charged `n` when it changes: a bump with no row
// violated raises it by 1 (saturating), a smoothing at a point not below
// the target lowers it by 1, floored at 0.
__global__ void minimum_weights(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    const std::int64_t k = first + blockIdx.y;
    Tally& t = c.tally[k];
    if (halted(c) || t.minimum == 0) {
        return;
    }
    const bool smooth = grid_uniform(grid_draw(c.seeds[k], static_cast<std::int32_t>(k), c.steps[k],
                                               GridDraw::kSmooth)) < ch.smoothing_probability;
    std::int32_t* left = c.weight_left + (k * c.row_stride);
    std::int32_t* right = c.weight_right + (k * c.row_stride);
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::int64_t at = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    unsigned long long cells = 0;
    if (smooth) {
        const std::uint32_t* bits = c.violated_bits + (k * c.row_words);
        for (std::int64_t r = at; r < m.nrow; r += stride) {
            if (bit(bits, static_cast<std::int32_t>(r)) || (left[r] == 0 && right[r] == 0)) {
                continue;
            }
            left[r] = max(left[r] - 1, 0);
            right[r] = max(right[r] - 1, 0);
            cells += row_length(m, static_cast<std::int32_t>(r));
        }
    } else {
        const std::int32_t* list = c.violated + (k * c.row_stride);
        const std::int32_t count = c.violated_count[k];
        for (std::int64_t i = at; i < count; i += stride) {
            const std::int32_t r = list[i];
            std::int32_t& w = lhs[r] > m.row_upper[r] + m.violation_tol ? right[r] : left[r];
            if (w < INT32_MAX) {
                ++w;
            }
            cells += row_length(m, r);
        }
    }
    if (c.objective && at == 0) {
        std::int32_t& w = t.objective_weight;
        // A saturated bump is charged as a row's is.
        const bool lower = smooth && w > 0 && t.objective >= target_of(c, t);
        const bool raise = !smooth && c.violated_count[k] == 0;
        if (lower || raise) {
            w += raise ? (w < INT32_MAX ? 1 : 0) : -1;
            cells += static_cast<unsigned long long>(m.ncol);
        }
    }
    charge(t, cells);
}

// A local minimum's escape row, a block per climber: the `r`-th violated
// row in row order for a drawn `r`, by a prefix count over the bitmap;
// -1 with no row violated.
__global__ void __launch_bounds__(kThreads)
    escape_row(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ BlockScan::TempStorage tmp;
    __shared__ std::int32_t found;
    const std::int64_t k = first + blockIdx.x;
    Tally& t = c.tally[k];
    if (halted(c) || t.minimum == 0) {
        return;
    }
    const std::int32_t count = c.violated_count[k];
    if (count == 0) {
        if (threadIdx.x == 0) {
            t.escape_row = -1;
        }
        return;
    }
    const std::int32_t want = grid_below(
        grid_draw(c.seeds[k], static_cast<std::int32_t>(k), c.steps[k], GridDraw::kEscapeRow),
        count);
    const std::uint32_t* bits = c.violated_bits + (k * c.row_words);
    const std::int64_t nwords = (static_cast<std::int64_t>(m.nrow) + kWarp - 1) / kWarp;
    if (threadIdx.x == 0) {
        found = -1;
    }
    __syncthreads();
    std::int32_t before = 0;
    for (std::int64_t tile = 0; tile < nwords; tile += kThreads) {
        const std::int64_t w = tile + threadIdx.x;
        std::uint32_t word = w < nwords ? bits[w] : 0U;
        const auto ones = static_cast<std::int32_t>(__popc(word));
        std::int32_t at = 0;
        std::int32_t total = 0;
        BlockScan(tmp).ExclusiveSum(ones, at, total);
        at += before;
        if (want >= at && want < at + ones) {
            for (std::int32_t skip = want - at; skip > 0; --skip) {
                word &= word - 1U;
            }
            found = static_cast<std::int32_t>((w * kWarp) + __ffs(static_cast<int>(word)) - 1);
        }
        before += total;
        __syncthreads();
        if (before > want) {
            break;
        }
    }
    if (threadIdx.x == 0) {
        t.escape_row = found;
    }
}

// The escape's candidates, a grid per climber: each column of the escape
// row, a block per column at a time, takes its MTM value for that row,
// scored over its column; a reversal is skipped: with the tabu the weak
// tabu's, of the step before's move, else of the last applied move.  Each
// block's best key, its index the cell's place in the row.
__global__ void __launch_bounds__(kThreads)
    escape_block(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    __shared__ BlockReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.y;
    const Tally& t = c.tally[k];
    if (halted(c) || t.minimum == 0) {
        return;
    }
    Key best = kNoKey;
    const std::int32_t r = t.escape_row;
    if (r >= 0) {
        const double* x = c.x + (k * c.col_stride);
        const double* lhs = c.lhs + (k * c.row_stride);
        const std::int32_t* weight_left = c.weight_left + (k * c.row_stride);
        const std::int32_t* weight_right = c.weight_right + (k * c.row_stride);
        // 64-bit, so a block's step past a row ending near `INT32_MAX` cells
        // does not wrap.
        const std::int64_t begin = m.row_start[r];
        for (std::int64_t q = begin + blockIdx.x; q < m.row_start[r + 1]; q += gridDim.x) {
            const std::int32_t j = m.row_index[q];
            const double v =
                mtm_value(m, lhs[r], m.row_lower[r], m.row_upper[r], 1.0 / m.row_value[q], j, x[j]);
            const double delta = v - x[j];
            const bool reverses = ch.tabu ? !admitted(m, c, ch, k, j, delta, GridTabu::kWeak)
                                          : j == t.last_col && (delta > 0.0 ? 1 : -1) != t.last_dir;
            if (delta == 0.0 || reverses) {
                continue;
            }
            const Score s =
                ScoreSum{}(score_candidate(m, lhs, weight_left, weight_right, j, delta, tmp),
                           objective_share(m, c, k, j, delta));
            const Key key{s.base, s.bonus + objective_bonus(m, c, k, j, delta),
                          static_cast<std::int32_t>(q - begin)};
            if (threadIdx.x == 0 && greater(key, best)) {
                best = key;
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        c.keys[(k * kStepBlocks) + blockIdx.x] = best;
    }
}

// A block per climber: the escape's best key becomes the step's move (none
// without one), the minimum is counted, and the step ends in a full
// refresh; past `minima_for_exit` the climber is finished from the next
// step on.
__global__ void __launch_bounds__(kThreads)
    escape_reduce(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    __shared__ KeyReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    Tally& t = c.tally[k];
    if (halted(c) || t.minimum == 0) {
        return;
    }
    const Key key = threadIdx.x < kStepBlocks ? c.keys[(k * kStepBlocks) + threadIdx.x] : kNoKey;
    const Key best = KeyReduce(tmp).Reduce(key, KeyMax{});
    if (threadIdx.x != 0) {
        return;
    }
    t.escape_base[0] = best.base;
    t.escape_bonus[0] = best.bonus;
    for (std::int32_t e = 1; e < 3; ++e) {
        t.escape_base[e] = kNoScore;
        t.escape_bonus[e] = kNoScore;
    }
    t.escape_taken = best.index >= 0 ? 1 : 0;
    if (best.index >= 0) {
        const std::int32_t r = t.escape_row;
        const std::int32_t q = m.row_start[r] + best.index;
        const std::int32_t j = m.row_index[q];
        c.move_col[k] = j;
        c.move_value[k] =
            mtm_value(m, c.lhs[(k * c.row_stride) + r], m.row_lower[r], m.row_upper[r],
                      1.0 / m.row_value[q], j, c.x[(k * c.col_stride) + j]);
    }
    ++t.minima;
    ++t.since_improvement;
    t.full_refresh = 1;
    if (t.since_improvement > static_cast<std::uint64_t>(ch.minima_for_exit)) {
        t.finished = 1;
    }
}

// The objective escapes (#418, `Options::objective_moves`; cuOpt's
// `handle_local_minimum_kernel` after its MTM, K:1398-1437 of the design
// note on #315, section 6), each a no-op for a climber not at a minimum.
// Escape 2, while the point is above a finite target: every objective
// column's breakthrough value at its point, under the strong tabu (with
// `Options::tabu`), scored as the first escape scores, the grid's best key
// replacing the first escape's move only when strictly better, `(base,
// bonus)` as cuOpt's `bm_best_score > best_score`.  Binary columns are
// weighed too: cuOpt's escape walks its objective columns with
// `get_breakthrough_move`, without the step's non-binary filter.
__device__ bool escape_breaks(const Climbers& c, std::int64_t k) {
    return c.objective_moves && !halted(c) && c.tally[k].minimum != 0 && breaks(c, k);
}

__global__ void __launch_bounds__(kThreads)
    escape_break_block(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    __shared__ BlockReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.y;
    if (!escape_breaks(c, k)) {
        return;
    }
    const Tally& t = c.tally[k];
    const double target = target_of(c, t);
    const double* x = c.x + (k * c.col_stride);
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::int32_t* weight_left = c.weight_left + (k * c.row_stride);
    const std::int32_t* weight_right = c.weight_right + (k * c.row_stride);
    Key best = kNoKey;
    for (std::int32_t o = static_cast<std::int32_t>(blockIdx.x); o < m.nobj;
         o += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t j = m.obj_cols[o];
        const double v = breakthrough_value(m, t, target, j, x[j]);
        const double delta = v - x[j];
        if (fabs(delta) <= m.equality_tol || !isfinite(v) ||
            (ch.tabu && !admitted(m, c, ch, k, j, delta, GridTabu::kStrong))) {
            continue;
        }
        const Score s =
            ScoreSum{}(score_candidate(m, lhs, weight_left, weight_right, j, delta, tmp),
                       objective_share(m, c, k, j, delta));
        const Key key{s.base, s.bonus + objective_bonus(m, c, k, j, delta), j};
        if (threadIdx.x == 0 && greater(key, best)) {
            best = key;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        c.keys[(k * kStepBlocks) + blockIdx.x] = best;
    }
}

__device__ bool beats(std::int64_t base, std::int64_t bonus, std::int64_t than_base,
                      std::int64_t than_bonus) {
    return base != than_base ? base > than_base : bonus > than_bonus;
}

__global__ void __launch_bounds__(kThreads)
    escape_break_reduce(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ KeyReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    if (!escape_breaks(c, k)) {
        return;
    }
    const Key key = threadIdx.x < kStepBlocks ? c.keys[(k * kStepBlocks) + threadIdx.x] : kNoKey;
    const Key best = KeyReduce(tmp).Reduce(key, KeyMax{});
    if (threadIdx.x != 0) {
        return;
    }
    Tally& t = c.tally[k];
    t.escape_base[1] = best.base;
    t.escape_bonus[1] = best.bonus;
    if (best.index >= 0 && beats(best.base, best.bonus, t.escape_base[0], t.escape_bonus[0])) {
        const std::int32_t j = best.index;
        c.move_col[k] = j;
        c.move_value[k] = breakthrough_value(m, t, target_of(c, t), j, c.x[(k * c.col_stride) + j]);
        t.escape_taken = 2;
    }
}

// Column `j`'s MTM value at `x` for a satisfied row `[lo, hi]` at `lhs`, its
// coefficient `a` (cuOpt's `get_mtm_for_constraint` and `compute_best_mtm`
// over satisfied rows): the row's first finite side, the lower first, made
// tight; on an integer column rounded `floor(. + tol)` when `a * sign > 0`
// (`sign` -1 for the lower side, +1 for the upper), else `ceil(. - tol)`;
// past the column's bounds the lower bound when `a * sign > 0`, else the
// upper, cuOpt's objective-mode fallback read literally, which from a
// satisfied row is the bound the move heads away from (a violated row's
// MTM clamps, `mtm_value`, where the two agree).  Not finite when that
// bound is infinite, nor for a free row (the grid model keeps them), which
// has no side to make tight.
__device__ double satisfied_mtm_value(const GridModelView& m, double lhs, double lo, double hi,
                                      double a, std::int32_t j, double x) {
    const bool lower = isfinite(lo);
    if (!lower && !isfinite(hi)) {
        return NAN;
    }
    const double side = lower ? lo : hi;
    const bool positive = (a > 0.0) != lower;  // `a * sign > 0`
    double v = x + ((side - lhs) / a);
    if (m.col_is_int[j] != 0) {
        v = positive ? floor(v + m.equality_tol) : ceil(v - m.equality_tol);
    }
    if (v < m.col_lower[j] || v > m.col_upper[j]) {
        v = positive ? m.col_lower[j] : m.col_upper[j];
    }
    return m.col_is_int[j] != 0 ? round(v) : v;
}

// Escape 3, only when the first two gave no move: each objective column of
// a non-fixed range takes the best of its satisfied rows' MTM values, each
// row sampled with probability `min(1, kSatisfiedRowSample / rows)`, each value
// scored over the column as the first escape scores, ties to the smaller
// value; the column then passes the strong tabu (with `Options::tabu`), and
// the grid's best key is the move only with a positive base (K:1431).
// cuOpt's satisfied-mode moves ask for a finite objective, which the point's
// always is, and draw their samples from one stream per column seeded by
// the iteration alone, so every column draws the same sequence; here each
// cell's draw is its own (`GridDraw::kSatRow`, the cell mixed in), counter
// based as every draw.  cuOpt's numerical-stability filter
// (`move_numerically_stable`) is left out, as from every MTM candidate here.
__device__ bool escape_satisfied(const Climbers& c, std::int64_t k) {
    return c.objective_moves && !halted(c) && c.tally[k].minimum != 0 && c.move_col[k] < 0 &&
           isfinite(c.tally[k].objective);
}

__global__ void __launch_bounds__(kThreads)
    escape_sat_block(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    __shared__ BlockReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.y;
    if (!escape_satisfied(c, k)) {
        return;
    }
    const double* x = c.x + (k * c.col_stride);
    const double* lhs = c.lhs + (k * c.row_stride);
    const std::int32_t* weight_left = c.weight_left + (k * c.row_stride);
    const std::int32_t* weight_right = c.weight_right + (k * c.row_stride);
    const std::uint32_t* bits = c.violated_bits + (k * c.row_words);
    const std::uint64_t draws =
        grid_draw(c.seeds[k], static_cast<std::int32_t>(k), c.steps[k], GridDraw::kSatRow);
    Key best = kNoKey;
    double best_value = 0.0;
    for (std::int32_t o = static_cast<std::int32_t>(blockIdx.x); o < m.nobj;
         o += static_cast<std::int32_t>(gridDim.x)) {
        const std::int32_t j = m.obj_cols[o];
        if (m.col_lower[j] == m.col_upper[j]) {
            continue;
        }
        const std::int32_t begin = m.col_start[j];
        const std::int32_t end = m.col_start[j + 1];
        const double chance = fmin(1.0, kSatisfiedRowSample / static_cast<double>(end - begin));
        Score column{kNoScore, kNoScore};
        double value = x[j];
        for (std::int32_t p = begin; p < end; ++p) {
            const std::int32_t r = m.col_row[p];
            if (bit(bits, r) ||
                grid_uniform(grid_mix(draws ^ static_cast<std::uint64_t>(p))) > chance) {
                continue;
            }
            const double v = satisfied_mtm_value(m, lhs[r], m.cell_lower[p], m.cell_upper[p],
                                                 m.col_value[p], j, x[j]);
            const double delta = v - x[j];
            if (!isfinite(v) || fabs(delta) <= m.equality_tol) {
                continue;
            }
            Score s = ScoreSum{}(score_candidate(m, lhs, weight_left, weight_right, j, delta, tmp),
                                 objective_share(m, c, k, j, delta));
            s.bonus += objective_bonus(m, c, k, j, delta);
            if (threadIdx.x == 0 &&
                (beats(s.base, s.bonus, column.base, column.bonus) ||
                 (s.base == column.base && s.bonus == column.bonus && v < value))) {
                column = s;
                value = v;
            }
            __syncthreads();
        }
        if (threadIdx.x != 0 || column.base == kNoScore) {
            continue;
        }
        const double delta = value - x[j];
        if (ch.tabu && !admitted(m, c, ch, k, j, delta, GridTabu::kStrong)) {
            continue;
        }
        const Key key{column.base, column.bonus, j};
        if (greater(key, best)) {
            best = key;
            best_value = value;
        }
    }
    if (threadIdx.x == 0) {
        c.keys[(k * kStepBlocks) + blockIdx.x] = best;
        c.key_value[(k * kStepBlocks) + blockIdx.x] = best_value;
    }
}

__global__ void __launch_bounds__(kThreads) escape_sat_reduce(Climbers c, std::int32_t first) {
    __shared__ KeyReduce::TempStorage tmp;
    __shared__ Key best;
    const std::int64_t k = first + blockIdx.x;
    if (!escape_satisfied(c, k)) {
        return;
    }
    const Key key = threadIdx.x < kStepBlocks ? c.keys[(k * kStepBlocks) + threadIdx.x] : kNoKey;
    const Key reduced = KeyReduce(tmp).Reduce(key, KeyMax{});
    if (threadIdx.x == 0) {
        best = reduced;
    }
    __syncthreads();
    // The block whose key won, found by its column: blocks stride disjoint
    // columns, so exactly one holds it.
    if (best.index < 0 || threadIdx.x >= kStepBlocks ||
        c.keys[(k * kStepBlocks) + threadIdx.x].index != best.index) {
        return;
    }
    Tally& t = c.tally[k];
    t.escape_base[2] = best.base;
    t.escape_bonus[2] = best.bonus;
    if (best.base > 0) {
        c.move_col[k] = best.index;
        c.move_value[k] = c.key_value[(k * kStepBlocks) + threadIdx.x];
        t.escape_taken = 3;
    }
}

// A block per climber: the move's column takes its candidate value `v`, and
// its rows `+= a * (v - x)`, the delta its candidate was scored with, as
// their new LHS (Kahan) and violated bits; then the violated list takes its
// entering and leaving rows, in the column's cell order, a tile at a time.
// Empties the refresh list the last step's refresh read; then, unless the
// climber is finished, counts the step, moved or not, and charges the move:
// each of the column's rows' cells and its own entry, once per finite side.
// A move stamps its step into the column's memory of its direction, and a
// small one into the climber's, tabu or not.
__global__ void __launch_bounds__(kThreads)
    apply_move(GridModelView m, Climbers c, std::int32_t first, Choice ch) {
    __shared__ BlockScan::TempStorage tmp;
    __shared__ std::int32_t changed[kThreads];
    const std::int64_t k = first + blockIdx.x;
    Tally& t = c.tally[k];
    if (halted(c)) {
        return;
    }
    if (threadIdx.x == 0) {
        c.refresh_count[k] = 0;
    }
    if (t.active == 0) {
        return;
    }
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
        unsigned long long cells = 0;
        for (std::int64_t p = begin + threadIdx.x; p < end; p += kThreads) {
            const std::int32_t r = m.col_row[p];
            const unsigned long long sides = (m.row_upper[r] < INFINITY ? 1ULL : 0ULL) +
                                             (m.row_lower[r] > -INFINITY ? 1ULL : 0ULL);
            cells += sides * (row_length(m, r) + 1ULL);
            const double y = fma(m.col_value[p], delta, -comp[r]);
            const double sum = lhs[r] + y;
            comp[r] = (sum - lhs[r]) - y;
            lhs[r] = sum;
            const unsigned mask = 1U << static_cast<unsigned>(r % kWarp);
            if (violated_side(sum, m.row_lower[r], m.row_upper[r], m.violation_tol)) {
                atomicOr(&bits[r / kWarp], mask);
            } else {
                atomicAnd(&bits[r / kWarp], ~mask);
            }
        }
        charge(t, cells);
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
            const std::int64_t col = (k * c.col_stride) + j;
            const auto step = static_cast<std::int64_t>(c.steps[k]);
            c.x[col] = value;
            t.objective += m.col_cost[j] * delta;
            t.last_col = j;
            t.last_dir = delta > 0.0 ? 1 : -1;
            (delta > 0.0 ? c.tabu_up : c.tabu_down)[col] = step;
            if (ch.rule.small(delta, m.col_lower[j], m.col_upper[j])) {
                t.last_small = step;
            }
        }
    }
    if (threadIdx.x == 0) {
        ++c.steps[k];
    }
}

using SumReduce = cub::BlockReduce<double, kThreads>;

// Climber `k`'s objective summed from its point, each thread's columns in
// order, then a fixed reduction tree.  Valid on thread 0.
__device__ double point_objective(const GridModelView& m, const Climbers& c, std::int64_t k,
                                  SumReduce::TempStorage& tmp) {
    const double* x = c.x + (k * c.col_stride);
    double sum = 0.0;
    for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < m.ncol; j += kThreads) {
        sum = fma(m.col_cost[j], x[j], sum);
    }
    return SumReduce(tmp).Sum(sum);
}

// A block per climber: its objective summed again, a `seed`'s, and the
// periodic recompute's, so a long run's moves leave no drift.
__global__ void __launch_bounds__(kThreads)
    recompute_objective(GridModelView m, Climbers c, std::int32_t first, Gate gate) {
    __shared__ SumReduce::TempStorage tmp;
    const std::int64_t k = first + blockIdx.x;
    if (!runs(c, k, gate)) {
        return;
    }
    const double objective = point_objective(m, c, k, tmp);
    if (threadIdx.x == 0) {
        c.tally[k].objective = objective;
    }
}

// One block: sets `due` (an IF node's condition) to whether any climber's
// periodic recompute is due this step, one thread making the one call.
__global__ void __launch_bounds__(kThreads)
    set_due(Climbers c, std::int32_t climbers, cudaGraphConditionalHandle due) {
    int any = 0;
    for (std::int32_t k = threadIdx.x; k < climbers; k += kThreads) {
        any |= runs(c, k, Gate::kPeriodic) ? 1 : 0;
    }
    any = __syncthreads_or(any);
    if (threadIdx.x == 0) {
        cudaGraphSetConditional(due, any != 0 ? 1U : 0U);
    }
}

// One block, at a replay's start: sets `live` (the IF node's condition the
// replay's steps sit under) to whether a step of it can move a climber: no
// halt yet and a climber unfinished.  A stop `request_stop` set halts here,
// as the replay's first `begin_step` would, so the replay a stop lands
// before launches none of its steps; it reads the stop unconditionally, as
// only `capture` launches it, whose steps always listen (`advance(true)`).
// A replay it skips would have returned at once from every kernel, counting
// its steps against the budget (`Control::taken`) only, and a launch whose
// climbers have all finished ends without that count (`ended`) (#455).
__global__ void __launch_bounds__(kThreads)
    set_live(Climbers c, std::int32_t climbers, cudaGraphConditionalHandle live) {
    if (threadIdx.x == 0 && *c.stop != 0) {
        c.control->halt = 1;
    }
    __syncthreads();
    int any = 0;
    if (!halted(c)) {
        for (std::int32_t k = threadIdx.x; k < climbers; k += kThreads) {
            any |= c.tally[k].finished == 0 ? 1 : 0;
        }
    }
    any = __syncthreads_or(any);
    if (threadIdx.x == 0) {
        cudaGraphSetConditional(live, any != 0 ? 1U : 0U);
    }
}

// A block per climber, after the step's move: the fewest violated rows
// seen; at a feasible point, its objective summed again (`point_objective`),
// and an improvement on that sum below the target (`target_of`) becomes the
// best point.  A feasible point finishes the climber in feasibility mode, so
// its one sum is always taken; in the objective mode it goes on, and the sum
// is taken only when the kept objective is below the target: that mode stays
// feasible for many steps, and a sum at each would scan every column per step
// where the kept objective already answers.  A kept value drifted across the
// target by rounding misses (or re-sums for) that one point, against a target
// already 1e-4 under the best.
__global__ void __launch_bounds__(kThreads)
    check_best(GridModelView m, Climbers c, std::int32_t first) {
    __shared__ SumReduce::TempStorage tmp;
    __shared__ bool improved;
    const std::int64_t k = first + blockIdx.x;
    Tally& t = c.tally[k];
    if (halted(c) || t.active == 0) {
        return;
    }
    const std::int32_t count = c.violated_count[k];
    const bool resum = count == 0 && (!c.objective || t.objective < target_of(c, t));
    const double objective = resum ? point_objective(m, c, k, tmp) : t.objective;
    // Every thread has read the tally before thread 0 writes it.
    __syncthreads();
    if (threadIdx.x == 0) {
        improved = false;
        if (count != 0) {
            t.min_violated = min(t.min_violated, std::int64_t{count});
        } else {
            t.min_violated = 0;
            t.objective = objective;
            improved = resum && objective < target_of(c, t);
            if (improved) {
                t.best_objective = objective;
                ++t.improvements;
                t.since_improvement = 0;
            }
            t.finished = c.objective ? t.finished : 1;
        }
    }
    __syncthreads();
    if (improved) {
        const double* x = c.x + (k * c.col_stride);
        double* best = c.best_x + (k * c.col_stride);
        for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < m.ncol; j += kThreads) {
            best[j] = x[j];
        }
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
// itself; every column after a local minimum.  The list's order varies
// from run to run; each listed column's refresh does not depend on it.
__global__ void mark_related(GridModelView m, Climbers c, std::int32_t first) {
    const std::int64_t k = first + blockIdx.y;
    if (halted(c)) {
        return;
    }
    if (c.tally[k].full_refresh != 0) {
        flag_all(c, k, m.ncol, (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x,
                 static_cast<std::int64_t>(gridDim.x) * blockDim.x);
        return;
    }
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

// Climber `k`'s counters as a `seed` leaves them, but for the seed's
// effort (`charge_seed`): no best point, the seed point's violated rows, no
// last move, the objective weight kept when `keep`, else 0; the objective
// is `recompute_objective`'s.
__global__ void reset_tally(Climbers c, std::int32_t k, bool keep) {
    Tally t{};
    t.objective_weight = keep ? c.tally[k].objective_weight : 0;
    t.best_objective = INFINITY;
    t.min_violated = c.violated_count[k];
    t.escape_row = -1;
    t.last_col = -1;
    t.last_small = GridTabuStamps{}.small;
    for (std::int32_t e = 0; e < 3; ++e) {
        t.escape_base[e] = kNoScore;
        t.escape_bonus[e] = kNoScore;
    }
    c.tally[k] = t;
}

// Climber `k`'s column memory as a `seed` leaves it: no column ever moved.
__global__ void reset_stamps(Climbers c, std::int32_t k, std::int32_t ncol) {
    for (std::int64_t j = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         j < ncol; j += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        c.tabu_up[(k * c.col_stride) + j] = kGridNever;
        c.tabu_down[(k * c.col_stride) + j] = kGridNever;
    }
}

// A seed's effort, upstream's `init` on its model of one constraint per
// finite side: twice each such constraint's cells.
__global__ void charge_seed(GridModelView m, Climbers c, std::int32_t k) {
    unsigned long long cells = 0;
    for (std::int64_t r = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         r < m.nrow; r += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const auto i = static_cast<std::int32_t>(r);
        const unsigned long long sides =
            (m.row_upper[i] < INFINITY ? 1ULL : 0ULL) + (m.row_lower[i] > -INFINITY ? 1ULL : 0ULL);
        cells += 2ULL * sides * row_length(m, i);
    }
    charge(c.tally[k], cells);
}

// A step's first kernel, one thread: halts the step, and with it the rest
// of the launch, once the budget is spent or, when `listen`, once
// `request_stop`'s flag reads set; else counts the step as begun.  A host
// write to the mapped flag reaches a device read after the bus's write
// latency (microseconds); nothing orders it against the step, and nothing
// needs to: a stop seen one step later costs one step.  A halted step's
// kernels all return at once, but, the periodic recompute's aside, they are still launched.
__global__ void begin_step(Climbers c, bool listen) {
    Control& ctl = *c.control;
    if (ctl.halt != 0 || ctl.taken >= ctl.budget || (listen && *c.stop != 0)) {
        ctl.halt = 1;
        return;
    }
    ++ctl.taken;
}

// The replays a launch keeps on the stream at once: one running and one
// queued, so the device does not idle between two `poll`s, and a stop
// waits on about the rest of the one it lands in: the queued one's
// `set_live` skips all its steps.
constexpr std::int32_t kReplaysInFlight = 2;

// One pinned host allocation, freed with its owner.
template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer() { cudaFreeHost(ptr_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    bool allocate(std::size_t count, unsigned flags, const char* what, std::string& error) {
        return counted(cudaHostAlloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T), flags),
                       what, error);
    }

    [[nodiscard]] T* get() const { return ptr_; }

private:
    T* ptr_ = nullptr;
};

// What `stats` reads, copied off the device into pinned host memory by the
// end of a `seed`, a `run` and each replay: every climber's counters, and
// the launch's control block.
struct Report {
    PinnedBuffer<Tally> tally;
    PinnedBuffer<std::uint64_t> steps;
    PinnedBuffer<std::int32_t> violated;
    PinnedBuffer<Control> control;
};

}  // namespace

struct GridClimber::Impl {
    const GridModelView* model = nullptr;
    Options options;
    cudaStream_t stream = nullptr;
    Climbers view{};
    DeviceBuffer<double> x, best_x, cand_value, lhs, lhs_comp;
    DeviceBuffer<Tally> tally;
    DeviceBuffer<std::int64_t> cand_base, cand_bonus;
    // The lift and breakthrough moves' (`Options::objective_moves`).
    DeviceBuffer<double> lift_value, break_value;
    DeviceBuffer<std::int64_t> lift_base, break_base, break_bonus;
    DeviceBuffer<std::uint32_t> refresh, violated_bits, admissible_bits;
    DeviceBuffer<std::int32_t> weight_left, weight_right, violated, violated_pos, violated_count;
    DeviceBuffer<std::int32_t> refresh_list, refresh_count, block_admissible, admissible_count,
        random_col, move_col;
    DeviceBuffer<double> move_value;
    DeviceBuffer<std::uint64_t> seeds, steps;
    DeviceBuffer<std::int64_t> tabu_up, tabu_down;
    DeviceBuffer<Key> keys;
    DeviceBuffer<double> key_value;
    DeviceBuffer<Control> control;
    // The load-balanced refresh's arrays, and the side stream its flips
    // are scored on, forked from and joined to its main stream by the two
    // events: `side` for `stream`, `body_side` for `body`.
    DeviceBuffer<std::int32_t> lb_count;
    DeviceBuffer<Work> lb_end, lb_total;
    DeviceBuffer<Score> lb_flip, lb_score;
    DeviceBuffer<double> lb_value;
    cudaStream_t side = nullptr;
    // What a graph's conditional body is captured on, and its flips' branch
    // (`capture`): nothing else runs on either, and neither is `stream` or
    // `side`, whose capture is the graph's.
    cudaStream_t body = nullptr;
    cudaStream_t body_side = nullptr;
    cudaEvent_t fork = nullptr;
    cudaEvent_t join = nullptr;
    // Per climber: whether its last `seed` succeeded, and whether its
    // weights hold values to keep.
    std::vector<std::uint8_t> seeded, weighted;
    double target_objective = std::numeric_limits<double>::infinity();
    // `request_stop`'s flag, mapped: any thread sets it, each launched
    // step's `begin_step` and each replay's `set_live` read it; the
    // blocking `run` does not.
    PinnedBuffer<std::int32_t> stop;
    // A report slot per replay in flight; `stats` reads `latest`, the last
    // one completed.
    std::array<Report, kReplaysInFlight> reports;
    std::array<cudaEvent_t, kReplaysInFlight> events{};
    std::int32_t latest = 0;
    // `steps_per_replay` steps, captured at the first `launch`.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    // The launch: whether one runs, its replays in flight from slot `head`
    // on, and the replays it has yet to enqueue.
    bool running = false;
    std::int32_t head = 0;
    std::int32_t in_flight = 0;
    std::uint64_t replays_left = 0;

    ~Impl() {
        if (stop.get() != nullptr) {
            std::atomic_ref<std::int32_t>(*stop.get()).store(1, std::memory_order_relaxed);
        }
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        if (side != nullptr) {
            cudaStreamSynchronize(side);
        }
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
        }
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        for (cudaEvent_t e : events) {
            if (e != nullptr) {
                cudaEventDestroy(e);
            }
        }
        for (cudaEvent_t e : {fork, join}) {
            if (e != nullptr) {
                cudaEventDestroy(e);
            }
        }
        for (cudaStream_t s : {stream, side, body, body_side}) {
            if (s != nullptr) {
                cudaStreamDestroy(s);
            }
        }
    }
    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    [[nodiscard]] Choice choice() const {
        return {options.max_scanned_candidates,
                options.no_move_below,
                options.no_move_probability,
                options.random_pick_probability,
                options.weight_smoothing_probability,
                options.minima_for_exit,
                options.tabu,
                options.tabu_rule()};
    }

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
        if (!x.allocate(cols, what, error) || !best_x.allocate(cols, what, error) ||
            !tally.allocate(cl, what, error) || !cand_value.allocate(cols, what, error) ||
            !cand_base.allocate(cols, what, error) || !cand_bonus.allocate(cols, what, error) ||
            !refresh.allocate(cl * static_cast<std::size_t>(view.col_words), what, error) ||
            !refresh_list.allocate(cols, what, error) || !refresh_count.allocate(cl, what, error) ||
            !lhs.allocate(rows, what, error) || !lhs_comp.allocate(rows, what, error) ||
            !weight_left.allocate(rows, what, error) || !weight_right.allocate(rows, what, error) ||
            !violated.allocate(rows, what, error) || !violated_pos.allocate(rows, what, error) ||
            !violated_bits.allocate(cl * static_cast<std::size_t>(view.row_words), what, error) ||
            !violated_count.allocate(cl, what, error) ||
            !admissible_bits.allocate(cl * static_cast<std::size_t>(view.col_words), what, error) ||
            !block_admissible.allocate(cl * static_cast<std::size_t>(kStepBlocks), what, error) ||
            !admissible_count.allocate(cl, what, error) || !random_col.allocate(cl, what, error) ||
            !move_col.allocate(cl, what, error) || !move_value.allocate(cl, what, error) ||
            !seeds.allocate(cl, what, error) || !steps.allocate(cl, what, error) ||
            !tabu_up.allocate(cols, what, error) || !tabu_down.allocate(cols, what, error) ||
            !keys.allocate(cl * static_cast<std::size_t>(kStepBlocks), what, error) ||
            !key_value.allocate(cl * static_cast<std::size_t>(kStepBlocks), what, error)) {
            return false;
        }
        view.x = x.get();
        view.best_x = best_x.get();
        view.tally = tally.get();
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
        view.admissible_bits = admissible_bits.get();
        view.block_admissible = block_admissible.get();
        view.admissible_count = admissible_count.get();
        view.random_col = random_col.get();
        view.keys = keys.get();
        view.key_value = key_value.get();
        view.move_col = move_col.get();
        view.move_value = move_value.get();
        view.seeds = seeds.get();
        view.steps = steps.get();
        view.tabu_up = tabu_up.get();
        view.tabu_down = tabu_down.get();
        view.refresh_period = options.lhs_refresh_period;
        view.objective = options.objective;
        view.objective_moves = options.objective_moves;
        if (options.objective_moves && !allocate_moves(error)) {
            return false;
        }
        if (options.load_balance && !allocate_balance(error)) {
            return false;
        }
        seeded.assign(cl, 0);
        weighted.assign(cl, 0);
        const char* pinned = "grid climber: cudaHostAlloc";
        if (!control.allocate(1, what, error) ||
            !stop.allocate(1, cudaHostAllocMapped, pinned, error)) {
            return false;
        }
        view.control = control.get();
        *stop.get() = 0;
        void* stop_device = nullptr;
        if (!ok(cudaHostGetDevicePointer(&stop_device, stop.get(), 0),
                "grid climber: cudaHostGetDevicePointer", error)) {
            return false;
        }
        view.stop = static_cast<const volatile std::int32_t*>(stop_device);
        for (Report& r : reports) {
            if (!r.tally.allocate(cl, cudaHostAllocDefault, pinned, error) ||
                !r.steps.allocate(cl, cudaHostAllocDefault, pinned, error) ||
                !r.violated.allocate(cl, cudaHostAllocDefault, pinned, error) ||
                !r.control.allocate(1, cudaHostAllocDefault, pinned, error)) {
                return false;
            }
        }
        for (cudaEvent_t& e : events) {
            if (!ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
                    "grid climber: cudaEventCreateWithFlags", error)) {
                return false;
            }
        }
        if (!ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                "grid climber: cudaStreamCreateWithFlags", error) ||
            !ok(cudaStreamCreateWithFlags(&body, cudaStreamNonBlocking),
                "grid climber: cudaStreamCreateWithFlags", error)) {
            return false;
        }
        // What a report copies, defined before any `seed` or launch writes
        // it: a report copies every climber's counters, seeded or not, and
        // the control block a `seed` precedes.
        const char* zero = "grid climber: cudaMemsetAsync";
        return ok(cudaMemsetAsync(view.control, 0, sizeof(Control), stream), zero, error) &&
               ok(cudaMemsetAsync(view.tally, 0, cl * sizeof(Tally), stream), zero, error) &&
               ok(cudaMemsetAsync(view.steps, 0, cl * sizeof(std::uint64_t), stream), zero,
                  error) &&
               ok(cudaMemsetAsync(view.violated_count, 0, cl * sizeof(std::int32_t), stream), zero,
                  error) &&
               (!options.objective_moves || zero_moves(error)) &&
               ok(cudaStreamSynchronize(stream), zero, error);
    }

    // The lift and breakthrough moves' arrays, zeroed by `zero_moves` so
    // `read_state` reads defined values before a step writes them: within the per-climber share
    // `device_bytes` counts (40 of its 141 bytes a column).
    bool allocate_moves(std::string& error) {
        const std::size_t cols =
            static_cast<std::size_t>(options.climbers) * static_cast<std::size_t>(view.col_stride);
        const char* what = "grid climber: cudaMalloc";
        if (!lift_value.allocate(cols, what, error) || !lift_base.allocate(cols, what, error) ||
            !break_value.allocate(cols, what, error) || !break_base.allocate(cols, what, error) ||
            !break_bonus.allocate(cols, what, error)) {
            return false;
        }
        view.lift_value = lift_value.get();
        view.lift_base = lift_base.get();
        view.break_value = break_value.get();
        view.break_base = break_base.get();
        view.break_bonus = break_bonus.get();
        return true;
    }

    // Zeroes the lift and breakthrough moves' arrays on `stream`.
    bool zero_moves(std::string& error) {
        const std::size_t cols =
            static_cast<std::size_t>(options.climbers) * static_cast<std::size_t>(view.col_stride);
        const char* zero = "grid climber: cudaMemsetAsync";
        return ok(cudaMemsetAsync(view.lift_value, 0, cols * sizeof(double), stream), zero,
                  error) &&
               ok(cudaMemsetAsync(view.lift_base, 0, cols * sizeof(std::int64_t), stream), zero,
                  error) &&
               ok(cudaMemsetAsync(view.break_value, 0, cols * sizeof(double), stream), zero,
                  error) &&
               ok(cudaMemsetAsync(view.break_base, 0, cols * sizeof(std::int64_t), stream), zero,
                  error) &&
               ok(cudaMemsetAsync(view.break_bonus, 0, cols * sizeof(std::int64_t), stream), zero,
                  error);
    }

    // The load-balanced refresh's arrays, its two side streams and its events:
    // within the per-climber share `device_bytes` counts (24 of its 28
    // bytes a nonzero, 36 of its 141 a column).
    bool allocate_balance(std::string& error) {
        const auto cl = static_cast<std::size_t>(options.climbers);
        const std::size_t cols = cl * static_cast<std::size_t>(view.col_stride);
        view.cell_stride = padded(model->nnz);
        const std::size_t cells = cl * static_cast<std::size_t>(view.cell_stride);
        const char* what = "grid climber: cudaMalloc";
        if (!lb_count.allocate(cols, what, error) || !lb_end.allocate(cols, what, error) ||
            !lb_flip.allocate(cols, what, error) || !lb_total.allocate(cl, what, error) ||
            !lb_value.allocate(cells, what, error) || !lb_score.allocate(cells, what, error) ||
            !ok(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking),
                "grid climber: cudaStreamCreateWithFlags", error) ||
            !ok(cudaStreamCreateWithFlags(&body_side, cudaStreamNonBlocking),
                "grid climber: cudaStreamCreateWithFlags", error) ||
            !ok(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming),
                "grid climber: cudaEventCreateWithFlags", error) ||
            !ok(cudaEventCreateWithFlags(&join, cudaEventDisableTiming),
                "grid climber: cudaEventCreateWithFlags", error)) {
            return false;
        }
        view.lb_count = lb_count.get();
        view.lb_end = lb_end.get();
        view.lb_flip = lb_flip.get();
        view.lb_total = lb_total.get();
        view.lb_value = lb_value.get();
        view.lb_score = lb_score.get();
        return true;
    }

    // Climbers `first` to `first + climbers - 1`'s listed candidates, scored
    // and kept under `gate`: by `refresh_candidates` on `blocks` blocks per
    // climber, or load-balanced.  The flips' scoring forks onto `flips` and
    // joins back before `lb_finish`, so a graph captures both branches.
    bool refresh_listed(std::int32_t first, std::int32_t climbers, Gate gate, int blocks,
                        cudaStream_t stream, cudaStream_t flips, std::string& error) {
        const GridModelView& m = *model;
        if (!options.load_balance) {
            refresh_candidates<<<dim3(blocks, climbers), kThreads, 0, stream>>>(m, view, first,
                                                                                gate);
            return true;
        }
        const dim3 grid(kRefreshBlocks, climbers);
        const char* what = "grid climber: load-balanced refresh";
        lb_gather<<<grid, kThreads, 0, stream>>>(m, view, first, gate);
        lb_scan<<<climbers, kThreads, 0, stream>>>(m, view, first, gate);
        if (!ok(cudaEventRecord(fork, stream), what, error) ||
            !ok(cudaStreamWaitEvent(flips, fork, 0), what, error)) {
            return false;
        }
        // A failed join leaves the flips' scoring unordered against what the
        // caller enqueues next: wait for it (a capture fails either way).
        lb_slice<<<grid, kThreads, 0, flips>>>(m, view, first, gate, true);
        if (!ok(cudaEventRecord(join, flips), what, error)) {
            static_cast<void>(cudaStreamSynchronize(flips));
            return false;
        }
        lb_slice<<<grid, kThreads, 0, stream>>>(m, view, first, gate, false);
        if (!ok(cudaStreamWaitEvent(stream, join, 0), what, error)) {
            static_cast<void>(cudaStreamSynchronize(flips));
            return false;
        }
        lb_finish<<<grid, kThreads, 0, stream>>>(m, view, first, gate);
        return true;
    }

    [[nodiscard]] bool stopped() const {
        return std::atomic_ref<std::int32_t>(*stop.get()).load(std::memory_order_relaxed) != 0;
    }

    [[nodiscard]] bool all_seeded() const {
        return std::ranges::find(seeded, std::uint8_t{0}) == seeded.end();
    }

    // Whether report `slot` has every climber finished.
    [[nodiscard]] bool all_finished(std::int32_t slot) const {
        const Tally* t = reports[static_cast<std::size_t>(slot)].tally.get();
        return std::all_of(t, t + options.climbers, [](const Tally& x) { return x.finished != 0; });
    }

    // Whether a launch whose replay reported into `slot` is over: its steps
    // halted (a stop, or the budget spent mid-replay), its budget is spent,
    // or every climber is finished.
    [[nodiscard]] bool ended(std::int32_t slot) const {
        const Control& ctl = *reports[static_cast<std::size_t>(slot)].control.get();
        return ctl.halt != 0 || ctl.taken >= ctl.budget || all_finished(slot);
    }

    // Enqueues the copy of every climber's counters, and the control block,
    // into report `slot`.
    bool report(std::int32_t slot, std::string& error) {
        Report& r = reports[static_cast<std::size_t>(slot)];
        const auto cl = static_cast<std::size_t>(options.climbers);
        const char* what = "grid climber: report";
        return ok(cudaMemcpyAsync(r.tally.get(), view.tally, cl * sizeof(Tally),
                                  cudaMemcpyDeviceToHost, stream),
                  what, error) &&
               ok(cudaMemcpyAsync(r.steps.get(), view.steps, cl * sizeof(std::uint64_t),
                                  cudaMemcpyDeviceToHost, stream),
                  what, error) &&
               ok(cudaMemcpyAsync(r.violated.get(), view.violated_count, cl * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost, stream),
                  what, error) &&
               ok(cudaMemcpyAsync(r.control.get(), view.control, sizeof(Control),
                                  cudaMemcpyDeviceToHost, stream),
                  what, error);
    }

    // Writes the control block a launch or a `run` starts from.
    bool start(std::uint64_t budget, std::string& error) {
        // From pageable memory: the copy has read `ctl` when the call
        // returns.
        const Control ctl{budget, 0, target_objective, 0};
        return ok(cudaMemcpyAsync(view.control, &ctl, sizeof(ctl), cudaMemcpyHostToDevice, stream),
                  "grid climber: control", error);
    }

    // After a CUDA failure part way through a step: nothing is read until a
    // new `seed`, and no launch runs.
    void fail() {
        static_cast<void>(cudaStreamSynchronize(stream));
        if (side != nullptr) {
            static_cast<void>(cudaStreamSynchronize(side));
        }
        static_cast<void>(cudaGetLastError());
        running = false;
        in_flight = 0;
        replays_left = 0;
        std::ranges::fill(seeded, std::uint8_t{0});
        std::ranges::fill(weighted, std::uint8_t{0});
    }

    // Every one of climber `k`'s candidates, scored again (a `seed`'s, an
    // import's).
    bool rescore(std::int32_t k, std::string& error) {
        const GridModelView& m = *model;
        if (m.ncol == 0) {
            return true;
        }
        mark_all<<<dim3(grid_for((view.col_words + kThreads - 1) / kThreads), 1), kThreads, 0,
                   stream>>>(view, k, m.ncol, Gate::kSeed);
        return refresh_listed(k, 1, Gate::kSeed, grid_for(m.ncol), stream, side, error);
    }

    // Climber `k`'s LHS and violated set from its point (a `seed`'s).
    bool recompute(std::int32_t k, std::string& error) {
        const GridModelView& m = *model;
        if (m.nrow > 0) {
            recompute_lhs<<<dim3(grid_for((m.nrow + kWarps - 1) / kWarps), 1), kThreads, 0,
                            stream>>>(m, view, k, Gate::kSeed);
            rebuild_violated<<<1, kThreads, 0, stream>>>(m, view, k, Gate::kSeed);
        } else {
            if (!ok(cudaMemsetAsync(view.violated_count + k, 0, sizeof(std::int32_t), stream),
                    "grid climber: recompute", error)) {
                return false;
            }
        }
        return ok(cudaGetLastError(), "grid climber: recompute", error);
    }

    // Every climber's next step, enqueued: begin (halt on a stop when
    // `listen`, or on the budget), weigh the lift and breakthrough moves
    // (`objective_moves`), count the admissible columns, put the
    // substitutes in place (`substitute_moves`), select,
    // at a local minimum change the weights and find the escape move (with
    // `objective_moves`, the breakthrough and satisfied-row escapes after
    // it), apply, check the point, mark the related columns, refresh them.
    // The caller then enqueues the periodic recompute: `periodic` (`run`) or
    // `periodic_if_due` (`capture`).  The host decides nothing
    // between two steps, so a graph replays them as they are.
    bool advance(bool listen, std::string& error) {
        const GridModelView& m = *model;
        const std::int32_t cl = options.climbers;
        begin_step<<<1, 1, 0, stream>>>(view, listen);
        const Choice ch = choice();
        if (options.objective_moves && m.nobj > 0) {
            objective_moves<<<dim3(std::min(grid_for(m.nobj), kRefreshBlocks), cl), kThreads, 0,
                              stream>>>(m, view, 0);
        }
        count_admissible<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0, ch);
        if (options.objective_moves && m.ncol > 0) {
            substitute_moves<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0);
        }
        select_block<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0, ch);
        select_reduce<<<cl, kThreads, 0, stream>>>(view, 0, ch);
        // The minimum's kernels return at once for a climber not at one.
        minimum_weights<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0, ch);
        escape_row<<<cl, kThreads, 0, stream>>>(m, view, 0);
        escape_block<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0, ch);
        escape_reduce<<<cl, kThreads, 0, stream>>>(m, view, 0, ch);
        if (options.objective_moves && m.nobj > 0) {
            escape_break_block<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0, ch);
            escape_break_reduce<<<cl, kThreads, 0, stream>>>(m, view, 0);
            escape_sat_block<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0, ch);
            escape_sat_reduce<<<cl, kThreads, 0, stream>>>(view, 0);
        }
        apply_move<<<cl, kThreads, 0, stream>>>(m, view, 0, ch);
        check_best<<<cl, kThreads, 0, stream>>>(m, view, 0);
        mark_related<<<dim3(kStepBlocks, cl), kThreads, 0, stream>>>(m, view, 0);
        // A fixed grid: the kernel strides over the listed columns, which
        // the host does not know, and an ncol-sized grid would schedule
        // blocks per column for a handful of them.
        if (!refresh_listed(0, cl, Gate::kStep, kRefreshBlocks, stream, side, error)) {
            return false;
        }
        return ok(cudaGetLastError(), "grid climber: step", error);
    }

    // The periodic recompute, skipped on the device for a climber it is not
    // due for: the recompute's and the refresh's grids capped at
    // `kRefreshBlocks`, since both stride.  With no rows the violated count
    // stays the 0 a `seed` set.  The objective is summed again with the LHS,
    // clearing the kept value's drift.
    bool periodic(cudaStream_t stream, cudaStream_t flips, std::string& error) {
        const GridModelView& m = *model;
        const std::int32_t cl = options.climbers;
        if (m.nrow > 0) {
            recompute_lhs<<<dim3(std::min(grid_for((m.nrow + kWarps - 1) / kWarps), kRefreshBlocks),
                                 cl),
                            kThreads, 0, stream>>>(m, view, 0, Gate::kPeriodic);
            rebuild_violated<<<cl, kThreads, 0, stream>>>(m, view, 0, Gate::kPeriodic);
        }
        if (m.ncol > 0) {
            recompute_objective<<<cl, kThreads, 0, stream>>>(m, view, 0, Gate::kPeriodic);
            mark_all<<<dim3(grid_for((view.col_words + kThreads - 1) / kThreads), cl), kThreads, 0,
                       stream>>>(view, 0, m.ncol, Gate::kPeriodic);
            if (!refresh_listed(0, cl, Gate::kPeriodic, kRefreshBlocks, stream, flips, error)) {
                return false;
            }
        }
        return ok(cudaGetLastError(), "grid climber: periodic recompute", error);
    }

    // `fill`'s work on `s`, captured into `g` in this thread's capture mode
    // only, so another thread's CUDA calls are not refused merely for
    // being potentially unsafe; one that syncs the device (cuPDLP's every
    // iteration) still fails, and invalidates the capture (`launch`).  The
    // capture ends whether or not `fill` succeeds.
    template <typename Fill>
    bool capture_into(cudaStream_t s, cudaGraph_t g, const char* what, std::string& error,
                      Fill fill) {
        if (!ok(cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0,
                                              cudaStreamCaptureModeThreadLocal),
                what, error)) {
            return false;
        }
        const bool filled = fill();
        const cudaError_t end = cudaStreamEndCapture(s, nullptr);
        return filled && ok(end, what, error);
    }

    // Under `s`'s capture: `set(handle)`, which enqueues the kernel setting
    // a new handle, then an IF node on it, which `s`'s later work follows;
    // `body_graph` is the node's body.  Each node needs a handle of its own.
    template <typename Set>
    bool if_node(cudaStream_t s, Set set, cudaGraph_t& body_graph, const char* what,
                 std::string& error) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        cudaGraph_t g = nullptr;
        cudaGraphConditionalHandle handle = 0;
        if (!ok(cudaStreamGetCaptureInfo(s, &status, nullptr, &g), what, error) ||
            !ok(cudaGraphConditionalHandleCreate(&handle, g), what, error)) {
            return false;
        }
        set(handle);
        const cudaGraphNode_t* after = nullptr;
        std::size_t count = 0;
        if (!ok(cudaGetLastError(), what, error) ||
            !ok(cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &after, nullptr, &count), what,
                error)) {
            return false;
        }
        cudaGraphNodeParams params = {};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = handle;
        params.conditional.type = cudaGraphCondTypeIf;
        params.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        if (!ok(cudaGraphAddNode(&node, g, after, nullptr, count, &params), what, error) ||
            !ok(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1,
                                                    cudaStreamSetCaptureDependencies),
                what, error)) {
            return false;
        }
        body_graph = params.conditional.phGraph_out[0];
        return true;
    }

    // Under `stream`'s capture: `periodic` as the body of an IF node, its
    // condition set by `set_due` just before it, so a step no climber's
    // recompute is due at launches none of its kernels (#426).  The body
    // has streams of its own, `stream`'s capture still open.
    bool periodic_if_due(std::string& error) {
        const GridModelView& m = *model;
        if (m.nrow == 0 && m.ncol == 0) {
            return true;
        }
        const char* what = "grid climber: conditional recompute";
        cudaGraph_t due = nullptr;
        const auto set = [&](cudaGraphConditionalHandle h) {
            set_due<<<1, kThreads, 0, stream>>>(view, options.climbers, h);
        };
        return if_node(stream, set, due, what, error) && capture_into(body, due, what, error, [&] {
                   return periodic(body, body_side, error);
               });
    }

    // `steps_per_replay` steps captured into a graph and instantiated: the
    // body of one IF node, set by `set_live`, so a replay queued behind a
    // halt, a stop, or every climber's finish launches none of them (#455):
    // on a seed-bound model, the queued replay behind each finish.  Kernel
    // arguments are baked in: everything a step reads that changes between
    // launches is in device memory (`Control`).  The body holds about
    // `steps_per_replay x 14` nodes at any climber count (18 load-balanced,
    // whose refresh is five kernels, the flips' on a branch; 6 more with
    // `objective_moves`), one IF node per step among them, whose body holds
    // the periodic recompute's 5 (9 load-balanced) and runs only when a
    // climber is due, outside `create`'s fit check: a graph
    // too large to instantiate fails the first `launch`, which leaves the
    // climbers as they were.
    bool capture(std::string& error) {
        const char* what = "grid climber: graph capture";
        cudaGraph_t g = nullptr;
        if (!ok(cudaGraphCreate(&g, 0), what, error)) {
            return false;
        }
        cudaGraph_t steps = nullptr;
        const auto set = [&](cudaGraphConditionalHandle h) {
            set_live<<<1, kThreads, 0, stream>>>(view, options.climbers, h);
        };
        const auto step_all = [&] {
            bool stepped = true;
            for (std::int32_t i = 0; i < options.steps_per_replay && stepped; ++i) {
                stepped = advance(true, error) && periodic_if_due(error);
            }
            return stepped;
        };
        // A failed capture leaves `g` behind, undestroyed: one invalidated
        // by another thread's device-wide sync (`launch`) leaves a graph the
        // driver crashes destroying (CUDA 13.3, in `cuGraphDestroy`, #458).
        // At most one per climber, whose failed launch ends its race.
        if (!capture_into(stream, g, what, error,
                          [&] { return if_node(stream, set, steps, what, error); }) ||
            !capture_into(stream, steps, what, error, step_all)) {
            return false;
        }
        if (!ok(cudaGraphInstantiate(&exec, g, 0), what, error)) {
            cudaGraphDestroy(g);
            exec = nullptr;
            return false;
        }
        graph = g;
        return true;
    }

    // Enqueues replays, each followed by its report and its event, until
    // `kReplaysInFlight` are in flight, the launch has none left, or a stop
    // is requested.
    bool top_up(std::string& error) {
        const char* what = "grid climber: launch";
        while (in_flight < kReplaysInFlight && replays_left > 0 && !stopped()) {
            const std::int32_t slot = (head + in_flight) % kReplaysInFlight;
            if (!ok(cudaGraphLaunch(exec, stream), what, error) || !report(slot, error) ||
                !ok(cudaEventRecord(events[static_cast<std::size_t>(slot)], stream), what, error)) {
                return false;
            }
            ++in_flight;
            --replays_left;
        }
        return true;
    }

    // `what` is refused while a launch runs.
    bool idle(const char* what, std::string& error) const {
        if (running) {
            error = std::string(what) + ": not while a launch runs";
            return false;
        }
        return true;
    }

    template <typename T>
    bool copy_out(std::vector<T>& out, const T* device, std::int64_t count, std::string& error,
                  const char* what = "grid climber: read_state") const {
        out.resize(static_cast<std::size_t>(count));
        return count == 0 || ok(cudaMemcpyAsync(out.data(), device, out.size() * sizeof(T),
                                                cudaMemcpyDeviceToHost, stream),
                                what, error);
    }
};

GridClimber::GridClimber(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

GridClimber::~GridClimber() = default;

std::unique_ptr<GridClimber> GridClimber::create(const GridModel& model, const Options& options,
                                                 std::string& error) {
    if (options.climbers < 1 || options.initial_weight < 0) {
        error = "grid climber: climbers must be at least 1 and initial_weight at least 0";
        return nullptr;
    }
    const auto probability = [](double p) { return p >= 0.0 && p <= 1.0; };
    if (options.lhs_refresh_period < 1 || options.steps_per_replay < 1 ||
        options.max_scanned_candidates < 1 || options.minima_for_exit < 0 ||
        !probability(options.no_move_probability) ||
        !probability(options.random_pick_probability) ||
        !probability(options.weight_smoothing_probability)) {
        error =
            "grid climber: lhs_refresh_period, steps_per_replay and max_scanned_candidates must be "
            "at least 1, minima_for_exit at least 0, and the probabilities in [0, 1]";
        return nullptr;
    }
    if (options.tabu_tenure_min < 0 || options.tabu_tenure_max < options.tabu_tenure_min ||
        options.small_move_tabu_tenure < 0 || !(options.small_move_tabu_threshold >= 0.0)) {
        error =
            "grid climber: tabu_tenure_min, small_move_tabu_tenure and small_move_tabu_threshold "
            "must be at least 0, and tabu_tenure_max at least tabu_tenure_min";
        return nullptr;
    }
    if (options.objective_moves && !options.objective) {
        error = "grid climber: objective_moves needs the objective mode";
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
    const std::int64_t z = padded(m.nnz);
    const std::uint64_t each = device_bytes(n, r, z, two) - device_bytes(n, r, z, one) +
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
    // Resolved once: below the threshold the block path is the faster one.
    impl->options.load_balance =
        options.load_balance && model.max_degree() >= options.load_balance_min_degree;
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
    if (!s.idle("grid climber: seed", error)) {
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
        !ok(cudaMemsetAsync(s.view.move_col + climber, 0xff, sizeof(std::int32_t), s.stream), what,
            error)) {
        return false;
    }
    if (!s.recompute(climber, error)) {
        return false;
    }
    // The counters and the objective weight, which the scoring reads, then
    // the objective.
    reset_tally<<<1, 1, 0, s.stream>>>(s.view, climber, !reset);
    recompute_objective<<<1, kThreads, 0, s.stream>>>(m, s.view, climber, Gate::kSeed);
    if (!s.rescore(climber, error)) {
        return false;
    }
    if (m.ncol > 0) {
        reset_stamps<<<grid_for((m.ncol + kThreads - 1) / kThreads), kThreads, 0, s.stream>>>(
            s.view, climber, m.ncol);
    }
    // Upstream's `init` charge, `2 z` on its split model.
    if (m.nrow > 0) {
        charge_seed<<<grid_for((m.nrow + kThreads - 1) / kThreads), kThreads, 0, s.stream>>>(
            m, s.view, climber);
    }
    if (!ok(cudaGetLastError(), what, error) || !s.report(s.latest, error) ||
        !ok(cudaStreamSynchronize(s.stream), what, error)) {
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
    if (!s.idle("grid climber: read_state", error)) {
        return false;
    }
    const std::int64_t k = climber;
    const Climbers& v = s.view;
    std::int32_t count = 0;
    Tally tally{};
    std::vector<std::uint32_t> refresh;
    std::vector<std::uint32_t> vbits;
    const std::int64_t col = k * v.col_stride;
    const std::int64_t row = k * v.row_stride;
    if (!s.copy_out(out.x, v.x + col, m.ncol, error) ||
        !s.copy_out(out.cand_value, v.cand_value + col, m.ncol, error) ||
        !s.copy_out(out.cand_base, v.cand_base + col, m.ncol, error) ||
        !s.copy_out(out.cand_bonus, v.cand_bonus + col, m.ncol, error) ||
        !s.copy_out(out.tabu_up, v.tabu_up + col, m.ncol, error) ||
        !s.copy_out(out.tabu_down, v.tabu_down + col, m.ncol, error) ||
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
        !ok(cudaMemcpyAsync(&tally, v.tally + k, sizeof(tally), cudaMemcpyDeviceToHost, s.stream),
            "grid climber: read_state", error) ||
        !ok(cudaStreamSynchronize(s.stream), "grid climber: read_state", error)) {
        return false;
    }
    if (s.options.objective_moves) {
        if (!s.copy_out(out.lift_value, v.lift_value + col, m.ncol, error) ||
            !s.copy_out(out.lift_base, v.lift_base + col, m.ncol, error) ||
            !s.copy_out(out.break_value, v.break_value + col, m.ncol, error) ||
            !s.copy_out(out.break_base, v.break_base + col, m.ncol, error) ||
            !s.copy_out(out.break_bonus, v.break_bonus + col, m.ncol, error)) {
            return false;
        }
    } else {
        out.lift_value.clear();
        out.lift_base.clear();
        out.break_value.clear();
        out.break_base.clear();
        out.break_bonus.clear();
    }
    out.last_small = tally.last_small;
    out.objective = tally.objective;
    out.objective_weight = tally.objective_weight;
    for (std::size_t e = 0; e < out.escape_base.size(); ++e) {
        out.escape_base[e] = tally.escape_base[e];
        out.escape_bonus[e] = tally.escape_bonus[e];
    }
    out.escape_taken = tally.escape_taken;
    // `target_of`, as the next step reads it: the next launch writes
    // `set_target_objective`'s latest.
    out.target = std::fmin(s.target_objective, tally.best_objective) - 1e-4;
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
    std::atomic_ref<std::int32_t>(*impl_->stop.get()).store(1, std::memory_order_relaxed);
}

bool GridClimber::captured() const {
    return impl_->exec != nullptr;
}

bool GridClimber::launch(std::uint64_t max_steps, std::string& error) {
    Impl& s = *impl_;
    if (!s.idle("grid climber: launch", error)) {
        return false;
    }
    if (!s.all_seeded()) {
        error = "grid climber: launch takes seeded climbers";
        return false;
    }
    if (max_steps == 0 || s.stopped() || s.all_finished(s.latest)) {
        return true;
    }
    // A failed capture ran nothing on the device: every climber is as it
    // was, and the next launch captures again.
    if (s.exec == nullptr && !s.capture(error)) {
        static_cast<void>(cudaGetLastError());
        return false;
    }
    if (!s.start(max_steps, error)) {
        s.fail();
        return false;
    }
    const auto per_replay = static_cast<std::uint64_t>(s.options.steps_per_replay);
    s.replays_left = ((max_steps - 1) / per_replay) + 1;
    s.running = true;
    s.head = 0;
    s.in_flight = 0;
    if (!s.top_up(error)) {
        s.fail();
        return false;
    }
    return true;
}

bool GridClimber::run(std::uint64_t steps, std::string& error) {
    Impl& s = *impl_;
    if (!s.idle("grid climber: run", error)) {
        return false;
    }
    if (!s.all_seeded()) {
        error = "grid climber: run takes seeded climbers";
        return false;
    }
    const auto steps_all = [&] {
        if (!s.start(std::numeric_limits<std::uint64_t>::max(), error)) {
            return false;
        }
        for (std::uint64_t i = 0; i < steps; ++i) {
            if (!s.advance(false, error) || !s.periodic(s.stream, s.side, error)) {
                return false;
            }
        }
        return s.report(s.latest, error) &&
               ok(cudaStreamSynchronize(s.stream), "grid climber: run", error);
    };
    if (!steps_all()) {
        // Part of a step may have run: nothing is read until a new `seed`.
        s.fail();
        return false;
    }
    return true;
}

GridClimber::Poll GridClimber::poll(std::string& error) {
    Impl& s = *impl_;
    if (!s.running) {
        return Poll::kDone;
    }
    while (s.in_flight > 0) {
        const cudaError_t query = cudaEventQuery(s.events[static_cast<std::size_t>(s.head)]);
        if (query == cudaErrorNotReady) {
            break;
        }
        if (!ok(query, "grid climber: poll", error)) {
            s.fail();
            return Poll::kFailed;
        }
        s.latest = s.head;
        s.head = (s.head + 1) % kReplaysInFlight;
        --s.in_flight;
        if (s.ended(s.latest)) {
            s.replays_left = 0;
        }
    }
    if (s.in_flight == 0 && (s.replays_left == 0 || s.stopped())) {
        s.running = false;
        return Poll::kDone;
    }
    if (!s.top_up(error)) {
        s.fail();
        return Poll::kFailed;
    }
    return Poll::kRunning;
}

bool GridClimber::read_best(std::int32_t climber, std::vector<double>& x,
                            std::string& error) const {
    Stats st;
    if (!stats(climber, st, error)) {
        return false;
    }
    x.clear();
    if (st.improvements == 0) {
        return true;
    }
    const Impl& s = *impl_;
    return s.copy_out(x, s.view.best_x + (std::int64_t{climber} * s.view.col_stride), s.model->ncol,
                      error, "grid climber: read_best") &&
           ok(cudaStreamSynchronize(s.stream), "grid climber: read_best", error);
}

bool GridClimber::stats(std::int32_t climber, Stats& out, std::string& error) const {
    const Impl& s = *impl_;
    if (climber < 0 || climber >= s.options.climbers ||
        s.seeded[static_cast<std::size_t>(climber)] == 0) {
        error = "grid climber: stats and read_best take a seeded climber";
        return false;
    }
    if (!s.idle("grid climber: stats", error)) {
        return false;
    }
    const Report& r = s.reports[static_cast<std::size_t>(s.latest)];
    const auto k = static_cast<std::size_t>(climber);
    const Tally& t = r.tally.get()[k];
    out.steps = r.steps.get()[k];
    out.effort = t.effort;
    out.minima = t.minima;
    out.minima_since_improvement = t.since_improvement;
    out.improvements = t.improvements;
    out.best_objective = t.best_objective;
    out.violated_rows = r.violated.get()[k];
    out.min_violated_rows = t.min_violated;
    out.finished = t.finished != 0;
    return true;
}

bool GridClimber::export_weights(std::int32_t climber, Weights& out, std::string& error) const {
    const Impl& s = *impl_;
    if (climber < 0 || climber >= s.options.climbers ||
        s.weighted[static_cast<std::size_t>(climber)] == 0) {
        error = "grid climber: export_weights takes a climber with weights (seeded or imported)";
        return false;
    }
    if (!s.idle("grid climber: export_weights", error)) {
        return false;
    }
    const std::int64_t row = std::int64_t{climber} * s.view.row_stride;
    const char* what = "grid climber: export_weights";
    if (!s.copy_out(out.left, s.view.weight_left + row, s.model->nrow, error, what) ||
        !s.copy_out(out.right, s.view.weight_right + row, s.model->nrow, error, what) ||
        !ok(cudaStreamSynchronize(s.stream), what, error)) {
        return false;
    }
    // cuOpt's CPU-lane seed (the design note on #315): each row's larger
    // weight on both of its sides.
    for (std::size_t r = 0; r < out.left.size(); ++r) {
        const std::int32_t w = std::max(out.left[r], out.right[r]);
        out.left[r] = w;
        out.right[r] = w;
    }
    // The climber's own objective weight, held at 0 in feasibility mode.
    return ok(cudaMemcpyAsync(&out.objective, &s.view.tally[climber].objective_weight,
                              sizeof(out.objective), cudaMemcpyDeviceToHost, s.stream),
              what, error) &&
           ok(cudaStreamSynchronize(s.stream), what, error);
}

bool GridClimber::import_weights(std::int32_t climber, const Weights& in, std::string& error) {
    Impl& s = *impl_;
    const auto nrow = static_cast<std::size_t>(s.model->nrow);
    const auto negative = [](std::int32_t w) { return w < 0; };
    if (climber < 0 || climber >= s.options.climbers || in.left.size() != nrow ||
        in.right.size() != nrow || std::ranges::any_of(in.left, negative) ||
        std::ranges::any_of(in.right, negative) || in.objective < 0) {
        error =
            "grid climber: import_weights takes a climber index and nrow left and right weights, "
            "each at least 0";
        return false;
    }
    if (in.objective != 0 && !s.options.objective) {
        error = "grid climber: an objective weight needs the objective mode";
        return false;
    }
    if (!s.idle("grid climber: import_weights", error)) {
        return false;
    }
    const auto k = static_cast<std::size_t>(climber);
    const std::int64_t row = std::int64_t{climber} * s.view.row_stride;
    const char* what = "grid climber: import_weights";
    // Unusable until the import succeeds: a failure part way leaves
    // weights, and with them candidates, nothing should read.
    const bool was_seeded = s.seeded[k] != 0;
    s.seeded[k] = 0;
    s.weighted[k] = 0;
    // From pageable memory: each copy has read its source when it returns.
    if (nrow > 0 &&
        (!ok(cudaMemcpyAsync(s.view.weight_left + row, in.left.data(), nrow * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, s.stream),
             what, error) ||
         !ok(cudaMemcpyAsync(s.view.weight_right + row, in.right.data(),
                             nrow * sizeof(std::int32_t), cudaMemcpyHostToDevice, s.stream),
             what, error))) {
        return false;
    }
    if (!ok(cudaMemcpyAsync(&s.view.tally[climber].objective_weight, &in.objective,
                            sizeof(in.objective), cudaMemcpyHostToDevice, s.stream),
            what, error)) {
        return false;
    }
    // A seeded climber's candidates were scored with the old weights.
    if (was_seeded && !s.rescore(climber, error)) {
        return false;
    }
    if (!ok(cudaGetLastError(), what, error) || !ok(cudaStreamSynchronize(s.stream), what, error)) {
        return false;
    }
    s.seeded[k] = was_seeded ? 1 : 0;
    s.weighted[k] = 1;
    return true;
}

}  // namespace gpu_fj
