// The grid climber's state (#393-#395): after a `seed` and after each
// step, each climber's LHS, violated set and every candidate must match a
// recomputation on the host, and each step's move, weights and counters a
// host replay of its selection and local minimum; a seed reproduces, the
// LHS does not drift, and the climber finds feasible points.
// Compiled only in a `MIP_HEURISTICS_CUDA` tree; the cases fail, never
// skip, on a machine with no usable device.

#ifdef MIP_HEURISTICS_HAS_GPU_FJ

#include "core_test_support.h"
#include "gpu/grid_climber.h"
#include "gpu/grid_model.h"
#include "gpu/host_model.h"
#include "gpu_test_support.h"
#include "Highs.h"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using core_test::Setup;
using gpu_fj::GridClimber;

namespace {

constexpr std::int64_t kNoMove = GridClimber::State::kNoMove;

struct Score {
    std::int64_t base = 0;
    std::int64_t bonus = 0;
};

// One side `excess <= 0` of weight `w`, as the design note on #315 scores
// it (section 5), written independently of the kernel.
void add_side(Score& s, double old_excess, double new_excess, std::int64_t w, double tol) {
    const bool was = old_excess > tol;
    const bool is = new_excess > tol;
    if (was != is) {
        s.base += was ? w : -w;
    } else if (was && new_excess != old_excess) {
        s.base += new_excess < old_excess ? w / 2 : -(w / 2);
    }
    const bool was_robust = old_excess < -tol;
    const bool is_robust = new_excess < -tol;
    if (was_robust != is_robust) {
        s.bonus += is_robust ? w : -w;
    }
}

struct Candidate {
    double value = 0.0;  // the column's own value without a candidate
    Score score{kNoMove, kNoMove};
};

// Column `j`'s move by `delta` scored over its column from LHS `lhs` and
// the weights given, with the device's arithmetic spelled the same way.
Score score_move(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                 const std::vector<double>& lhs, const std::vector<std::int32_t>& left,
                 const std::vector<std::int32_t>& right, std::int32_t j, double delta) {
    const double tol = d.violation_tol;
    Score s;
    for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
        const std::int32_t r = a.col_row[p];
        const double old_lhs = lhs[r];
        const double new_lhs = std::fma(a.col_value[p], delta, old_lhs);
        if (std::isfinite(a.cell_upper[p])) {
            add_side(s, old_lhs - a.cell_upper[p], new_lhs - a.cell_upper[p], right[r], tol);
        }
        if (std::isfinite(a.cell_lower[p])) {
            add_side(s, a.cell_lower[p] - old_lhs, a.cell_lower[p] - new_lhs, left[r], tol);
        }
    }
    return s;
}

// Column `j`'s MTM value at `x` for a violated row `[lo, hi]` at `lhs`,
// its coefficient's reciprocal `inverse`: past a bound, clamped.
double mtm(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d, double lhs,
           double lo, double hi, double inverse, std::int32_t j, double x) {
    const double target = lhs > hi + d.violation_tol ? hi : lo;
    const bool up = (target - lhs) * inverse > 0.0;
    double v = std::fma(target - lhs, inverse, x);
    if (a.col_is_int[j] != 0) {
        v = up ? std::ceil(v - d.equality_tol) : std::floor(v + d.equality_tol);
    }
    return std::fmin(std::fmax(v, a.col_lower[j]), a.col_upper[j]);
}

// The objective's share of column `j`'s move by `delta` from state `st`'s
// objective, objective weight and target (the design note on #315, section
// 5), written independently of the kernel: the base a candidate stores, and
// the bonus for crossing the target that the scan adds.
Score objective_move(const gpu_fj::GridModel::Arrays& a, const GridClimber::State& st,
                     std::int32_t j, double delta) {
    const double diff = a.col_cost[j] * delta;
    const std::int64_t w = st.objective_weight;
    Score s;
    if (diff != 0.0) {
        s.base = diff < 0.0 ? w : -w;
    }
    const bool was = st.objective < st.target;
    const bool is = st.objective + diff < st.target;
    if (was != is) {
        s.bonus = is ? w : -w;
    }
    return s;
}

// Column `j`'s best candidate from the device's own LHS, weights, violated
// bits, objective weight and target.
Candidate best_candidate(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                         const GridClimber::State& st, std::int32_t j) {
    const double x = st.x[j];
    Candidate best{x};
    const auto consider = [&](double v) {
        if (v == x) {
            return;
        }
        Score s = score_move(a, d, st.lhs, st.weight_left, st.weight_right, j, v - x);
        s.base += objective_move(a, st, j, v - x).base;
        const Score& b = best.score;
        if (s.base > b.base || (s.base == b.base && s.bonus > b.bonus) ||
            (s.base == b.base && s.bonus == b.bonus && v < best.value)) {
            best = {v, s};
        }
    };
    if (a.col_is_bin[j] != 0 && (x == 0.0 || x == 1.0)) {
        consider(1.0 - x);
        return best;
    }
    for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
        const std::int32_t r = a.col_row[p];
        if (st.violated_bit[r] == 0) {
            continue;
        }
        consider(mtm(a, d, st.lhs[r], a.cell_lower[p], a.cell_upper[p], a.cell_inverse[p], j, x));
    }
    return best;
}

// What the checks below saw, so a caller can tell they were not vacuous.
struct Seen {
    std::int64_t violated = 0;  // violated rows
    std::int64_t flips = 0;     // columns whose best move is a binary flip
    std::int64_t mtm = 0;       // columns whose best move is an MTM value
};

// Checks climber state `st` against the host, from its own point: the LHS
// within a relative tolerance of a long-double sum; the violated set and
// the candidates exactly, from the device's own LHS and weights; the
// weights against `left` and `right`.  `ordered`: the violated list is in
// row order, as a full recompute leaves it; else it need only hold the
// violated rows once each, at their positions.  `moved`, when given, is
// each row's `sum |a * delta|` over the moves since its last recompute:
// each move's increment is rounded once before Kahan sees it, so the
// tolerance scales with it too.
void require_state(Seen& seen, const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                   const GridClimber::State& st, const std::vector<std::int32_t>& left,
                   const std::vector<std::int32_t>& right, bool ordered,
                   std::span<const long double> moved = {}) {
    for (std::int32_t r = 0; r < d.nrow; ++r) {
        long double sum = 0.0L;
        long double scale = 1.0L + (moved.empty() ? 0.0L : moved[r]);
        for (std::int32_t p = a.row_start[r]; p < a.row_start[r + 1]; ++p) {
            const long double term =
                static_cast<long double>(a.row_value[p]) * st.x[a.row_index[p]];
            sum += term;
            scale += std::fabs(term);
        }
        const long double got = static_cast<long double>(st.lhs[r]) - st.lhs_comp[r];
        INFO("row " << r);
        REQUIRE(std::fabs(got - sum) <= 1e-12L * scale);
    }
    std::int32_t violated = 0;
    for (std::int32_t r = 0; r < d.nrow; ++r) {
        const double lhs = st.lhs[r];
        const bool v =
            lhs > a.row_upper[r] + d.violation_tol || lhs < a.row_lower[r] - d.violation_tol;
        INFO("row " << r);
        REQUIRE(st.violated_bit[r] == (v ? 1 : 0));
        if (v) {
            const std::int32_t at = st.violated_pos[r];
            REQUIRE(at == (ordered ? violated : at));
            REQUIRE(at >= 0);
            REQUIRE(std::cmp_less(at, st.violated.size()));
            REQUIRE(st.violated[at] == r);
            ++violated;
        } else {
            REQUIRE(st.violated_pos[r] == -1);
        }
    }
    REQUIRE(st.weight_left == left);
    REQUIRE(st.weight_right == right);
    REQUIRE(std::cmp_equal(st.violated.size(), violated));
    seen.violated += violated;
    for (std::int32_t j = 0; j < d.ncol; ++j) {
        INFO("column " << j);
        const Candidate want = best_candidate(a, d, st, j);
        REQUIRE(st.refresh[j] == 0);
        REQUIRE(st.cand_base[j] == want.score.base);
        REQUIRE(st.cand_bonus[j] == want.score.bonus);
        REQUIRE(st.cand_value[j] == want.value);
        if (want.score.base != kNoMove) {
            const bool flip = a.col_is_bin[j] != 0 && (st.x[j] == 0.0 || st.x[j] == 1.0);
            (flip ? seen.flips : seen.mtm) += 1;
        }
    }
}

GridClimber::Options feasibility(std::int32_t climbers = 1) {
    GridClimber::Options options;
    options.objective = false;
    options.climbers = climbers;
    return options;
}

std::unique_ptr<gpu_fj::GridModel> build_model(
    const gpu_fj::GridModelData& d, const GridClimber::Options& options,
    std::uint64_t max_related_bytes = std::numeric_limits<std::uint64_t>::max()) {
    std::string error;
    auto model = gpu_fj::GridModel::build(d, options, error, max_related_bytes);
    INFO(error);
    REQUIRE(model != nullptr);
    return model;
}

// Which branch of the selection each replayed step took.
struct Moves {
    std::int64_t none = 0;      // no admissible candidate
    std::int64_t declined = 0;  // the small set's no-move chance fired
    std::int64_t random = 0;    // a random admissible candidate
    std::int64_t argmax = 0;    // the scan's best
    std::int64_t ties = 0;      // argmax steps where another scanned candidate tied the best
    std::int64_t wrapped = 0;   // argmax scans that wrapped past the list's end
    std::int64_t tabu = 0;      // positive candidates the direction tabu refused
    std::int64_t small = 0;     // scanned candidates the small-move filter skipped
    std::int64_t filtered = 0;  // scans the small-move filter left nothing
};

// A climber's move memory as the host replays it (`GridTabuStamps`): per
// column the steps it last moved up and down, and its last small move.
struct Memory {
    std::vector<std::int64_t> up, down;
    std::int64_t small = -1;
    [[nodiscard]] gpu_fj::GridTabuStamps at(std::int32_t j) const {
        return {up[static_cast<std::size_t>(j)], down[static_cast<std::size_t>(j)], small};
    }
};

// `GridTabuRule::small`'s edges, which the replay shares with the device:
// the range truncated, below 1 taken as 1, infinite never small.
constexpr gpu_fj::GridTabuRule kHalf{3, 13, 0.5, 4};
static_assert(!kHalf.small(1.0, 0.0, 2.9));   // range 2.9 taken as 2: 1 / 2 is not below 0.5
static_assert(kHalf.small(1.0, 0.0, 3.0));    // 1 / 3
static_assert(!kHalf.small(0.9, 0.0, 1.9));   // range 1.9 taken as 1: 0.9 / 1
static_assert(kHalf.small(0.4, 0.0, 0.25));   // range below 1 taken as 1
static_assert(!kHalf.small(0.6, 0.0, 0.25));  // 0.6 / 1
static_assert(kHalf.small(-1.0, -1.5, 1.5));  // |delta| / 3
static_assert(!kHalf.small(1e-9, 0.0, std::numeric_limits<double>::infinity()));
static_assert(!kHalf.small(1e-9, -std::numeric_limits<double>::infinity(), 0.0));

// Whether climber `climber` may move column `j` by `delta` at step `step`
// under `how`: `GridTabuRule::admits` with the replay's memory, always true
// without `Options::tabu`.
bool admits(const GridClimber::Options& o, const gpu_fj::GridModel::Arrays& a, const Memory& mem,
            gpu_fj::GridTabu how, std::uint64_t seed, std::int32_t climber, std::uint64_t step,
            std::int32_t j, double delta) {
    return !o.tabu || o.tabu_rule().admits(how, seed, climber, static_cast<std::int64_t>(step),
                                           delta, a.col_lower[j], a.col_upper[j], mem.at(j));
}

// The column climber `climber` moves at step `step` from state `st` (-1 for
// none): the design note's selection (4.6) replayed from the same draws,
// written independently of the kernels; with the tabu, admission under the
// direction tabu and the scan under the small-move filter.  `sampled`: the
// scan's own pick, which charges the sample, and `a` the admissible count.
std::int32_t expected_move(Moves& seen, const GridClimber::Options& o,
                           const gpu_fj::GridModel::Arrays& m, const Memory& mem,
                           const GridClimber::State& st, std::uint64_t seed, std::int32_t climber,
                           std::uint64_t step, bool& sampled, std::int32_t& a) {
    sampled = false;
    using gpu_fj::GridDraw;
    using gpu_fj::GridTabu;
    std::vector<std::int32_t> admissible;
    for (std::size_t c = 0; c < st.cand_base.size(); ++c) {
        const auto j = static_cast<std::int32_t>(c);
        if (st.cand_base[c] <= 0) {
            continue;
        }
        if (!admits(o, m, mem, GridTabu::kStrong, seed, climber, step, j,
                    st.cand_value[c] - st.x[c])) {
            ++seen.tabu;
            continue;
        }
        admissible.push_back(j);
    }
    a = static_cast<std::int32_t>(admissible.size());
    if (a == 0) {
        ++seen.none;
        return -1;
    }
    const auto draw = [&](GridDraw w) { return gpu_fj::grid_draw(seed, climber, step, w); };
    if (a < o.no_move_below &&
        gpu_fj::grid_uniform(draw(GridDraw::kNoMove)) < o.no_move_probability) {
        ++seen.declined;
        return -1;
    }
    if (gpu_fj::grid_uniform(draw(GridDraw::kRandomPick)) < o.random_pick_probability) {
        ++seen.random;
        return admissible[gpu_fj::grid_below(draw(GridDraw::kRandomIndex), a)];
    }
    const std::int64_t offset = gpu_fj::grid_below(draw(GridDraw::kOffset), a);
    const std::int64_t scanned = std::min(a, o.max_scanned_candidates);
    if (offset + scanned > a) {
        ++seen.wrapped;
    }
    std::int32_t best = -1;
    std::int32_t tied = 0;
    for (std::int64_t i = 0; i < scanned; ++i) {
        const std::int32_t j = admissible[(offset + i) % a];
        if (!admits(o, m, mem, GridTabu::kScan, seed, climber, step, j,
                    st.cand_value[j] - st.x[j])) {
            ++seen.small;
            continue;
        }
        // The scan adds the objective's bonus (0 in feasibility mode).
        const auto score = [&](std::int32_t c) {
            return std::pair{
                st.cand_base[c],
                st.cand_bonus[c] + objective_move(m, st, c, st.cand_value[c] - st.x[c]).bonus};
        };
        if (best < 0 || score(j) > score(best)) {
            best = j;
            tied = 1;
        } else if (score(j) == score(best)) {
            ++tied;
            best = std::max(best, j);
        }
    }
    sampled = true;
    if (best < 0) {
        ++seen.filtered;
        return -1;
    }
    ++seen.argmax;
    if (tied > 1) {
        ++seen.ties;
    }
    return best;
}

// What the replay saw of local minima.
struct Minima {
    std::int64_t bumps = 0;
    std::int64_t smooths = 0;
    std::int64_t escapes = 0;    // minima that took an escape move
    std::int64_t reversals = 0;  // escape candidates skipped as the last move's reversal
    std::int64_t weak = 0;       // escape candidates the weak tabu skipped
    std::int64_t exits = 0;      // climbers finished past `minima_for_exit`
    std::int64_t feasible = 0;   // climbers finished at a feasible point
    std::int64_t skipped = 0;    // periodic recomputes a finished climber skipped
};

// One climber as the host replays it: its point and weights, and the
// counters `stats` reports.
struct Replay {
    std::vector<double> x;
    std::vector<std::int32_t> left, right;
    std::int32_t last_col = -1;
    std::int32_t last_dir = 0;
    Memory mem;
    std::int32_t move = -1;
    std::uint64_t steps = 0;
    std::uint64_t effort = 0;
    std::uint64_t minima = 0;
    std::uint64_t since = 0;
    std::int64_t min_violated = 0;
    bool finished = false;
};

std::uint64_t row_length(const gpu_fj::GridModel::Arrays& a, std::int32_t r) {
    return static_cast<std::uint64_t>(a.row_start[r + 1] - a.row_start[r]);
}

std::uint64_t finite_sides(const gpu_fj::GridModel::Arrays& a, std::int32_t r) {
    return (std::isfinite(a.row_upper[r]) ? 1 : 0) + (std::isfinite(a.row_lower[r]) ? 1 : 0);
}

// A seed's effort: upstream's `init`, `2 z` on its model of one constraint
// per finite side.
std::uint64_t seed_effort(const gpu_fj::GridModel::Arrays& a) {
    std::uint64_t cells = 0;
    for (std::int32_t r = 0; r + 1 < static_cast<std::int32_t>(a.row_start.size()); ++r) {
        cells += 2 * finite_sides(a, r) * row_length(a, r);
    }
    return cells;
}

// Climber `climber`'s step `step` from state `st`, replayed on `rep`
// independently of the kernels: the selection, and at a local minimum the
// weights (sections 6 and 9 of the design note) and the escape move; the
// move, and the effort of each.  The feasibility check is the caller's.
void replay_step(Moves& moves, Minima& minima, Replay& rep, const gpu_fj::GridModel::Arrays& a,
                 const gpu_fj::GridModelData& d, const GridClimber::Options& o,
                 const GridClimber::State& st, std::uint64_t seed, std::int32_t climber) {
    using gpu_fj::GridDraw;
    rep.move = -1;
    if (rep.finished) {
        return;
    }
    const auto draw = [&](GridDraw w) { return gpu_fj::grid_draw(seed, climber, rep.steps, w); };
    bool sampled = false;
    std::int32_t admissible = 0;
    std::int32_t j =
        expected_move(moves, o, a, rep.mem, st, seed, climber, rep.steps, sampled, admissible);
    double value = j >= 0 ? st.cand_value[j] : 0.0;
    if (sampled) {
        rep.effort += static_cast<std::uint64_t>(std::min(25, admissible));
    }
    if (j < 0) {
        const double tol = d.violation_tol;
        std::vector<std::int32_t> rows;  // violated, in row order
        for (std::int32_t r = 0; r < d.nrow; ++r) {
            if (st.violated_bit[r] != 0) {
                rows.push_back(r);
            }
        }
        if (gpu_fj::grid_uniform(draw(GridDraw::kSmooth)) < o.weight_smoothing_probability) {
            ++minima.smooths;
            for (std::int32_t r = 0; r < d.nrow; ++r) {
                if (st.violated_bit[r] == 0 && (rep.left[r] > 0 || rep.right[r] > 0)) {
                    rep.left[r] = std::max(rep.left[r] - 1, 0);
                    rep.right[r] = std::max(rep.right[r] - 1, 0);
                    rep.effort += row_length(a, r);
                }
            }
        } else {
            ++minima.bumps;
            for (const std::int32_t r : rows) {
                std::int32_t& w = st.lhs[r] > a.row_upper[r] + tol ? rep.right[r] : rep.left[r];
                w = w == std::numeric_limits<std::int32_t>::max() ? w : w + 1;
                rep.effort += row_length(a, r);
            }
        }
        if (!rows.empty()) {
            const auto count = static_cast<std::int32_t>(rows.size());
            const std::int32_t r = rows[gpu_fj::grid_below(draw(GridDraw::kEscapeRow), count)];
            Score best{kNoMove, kNoMove};
            for (std::int32_t q = a.row_start[r]; q < a.row_start[r + 1]; ++q) {
                const std::int32_t c = a.row_index[q];
                const double v = mtm(a, d, st.lhs[r], a.row_lower[r], a.row_upper[r],
                                     1.0 / a.row_value[q], c, st.x[c]);
                const double delta = v - st.x[c];
                if (delta == 0.0) {
                    continue;
                }
                if (o.tabu) {
                    if (!admits(o, a, rep.mem, gpu_fj::GridTabu::kWeak, seed, climber, rep.steps, c,
                                delta)) {
                        ++minima.weak;
                        continue;
                    }
                } else if (c == rep.last_col && (delta > 0.0 ? 1 : -1) != rep.last_dir) {
                    ++minima.reversals;
                    continue;
                }
                const Score s = score_move(a, d, st.lhs, rep.left, rep.right, c, delta);
                // Ties to the later cell: `>=` as the row is walked forwards.
                if (s.base > best.base || (s.base == best.base && s.bonus >= best.bonus)) {
                    best = s;
                    j = c;
                    value = v;
                }
            }
            if (j >= 0) {
                ++minima.escapes;
            }
        }
        ++rep.minima;
        ++rep.since;
        if (std::cmp_greater(rep.since, o.minima_for_exit)) {
            rep.finished = true;
            ++minima.exits;
        }
    }
    if (j >= 0) {
        for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
            const std::int32_t r = a.col_row[p];
            rep.effort += finite_sides(a, r) * (row_length(a, r) + 1);
        }
        const double delta = value - rep.x[j];
        const auto at = static_cast<std::int64_t>(rep.steps);
        rep.last_dir = delta > 0.0 ? 1 : -1;
        rep.last_col = j;
        (delta > 0.0 ? rep.mem.up : rep.mem.down)[static_cast<std::size_t>(j)] = at;
        if (o.tabu_rule().small(delta, a.col_lower[j], a.col_upper[j])) {
            rep.mem.small = at;
        }
        rep.x[j] = value;
    }
    rep.move = j;
    ++rep.steps;
}

}  // namespace

TEST_CASE("gpu_fj: a seeded grid climber's state matches a host recomputation", "[gpu]") {
    Seen seen;
    for (const char* instance : gpu_test::kInstances) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        const GridClimber::Options options = feasibility(2);
        const auto model = build_model(d, options);
        gpu_fj::GridModel::Arrays a;
        std::string error;
        REQUIRE(model->download(a, error));
        auto climber = GridClimber::create(*model, options, error);
        INFO(error);
        REQUIRE(climber != nullptr);
        REQUIRE(climber->count() == 2);
        const std::vector<std::vector<double>> starts = {gpu_test::bound_start(d),
                                                         gpu_test::interior_start(d)};
        GridClimber::State unseeded;
        REQUIRE_FALSE(climber->read_state(1, unseeded, error));
        // Climber 1 sits past climber 0's arrays, and a second seed of the
        // same climber, weights kept, rebuilds everything else.  (Kept
        // weights differ from reset ones only once a run bumps them, #395.)
        for (std::int32_t k = 0; k < 2; ++k) {
            for (std::size_t i = 0; i < starts.size(); ++i) {
                const std::vector<double>& start = starts[(i + k) % starts.size()];
                // Climber 1's first seed asks to keep weights it never had:
                // they are reset all the same.
                REQUIRE(climber->seed(k, start, 7 + k, i > 0 || k == 1, error));
                GridClimber::State st;
                REQUIRE(climber->read_state(k, st, error));
                REQUIRE(st.x == start);
                REQUIRE(st.last_move == -1);
                const std::vector<std::int32_t> w(static_cast<std::size_t>(d.nrow),
                                                  options.initial_weight);
                require_state(seen, a, d, st, w, w, true);
                GridClimber::Stats stats;
                REQUIRE(climber->stats(k, stats, error));
                REQUIRE(stats.steps == 0);
                REQUIRE(stats.effort == seed_effort(a));
                REQUIRE(stats.minima == 0);
                REQUIRE(stats.improvements == 0);
                REQUIRE(stats.best_objective == std::numeric_limits<double>::infinity());
                REQUIRE(std::cmp_equal(stats.violated_rows, st.violated.size()));
                REQUIRE(stats.min_violated_rows == stats.violated_rows);
                REQUIRE_FALSE(stats.finished);
                std::vector<double> best{1.0};
                REQUIRE(climber->read_best(k, best, error));
                REQUIRE(best.empty());
            }
        }
        GridClimber::State st;
        REQUIRE(climber->read_state(0, st, error));
        REQUIRE(st.x == starts[1]);
    }
    REQUIRE(seen.violated > 0);
    REQUIRE(seen.flips > 0);
    REQUIRE(seen.mtm > 0);
}

TEST_CASE("gpu_fj: a grid climber's steps match a host replay", "[gpu]") {
    constexpr std::uint64_t kSteps = 40;
    const bool tabu = GENERATE(false, true);
    INFO("tabu " << tabu);
    Seen seen;
    Moves moves;
    Minima minima;
    for (const char* instance : gpu_test::kInstances) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        for (const bool related : {true, false}) {
            INFO("related table " << related);
            GridClimber::Options options = feasibility(2);
            // Small enough that every branch of the selection, a wrapped
            // scan and the periodic recompute all run.
            options.max_scanned_candidates = 7;
            options.random_pick_probability = 0.2;
            options.no_move_probability = 0.5;
            options.lhs_refresh_period = 9;
            // And the minimum's two weight rules and its exit.
            options.weight_smoothing_probability = 0.3;
            options.minima_for_exit = 12;
            // And the move memory: a threshold that makes a unit move on an
            // integer column of range 2 or more small, so the filter runs.
            options.tabu = tabu;
            options.small_move_tabu_threshold = 0.6;
            const auto model =
                build_model(d, options, related ? std::numeric_limits<std::uint64_t>::max() : 0);
            REQUIRE(model->has_related_table() == related);
            gpu_fj::GridModel::Arrays a;
            std::string error;
            REQUIRE(model->download(a, error));
            auto climber = GridClimber::create(*model, options, error);
            INFO(error);
            REQUIRE(climber != nullptr);
            const std::vector<std::uint64_t> seeds = {11, 12};
            const std::vector<std::vector<double>> starts = {gpu_test::bound_start(d),
                                                             gpu_test::interior_start(d)};
            std::vector<GridClimber::State> before(2);
            std::vector<Replay> rep(2);
            std::vector<std::vector<long double>> moved(
                2, std::vector<long double>(static_cast<std::size_t>(d.nrow), 0.0L));
            for (std::int32_t k = 0; k < 2; ++k) {
                REQUIRE(climber->seed(k, starts[k], seeds[k], false, error));
                REQUIRE(climber->read_state(k, before[k], error));
                rep[k].x = starts[k];
                rep[k].left.assign(static_cast<std::size_t>(d.nrow), options.initial_weight);
                rep[k].right = rep[k].left;
                rep[k].effort = seed_effort(a);
                rep[k].min_violated = static_cast<std::int64_t>(before[k].violated.size());
                rep[k].mem.up.assign(static_cast<std::size_t>(d.ncol), gpu_fj::kGridNever);
                rep[k].mem.down = rep[k].mem.up;
                REQUIRE(before[k].tabu_up == rep[k].mem.up);
                REQUIRE(before[k].tabu_down == rep[k].mem.down);
                REQUIRE(before[k].last_small == rep[k].mem.small);
            }
            for (std::uint64_t step = 0; step < kSteps; ++step) {
                INFO("step " << step);
                std::vector<bool> active(2);
                for (std::int32_t k = 0; k < 2; ++k) {
                    active[k] = !rep[k].finished;
                    replay_step(moves, minima, rep[k], a, d, options, before[k], seeds[k], k);
                }
                REQUIRE(climber->run(1, error));
                for (std::int32_t k = 0; k < 2; ++k) {
                    INFO("climber " << k);
                    Replay& r = rep[k];
                    GridClimber::State st;
                    REQUIRE(climber->read_state(k, st, error));
                    REQUIRE(st.last_move == r.move);
                    // A moved column takes its candidate's (or its escape's)
                    // value exactly, and stamps its memory, tabu or not.
                    REQUIRE(st.x == r.x);
                    REQUIRE(st.tabu_up == r.mem.up);
                    REQUIRE(st.tabu_down == r.mem.down);
                    REQUIRE(st.last_small == r.mem.small);
                    // Feasibility mode finishes at a feasible point, the
                    // minimum that passes the exit's included; the first
                    // since the seed beats the +inf target.
                    if (active[k] && st.violated.empty()) {
                        r.finished = true;
                        r.since = 0;
                        ++minima.feasible;
                    }
                    // A climber finished by now skips the recompute.
                    const bool period =
                        (step + 1) % static_cast<std::uint64_t>(options.lhs_refresh_period) == 0;
                    const bool recomputed = period && !r.finished;
                    if (period && r.finished) {
                        ++minima.skipped;
                    }
                    std::vector<long double>& mv = moved[k];
                    if (recomputed) {
                        std::ranges::fill(mv, 0.0L);
                    } else if (const std::int32_t j = r.move; j >= 0) {
                        const long double delta = static_cast<long double>(r.x[j]) - before[k].x[j];
                        for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
                            mv[a.col_row[p]] += std::fabs(a.col_value[p] * delta);
                        }
                    }
                    require_state(seen, a, d, st, r.left, r.right, recomputed, mv);
                    GridClimber::Stats stats;
                    REQUIRE(climber->stats(k, stats, error));
                    if (active[k]) {
                        r.min_violated = std::min<std::int64_t>(
                            r.min_violated, static_cast<std::int64_t>(st.violated.size()));
                    }
                    REQUIRE(stats.improvements == (st.violated.empty() ? 1U : 0U));
                    REQUIRE(stats.steps == r.steps);
                    REQUIRE(stats.effort == r.effort);
                    REQUIRE(stats.minima == r.minima);
                    REQUIRE(stats.minima_since_improvement == r.since);
                    REQUIRE(stats.finished == r.finished);
                    REQUIRE(std::cmp_equal(stats.violated_rows, st.violated.size()));
                    REQUIRE(stats.min_violated_rows == r.min_violated);
                    std::vector<double> best;
                    REQUIRE(climber->read_best(k, best, error));
                    REQUIRE(best == (st.violated.empty() ? st.x : std::vector<double>{}));
                    before[k] = std::move(st);
                }
            }
        }
    }
    REQUIRE(seen.violated > 0);
    REQUIRE(seen.flips > 0);
    REQUIRE(seen.mtm > 0);
    REQUIRE(moves.none > 0);
    REQUIRE(moves.declined > 0);
    REQUIRE(moves.random > 0);
    REQUIRE(moves.argmax > 0);
    REQUIRE(moves.ties > 0);
    REQUIRE(moves.wrapped > 0);
    REQUIRE(minima.bumps > 0);
    REQUIRE(minima.smooths > 0);
    REQUIRE(minima.escapes > 0);
    REQUIRE(minima.exits > 0);
    REQUIRE(minima.skipped > 0);
    // Each rule ran in its mode, and none in the other.
    if (tabu) {
        REQUIRE(moves.tabu > 0);
        REQUIRE(moves.small > 0);
        REQUIRE(moves.filtered > 0);
        REQUIRE(minima.weak > 0);
        REQUIRE(minima.reversals == 0);
    } else {
        REQUIRE(moves.tabu == 0);
        REQUIRE(moves.small == 0);
        REQUIRE(moves.filtered == 0);
        REQUIRE(minima.weak == 0);
        REQUIRE(minima.reversals > 0);
    }
}

TEST_CASE("gpu_fj: a grid climber is refused when misused or when it does not fit", "[gpu]") {
    Highs highs;
    gpu_test::read(highs, "gesa2.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    const auto model = build_model(d, feasibility());
    std::string error;

    // The objective mode is off by default, and taken when asked for.
    REQUIRE_FALSE(GridClimber::Options{}.objective);
    GridClimber::Options objective = feasibility();
    objective.objective = true;
    REQUIRE(GridClimber::create(*model, objective, error) != nullptr);

    REQUIRE(GridClimber::create(*model, feasibility(0), error) == nullptr);
    REQUIRE(error.starts_with("grid climber: climbers must be"));

    error.clear();
    REQUIRE(GridClimber::create(*model, feasibility(std::numeric_limits<std::int32_t>::max()),
                                error) == nullptr);
    REQUIRE(error.starts_with("grid climber: needs "));

    const std::vector<void (*)(GridClimber::Options&)> bad = {
        [](GridClimber::Options& o) { o.lhs_refresh_period = 0; },
        [](GridClimber::Options& o) { o.max_scanned_candidates = 0; },
        [](GridClimber::Options& o) { o.no_move_probability = -0.1; },
        [](GridClimber::Options& o) { o.no_move_probability = 1.5; },
        [](GridClimber::Options& o) { o.random_pick_probability = 1.5; },
        [](GridClimber::Options& o) {
            o.random_pick_probability = std::numeric_limits<double>::quiet_NaN();
        },
        [](GridClimber::Options& o) { o.weight_smoothing_probability = 1.5; },
        [](GridClimber::Options& o) { o.minima_for_exit = -1; },
        [](GridClimber::Options& o) { o.steps_per_replay = 0; },
    };
    for (std::size_t i = 0; i < bad.size(); ++i) {
        INFO("bad option " << i);
        GridClimber::Options options = feasibility();
        bad[i](options);
        error.clear();
        REQUIRE(GridClimber::create(*model, options, error) == nullptr);
        REQUIRE(error.starts_with("grid climber: lhs_refresh_period"));
    }
    const std::vector<void (*)(GridClimber::Options&)> bad_tabu = {
        [](GridClimber::Options& o) { o.tabu_tenure_min = -1; },
        [](GridClimber::Options& o) { o.tabu_tenure_max = o.tabu_tenure_min - 1; },
        [](GridClimber::Options& o) { o.small_move_tabu_tenure = -1; },
        [](GridClimber::Options& o) { o.small_move_tabu_threshold = -1e-6; },
        [](GridClimber::Options& o) {
            o.small_move_tabu_threshold = std::numeric_limits<double>::quiet_NaN();
        },
    };
    for (std::size_t i = 0; i < bad_tabu.size(); ++i) {
        INFO("bad tabu option " << i);
        GridClimber::Options options = feasibility();
        bad_tabu[i](options);
        error.clear();
        REQUIRE(GridClimber::create(*model, options, error) == nullptr);
        REQUIRE(error.starts_with("grid climber: tabu_tenure_min"));
    }

    auto climber = GridClimber::create(*model, feasibility(), error);
    REQUIRE(climber != nullptr);
    REQUIRE_FALSE(climber->run(1, error));
    REQUIRE(error == "grid climber: run takes seeded climbers");
    const std::vector<double> start = gpu_test::bound_start(d);
    REQUIRE_FALSE(climber->seed(1, start, 0, false, error));
    REQUIRE_FALSE(climber->seed(0, std::vector<double>(start.size() + 1), 0, false, error));
    GridClimber::State st;
    REQUIRE_FALSE(climber->read_state(-1, st, error));
    GridClimber::Stats stats;
    REQUIRE_FALSE(climber->stats(0, stats, error));
    REQUIRE(error == "grid climber: stats and read_best take a seeded climber");
    std::vector<double> best;
    REQUIRE_FALSE(climber->read_best(1, best, error));
    REQUIRE_FALSE(climber->launch(1, error));
    REQUIRE(error == "grid climber: launch takes seeded climbers");
}

namespace {

void require_same(const GridClimber::State& a, const GridClimber::State& b) {
    REQUIRE(a.last_move == b.last_move);
    REQUIRE(a.x == b.x);
    REQUIRE(a.cand_value == b.cand_value);
    REQUIRE(a.cand_base == b.cand_base);
    REQUIRE(a.cand_bonus == b.cand_bonus);
    REQUIRE(a.lift_value == b.lift_value);
    REQUIRE(a.lift_base == b.lift_base);
    REQUIRE(a.break_value == b.break_value);
    REQUIRE(a.break_base == b.break_base);
    REQUIRE(a.break_bonus == b.break_bonus);
    REQUIRE(a.refresh == b.refresh);
    REQUIRE(a.lhs == b.lhs);
    REQUIRE(a.lhs_comp == b.lhs_comp);
    REQUIRE(a.weight_left == b.weight_left);
    REQUIRE(a.weight_right == b.weight_right);
    REQUIRE(a.violated == b.violated);
    REQUIRE(a.violated_pos == b.violated_pos);
    REQUIRE(a.violated_bit == b.violated_bit);
    REQUIRE(a.tabu_up == b.tabu_up);
    REQUIRE(a.tabu_down == b.tabu_down);
    REQUIRE(a.last_small == b.last_small);
    REQUIRE(std::bit_cast<std::uint64_t>(a.objective) == std::bit_cast<std::uint64_t>(b.objective));
    REQUIRE(a.objective_weight == b.objective_weight);
    REQUIRE(std::bit_cast<std::uint64_t>(a.target) == std::bit_cast<std::uint64_t>(b.target));
}

void require_same(const GridClimber::Stats& a, const GridClimber::Stats& b) {
    REQUIRE(a.steps == b.steps);
    REQUIRE(a.effort == b.effort);
    REQUIRE(a.minima == b.minima);
    REQUIRE(a.minima_since_improvement == b.minima_since_improvement);
    REQUIRE(a.improvements == b.improvements);
    REQUIRE(std::bit_cast<std::uint64_t>(a.best_objective) ==
            std::bit_cast<std::uint64_t>(b.best_objective));
    REQUIRE(a.violated_rows == b.violated_rows);
    REQUIRE(a.min_violated_rows == b.min_violated_rows);
    REQUIRE(a.finished == b.finished);
}

// Adds a row no point satisfies, a finite-upper column above its bound, so
// a climber never finishes in feasibility mode, while its minima never exit
// (`minima_for_exit` at the max).
void add_unsatisfiable_row(Highs& highs) {
    const HighsLp& lp = highs.getLp();
    std::int32_t col = 0;
    while (!std::isfinite(lp.col_upper_[col])) {
        ++col;
    }
    const double one = 1.0;
    REQUIRE(highs.addRow(lp.col_upper_[col] + 1.0, kHighsInf, 1, &col, &one) == HighsStatus::kOk);
}

GridClimber::Options never_finishing() {
    GridClimber::Options options = feasibility();
    options.minima_for_exit = std::numeric_limits<std::int64_t>::max();
    return options;
}

// Polls the launch to its end.  No clock: a launch ends on its budget.
GridClimber::Poll finish(GridClimber& climber, std::string& error) {
    GridClimber::Poll p = GridClimber::Poll::kRunning;
    while ((p = climber.poll(error)) == GridClimber::Poll::kRunning) {
        std::this_thread::yield();
    }
    return p;
}

std::uint64_t steps_of(const GridClimber& climber, std::int32_t k) {
    GridClimber::Stats stats;
    std::string error;
    REQUIRE(climber.stats(k, stats, error));
    return stats.steps;
}

}  // namespace

// The same seed and the same sequence of `run` calls give the same state,
// bit for bit, on one GPU (the design note on #315, section 8): a climber
// seeded again from the same point and seed, its weights reset, beside a
// differently seeded neighbour, and run in other `run` sizes, is where it
// was at every chunk's end.
TEST_CASE("gpu_fj: a grid climber's seed reproduces bit for bit", "[gpu]") {
    constexpr std::uint64_t kChunk = 150;
    constexpr int kChunks = 4;
    const bool tabu = GENERATE(false, true);
    INFO("tabu " << tabu);
    for (const char* instance : gpu_test::kInstances) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        GridClimber::Options options = feasibility(2);
        options.weight_smoothing_probability = 0.05;
        options.lhs_refresh_period = 70;
        options.tabu = tabu;
        const auto model = build_model(d, options);
        std::string error;
        auto climber = GridClimber::create(*model, options, error);
        INFO(error);
        REQUIRE(climber != nullptr);
        const std::vector<double> start = gpu_test::interior_start(d);
        std::vector<GridClimber::State> states;
        std::vector<GridClimber::Stats> stats;
        for (int pass = 0; pass < 2; ++pass) {
            INFO("pass " << pass);
            // Climber 1 carries the other pass's seed, so the passes differ
            // in what shares the device with climber 0.
            REQUIRE(climber->seed(0, start, 99, false, error));
            REQUIRE(climber->seed(1, gpu_test::bound_start(d), 5 + pass, false, error));
            for (int chunk = 0; chunk < kChunks; ++chunk) {
                INFO("chunk " << chunk);
                if (pass == 0) {
                    REQUIRE(climber->run(kChunk, error));
                } else {
                    REQUIRE(climber->run(kChunk / 3, error));
                    REQUIRE(climber->run(kChunk - (kChunk / 3), error));
                }
                GridClimber::State st;
                GridClimber::Stats sts;
                REQUIRE(climber->read_state(0, st, error));
                REQUIRE(climber->stats(0, sts, error));
                if (pass == 0) {
                    states.push_back(std::move(st));
                    stats.push_back(sts);
                } else {
                    require_same(st, states[chunk]);
                    require_same(sts, stats[chunk]);
                }
            }
        }
        REQUIRE(stats.back().steps > 0);
    }
}

// Upstream's cuPDLP-C wrapper ended every GPU solve in `cudaDeviceReset()`,
// which frees every device allocation in the process and destroys the
// context under any other thread still on the device (#299).  The patch
// drops the reset, so a climber seeded before a PDLP solve still reads back,
// and still runs, after it.
TEST_CASE("gpu_fj: a cuPDLP solve leaves other device allocations alive (#299)", "[gpu]") {
    Highs highs;
    gpu_test::read(highs, "flugpl.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    const GridClimber::Options options = never_finishing();
    const auto model = build_model(d, options);
    std::string error;
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    const std::vector<double> start = gpu_test::bound_start(d);
    REQUIRE(climber->seed(0, start, 0, false, error));
    REQUIRE(climber->run(100, error));
    REQUIRE(steps_of(*climber, 0) > 0);
    GridClimber::State before;
    REQUIRE(climber->read_state(0, before, error));

    Highs pdlp;
    pdlp.setOptionValue("output_flag", false);
    pdlp.setOptionValue("solver", "pdlp");
    pdlp.setOptionValue("solve_relaxation", true);
    pdlp.setOptionValue("presolve", "off");
    REQUIRE(pdlp.passModel(highs.getLp()) == HighsStatus::kOk);
    REQUIRE(pdlp.run() == HighsStatus::kOk);
    REQUIRE(pdlp.getInfo().pdlp_iteration_count > 0);

    GridClimber::State after;
    REQUIRE(climber->read_state(0, after, error));
    require_same(after, before);
    REQUIRE(climber->seed(0, start, 0, false, error));
    REQUIRE(climber->run(100, error));
    REQUIRE(climber->read_state(0, after, error));
    require_same(after, before);
}

// With the tabu, a selected move never reverses a column's move within
// that move's tenure, and an escape never reverses the step before's move:
// read off the device's own state, step by step, on a climber that never
// finishes.  Not vacuous: candidates are refused and moves do reverse.
TEST_CASE("gpu_fj: a grid climber's tabu move is never taken within its tenure", "[gpu]") {
    constexpr std::uint64_t kSteps = 300;
    constexpr std::uint64_t kSeed = 7;
    std::int64_t refused = 0;
    std::int64_t reversed = 0;
    std::int64_t escapes = 0;
    for (const char* instance : gpu_test::kInstances) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        add_unsatisfiable_row(highs);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        GridClimber::Options options = never_finishing();
        options.tabu = true;
        // Half the steps a random pick among the admissible columns, so a
        // tabu candidate the count let through would be taken soon.
        options.random_pick_probability = 0.5;
        const gpu_fj::GridTabuRule rule = options.tabu_rule();
        const auto model = build_model(d, options);
        std::string error;
        auto climber = GridClimber::create(*model, options, error);
        INFO(error);
        REQUIRE(climber != nullptr);
        REQUIRE(climber->seed(0, gpu_test::bound_start(d), kSeed, false, error));
        GridClimber::State before;
        REQUIRE(climber->read_state(0, before, error));
        for (std::uint64_t step = 0; step < kSteps; ++step) {
            INFO("step " << step);
            const auto at = static_cast<std::int64_t>(step);
            for (std::size_t j = 0; j < before.cand_base.size(); ++j) {
                const double delta = before.cand_value[j] - before.x[j];
                const std::int64_t last = delta < 0.0 ? before.tabu_up[j] : before.tabu_down[j];
                if (before.cand_base[j] > 0 && last != gpu_fj::kGridNever &&
                    at - last <= rule.tenure(kSeed, 0, last)) {
                    ++refused;
                }
            }
            GridClimber::Stats prior;
            REQUIRE(climber->stats(0, prior, error));
            REQUIRE(climber->run(1, error));
            GridClimber::State st;
            GridClimber::Stats now;
            REQUIRE(climber->read_state(0, st, error));
            REQUIRE(climber->stats(0, now, error));
            REQUIRE(!now.finished);
            if (const std::int32_t j = st.last_move; j >= 0) {
                const double delta = st.x[j] - before.x[j];
                REQUIRE(delta != 0.0);
                const std::int64_t last = delta < 0.0 ? before.tabu_up[j] : before.tabu_down[j];
                if (now.minima > prior.minima) {
                    ++escapes;
                    REQUIRE(at != last + 1);
                } else if (last != gpu_fj::kGridNever) {
                    ++reversed;
                    REQUIRE(at - last > rule.tenure(kSeed, 0, last));
                }
            }
            before = std::move(st);
        }
    }
    REQUIRE(refused > 0);
    REQUIRE(reversed > 0);
    REQUIRE(escapes > 0);
}

// The incremental LHS, Kahan-compensated, drifts by no more than the
// state check's tolerance over 10^5 steps with no recompute: on gesa2 with
// one row no point satisfies, so the climber never finishes.
TEST_CASE("gpu_fj: a grid climber's LHS does not drift over 10^5 steps", "[gpu]") {
    constexpr std::uint64_t kSteps = 100000;
    Highs highs;
    gpu_test::read(highs, "gesa2.mps");
    add_unsatisfiable_row(highs);
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    GridClimber::Options options = never_finishing();
    options.lhs_refresh_period = 2 * kSteps;
    const auto model = build_model(d, options);
    gpu_fj::GridModel::Arrays a;
    std::string error;
    REQUIRE(model->download(a, error));
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    REQUIRE(climber->seed(0, gpu_test::interior_start(d), 3, false, error));
    REQUIRE(climber->run(kSteps, error));
    GridClimber::Stats stats;
    REQUIRE(climber->stats(0, stats, error));
    REQUIRE(stats.steps == kSteps);
    REQUIRE_FALSE(stats.finished);
    REQUIRE(stats.minima > 0);
    REQUIRE(stats.violated_rows > 0);
    GridClimber::State st;
    REQUIRE(climber->read_state(0, st, error));
    Seen seen;
    require_state(seen, a, d, st, st.weight_left, st.weight_right, false);
}

// The climber finds a feasible point on the presolved bundled MIPs the old
// climber's test solves, from FJ's own start, one climber with no restart,
// within that test's effort cap; the best point is that feasible point.
TEST_CASE("gpu_fj: a grid climber finds a feasible point on presolved bundled MIPs", "[gpu]") {
    constexpr std::uint64_t kChunk = 500;
    for (const char* instance : {"egout.mps", "bell5.mps", "lseu.mps", "gt2.mps"}) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        const GridClimber::Options options = feasibility();
        const auto model = build_model(d, options);
        std::string error;
        auto climber = GridClimber::create(*model, options, error);
        INFO(error);
        REQUIRE(climber != nullptr);
        REQUIRE(climber->seed(0, gpu_test::bound_start(d), 0, false, error));
        // SCIP's 128 x nnz (`test_core.cpp`).
        const std::uint64_t cap = 128 * static_cast<std::uint64_t>(d.nnz);
        GridClimber::Stats stats;
        do {
            REQUIRE(climber->run(kChunk, error));
            REQUIRE(climber->stats(0, stats, error));
        } while (!stats.finished && stats.effort < cap);
        INFO("steps " << stats.steps << ", minima " << stats.minima << ", effort " << stats.effort);
        REQUIRE(stats.improvements == 1);
        REQUIRE(stats.violated_rows == 0);
        REQUIRE(stats.min_violated_rows == 0);
        std::vector<double> best;
        REQUIRE(climber->read_best(0, best, error));
        REQUIRE(core_test::is_feasible(lp, best));
        double objective = 0.0;
        for (std::int32_t j = 0; j < d.ncol; ++j) {
            objective += lp.col_cost_[j] * best[j];
        }
        REQUIRE(std::fabs(objective - stats.best_objective) <= 1e-9 * (1.0 + std::fabs(objective)));
    }
}

namespace {

// Point `x`'s objective under the model's costs, summed in long double, and
// the sum of its terms' magnitudes, which scales a tolerance on it.
std::pair<long double, long double> objective_of(const gpu_fj::GridModel::Arrays& a,
                                                 std::span<const double> x) {
    long double sum = 0.0L;
    long double scale = 1.0L;
    for (std::size_t j = 0; j < x.size(); ++j) {
        const long double term = static_cast<long double>(a.col_cost[j]) * x[j];
        sum += term;
        scale += std::fabs(term);
    }
    return {sum, scale};
}

// A feasibility-mode climber's first feasible point from the bound start.
std::vector<double> feasible_start(const gpu_fj::GridModel& model, const gpu_fj::GridModelData& d) {
    constexpr std::uint64_t kChunk = 500;
    std::string error;
    auto finder = GridClimber::create(model, feasibility(), error);
    REQUIRE(finder != nullptr);
    REQUIRE(finder->seed(0, gpu_test::bound_start(d), 0, false, error));
    GridClimber::Stats stats;
    for (std::int32_t chunk = 0; chunk < 20 && !stats.finished; ++chunk) {
        REQUIRE(finder->run(kChunk, error));
        REQUIRE(finder->stats(0, stats, error));
    }
    std::vector<double> start;
    REQUIRE(finder->read_best(0, start, error));
    REQUIRE_FALSE(start.empty());
    return start;
}

}  // namespace

// The objective mode (#416) from a feasibility-mode climber's feasible
// point, aimed at that point's objective, with an imported objective weight
// so the first steps already score it: after every step each candidate
// matches the host's score with the objective's share,
// on the block and the load-balanced refresh alike (the same states); a
// minimum with no row violated bumps the objective weight (no smoothing
// here), any other step leaves it; a feasible point does not finish the
// climber; and within the steps the objective strictly improves, to a
// feasible point `read_best` gives.
TEST_CASE("gpu_fj: a grid climber's objective mode scores, weighs and improves", "[gpu]") {
    constexpr std::uint64_t kSteps = 200;
    constexpr std::uint64_t kChunk = 500;
    constexpr std::int32_t kWeight = 4;
    Seen seen;
    Moves moves;
    std::int64_t bumps = 0;
    std::int64_t crossings = 0;  // selected moves whose crossing bonus is not 0
    // At a feasible point no row is violated, so a candidate is a binary's
    // flip or nothing: bell5's improving moves are its general integers',
    // which the lift moves make (#417, off here); it is scored all the same.
    const std::array<std::pair<const char*, bool>, 3> instances = {
        {{"egout.mps", true}, {"bell5.mps", false}, {"lseu.mps", true}}};
    for (const auto& [instance, improves] : instances) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        const auto model = build_model(d, feasibility());
        gpu_fj::GridModel::Arrays a;
        std::string error;
        REQUIRE(model->download(a, error));
        const std::vector<double> start = feasible_start(*model, d);
        const auto start_objective = static_cast<double>(objective_of(a, start).first);
        std::vector<GridClimber::State> last(2);
        for (const bool balance : {false, true}) {
            INFO("load balance " << balance);
            GridClimber::Options o = feasibility();
            o.objective = true;
            o.load_balance = balance;
            o.load_balance_min_degree = 0;
            o.weight_smoothing_probability = 0.0;
            o.lhs_refresh_period = 9;
            auto climber = GridClimber::create(*model, o, error);
            INFO(error);
            REQUIRE(climber != nullptr);
            climber->set_target_objective(start_objective);
            REQUIRE(climber->seed(0, start, 3, false, error));
            GridClimber::Weights w;
            REQUIRE(climber->export_weights(0, w, error));
            REQUIRE(w.objective == 0);
            w.objective = kWeight;
            REQUIRE(climber->import_weights(0, w, error));
            REQUIRE(climber->export_weights(0, w, error));
            REQUIRE(w.objective == kWeight);
            GridClimber::State st;
            REQUIRE(climber->read_state(0, st, error));
            REQUIRE(st.objective_weight == kWeight);
            REQUIRE(st.target == start_objective - 1e-4);
            require_state(seen, a, d, st, st.weight_left, st.weight_right, true);
            GridClimber::Stats before;
            REQUIRE(climber->stats(0, before, error));
            std::vector<long double> moved(static_cast<std::size_t>(d.nrow), 0.0L);
            Memory mem;
            mem.up.assign(static_cast<std::size_t>(d.ncol), gpu_fj::kGridNever);
            mem.down = mem.up;
            for (std::uint64_t step = 0; step < kSteps; ++step) {
                INFO("step " << step);
                // The selection, its scan adding the crossing bonus.
                bool sampled = false;
                std::int32_t admissible = 0;
                const std::int32_t want =
                    expected_move(moves, o, a, mem, st, 3, 0, step, sampled, admissible);
                if (want >= 0 &&
                    objective_move(a, st, want, st.cand_value[want] - st.x[want]).bonus != 0) {
                    ++crossings;
                }
                REQUIRE(climber->run(1, error));
                GridClimber::State now;
                REQUIRE(climber->read_state(0, now, error));
                GridClimber::Stats after;
                REQUIRE(climber->stats(0, after, error));
                const bool minimum = after.minima > before.minima;
                const bool bump = minimum && st.violated.empty();
                bumps += bump ? 1 : 0;
                REQUIRE(minimum == (want < 0));
                if (!minimum) {
                    REQUIRE(now.last_move == want);
                }
                REQUIRE(now.objective_weight == st.objective_weight + (bump ? 1 : 0));
                REQUIRE_FALSE(after.finished);
                const bool recomputed =
                    (step + 1) % static_cast<std::uint64_t>(o.lhs_refresh_period) == 0;
                if (recomputed) {
                    std::ranges::fill(moved, 0.0L);
                } else if (const std::int32_t j = now.last_move; j >= 0) {
                    const long double delta = static_cast<long double>(now.x[j]) - st.x[j];
                    for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
                        moved[a.col_row[p]] += std::fabs(a.col_value[p] * delta);
                    }
                }
                require_state(seen, a, d, now, now.weight_left, now.weight_right, recomputed,
                              moved);
                const auto [sum, scale] = objective_of(a, now.x);
                REQUIRE(std::fabs(now.objective - sum) <= 1e-9L * scale);
                st = std::move(now);
                before = after;
            }
            last[balance ? 1 : 0] = st;
            // A `seed` keeping the weights keeps the objective weight too (on
            // a second `GridClimber`, so this one's run goes on undisturbed).
            {
                GridClimber::Weights kept;
                REQUIRE(climber->export_weights(0, kept, error));
                REQUIRE(kept.objective == st.objective_weight);
                auto again = GridClimber::create(*model, o, error);
                INFO(error);
                REQUIRE(again != nullptr);
                REQUIRE(again->seed(0, start, 3, false, error));
                REQUIRE(again->import_weights(0, kept, error));
                REQUIRE(again->seed(0, start, 4, true, error));
                GridClimber::State reseeded;
                REQUIRE(again->read_state(0, reseeded, error));
                REQUIRE(reseeded.objective_weight == st.objective_weight);
                REQUIRE(reseeded.weight_left == kept.left);
                REQUIRE(reseeded.weight_right == kept.right);
            }
            if (!improves) {
                continue;
            }
            // Then unchecked chunks until the first improvement, within a
            // bound on the steps.
            for (std::int32_t chunk = 0; chunk < 20 && before.improvements == 0; ++chunk) {
                REQUIRE(climber->run(kChunk, error));
                REQUIRE(climber->stats(0, before, error));
            }
            GridClimber::State end;
            REQUIRE(climber->read_state(0, end, error));
            INFO("best " << before.best_objective << ", start " << start_objective << ", steps "
                         << before.steps << ", minima " << before.minima << ", objective weight "
                         << end.objective_weight << ", violated " << before.violated_rows
                         << ", objective " << end.objective);
            REQUIRE(before.improvements > 0);
            REQUIRE(before.best_objective < start_objective);
            std::vector<double> best;
            REQUIRE(climber->read_best(0, best, error));
            REQUIRE(core_test::is_feasible(lp, best));
            const auto [sum, scale] = objective_of(a, best);
            REQUIRE(std::fabs(before.best_objective - sum) <= 1e-9L * scale);
        }
        require_same(last[0], last[1]);
    }
    REQUIRE(bumps > 0);
    REQUIRE(crossings > 0);
    REQUIRE(moves.argmax > 0);
    REQUIRE(seen.mtm > 0);
}

namespace {

bool within_bounds(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                   std::int32_t j, double v) {
    return v <= a.col_upper[j] + d.equality_tol && v >= a.col_lower[j] - d.equality_tol;
}

// `round(v)` as an `int64`, saturating short of `kNoMove`.
std::int64_t saturated(double v) {
    constexpr double kTop = 0x1p63;
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    const double r = std::round(v);
    if (r >= kTop) {
        return kMax;
    }
    return r <= -kTop ? -kMax : static_cast<std::int64_t>(r);
}

// Column `j`'s lift move from state `st` (cuOpt's `update_lift_moves`),
// written independently of the kernel: the improving end of the interval in
// which every finite side of every row of the column stays satisfied, its
// base the objective's rounded gain; `{x, kNoMove}` for none.
Candidate lift_move(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                    const GridClimber::State& st, std::int32_t j) {
    const double x = st.x[j];
    double lo = a.col_lower[j] - x;
    double hi = a.col_upper[j] - x;
    for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
        const double coeff = a.col_value[p];
        const double l = st.lhs[a.col_row[p]];
        const std::array<std::pair<double, bool>, 2> sides{
            {{a.cell_lower[p], false}, {a.cell_upper[p], true}}};
        for (const auto& [bound, upper_side] : sides) {
            if (!std::isfinite(bound)) {
                continue;
            }
            const double slack = upper_side ? bound - l : l - bound;
            const bool from_below = upper_side == (coeff < 0.0);
            double delta = (bound - l) / coeff;
            if (a.col_is_int[j] != 0) {
                delta = from_below ? std::ceil(delta) : std::floor(delta);
            }
            if (std::fabs(slack) <= d.violation_tol) {
                (from_below ? lo : hi) = 0.0;
            } else if (within_bounds(a, d, j, x + delta)) {
                (from_below ? lo : hi) = from_below ? std::fmax(lo, delta) : std::fmin(hi, delta);
            }
        }
    }
    if (lo >= hi) {
        lo = 0.0;
        hi = 0.0;
    }
    lo = within_bounds(a, d, j, x + lo) ? lo : 0.0;
    hi = within_bounds(a, d, j, x + hi) ? hi : 0.0;
    double delta = a.col_cost[j] < 0.0 ? hi : lo;
    delta = std::isfinite(delta) ? delta : 0.0;
    if (std::fabs(delta) <= d.equality_tol) {
        return {x, {kNoMove, 0}};
    }
    return {x + delta, {saturated(-a.col_cost[j] * delta), 0}};
}

// Column `j`'s breakthrough move from state `st` (cuOpt's
// `get_breakthrough_move`): the step taking the objective to the target,
// rounded on an integer column so the objective reaches it, the bound it heads for past one,
// scored over the column with the objective's base share; `{x, kNoMove}`
// for none.
Candidate breakthrough_move(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                            const GridClimber::State& st, std::int32_t j) {
    const double x = st.x[j];
    const double cost = a.col_cost[j];
    const double step = (st.target - st.objective) / cost;
    double v = x + step;
    if (a.col_is_int[j] != 0) {
        v = cost > 0.0 ? std::floor(x + step + d.equality_tol)
                       : std::ceil(x + step - d.equality_tol);
    }
    if (!within_bounds(a, d, j, v)) {
        v = cost > 0.0 ? a.col_lower[j] : a.col_upper[j];
    }
    if (std::fabs(v - x) <= d.equality_tol || !std::isfinite(v)) {
        return {x, {kNoMove, kNoMove}};
    }
    Score s = score_move(a, d, st.lhs, st.weight_left, st.weight_right, j, v - x);
    s.base += objective_move(a, st, j, v - x).base;
    return {v, s};
}

}  // namespace

// The lift and breakthrough moves (#417) from a feasible point aimed at its
// objective, with an imported objective weight and the tabu.  After each
// step every objective column's two moves match the host's recomputation
// from the state before it, value and score, while their conditions held (a
// lift move with no row violated, a breakthrough move above a finite
// target); a lift move keeps every row of its column satisfied and improves
// the objective; a breakthrough move takes the objective to the target, or
// to the bound it heads for; a column moved from a candidate without a
// positive base (no escape) took its lift move, else its breakthrough move.
// Every instance improves, bell5 included, whose improving moves are its
// general integers' (no row-driven candidate at a feasible point), and the
// block and load-balanced refresh take the same steps.  Without the
// objective mode the option is refused.
TEST_CASE("gpu_fj: a grid climber's lift and breakthrough moves score, keep rows and improve",
          "[gpu]") {
    constexpr std::uint64_t kSteps = 150;
    constexpr std::uint64_t kChunk = 500;
    constexpr std::int32_t kWeight = 4;
    std::int64_t lifts = 0;          // lift moves weighed with a positive base
    std::int64_t breakthroughs = 0;  // breakthrough moves weighed
    std::int64_t substituted = 0;    // steps that took a substitute
    for (const char* instance : {"bell5.mps", "egout.mps", "lseu.mps"}) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        const auto model = build_model(d, feasibility());
        gpu_fj::GridModel::Arrays a;
        std::string error;
        REQUIRE(model->download(a, error));
        {
            GridClimber::Options bad = feasibility();
            bad.objective_moves = true;
            REQUIRE(GridClimber::create(*model, bad, error) == nullptr);
        }
        const std::vector<double> start = feasible_start(*model, d);
        const auto start_objective = static_cast<double>(objective_of(a, start).first);
        std::vector<GridClimber::State> last(2);
        for (const bool balance : {false, true}) {
            INFO("load balance " << balance);
            GridClimber::Options o = feasibility();
            o.objective = true;
            o.objective_moves = true;
            o.tabu = true;
            o.load_balance = balance;
            o.weight_smoothing_probability = 0.0;
            auto climber = GridClimber::create(*model, o, error);
            INFO(error);
            REQUIRE(climber != nullptr);
            climber->set_target_objective(start_objective);
            REQUIRE(climber->seed(0, start, 3, false, error));
            GridClimber::Weights w;
            REQUIRE(climber->export_weights(0, w, error));
            w.objective = kWeight;
            REQUIRE(climber->import_weights(0, w, error));
            GridClimber::State st;
            REQUIRE(climber->read_state(0, st, error));
            GridClimber::Stats before;
            REQUIRE(climber->stats(0, before, error));
            for (std::uint64_t step = 0; step < kSteps; ++step) {
                INFO("step " << step);
                REQUIRE(climber->run(1, error));
                GridClimber::State now;
                REQUIRE(climber->read_state(0, now, error));
                GridClimber::Stats after;
                REQUIRE(climber->stats(0, after, error));
                const bool lift_on = st.violated.empty();
                const bool break_on = std::isfinite(st.target) && st.objective > st.target;
                for (std::int32_t j = 0; j < d.ncol; ++j) {
                    const double cost = a.col_cost[j];
                    if (cost == 0.0) {
                        continue;
                    }
                    INFO("column " << j);
                    if (lift_on) {
                        const Candidate want = lift_move(a, d, st, j);
                        REQUIRE(now.lift_value[j] == want.value);
                        REQUIRE(now.lift_base[j] == want.score.base);
                        if (want.score.base > 0) {
                            ++lifts;
                            const double delta = want.value - st.x[j];
                            REQUIRE(cost * delta < 0.0);
                            for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
                                const double moved =
                                    st.lhs[a.col_row[p]] + (a.col_value[p] * delta);
                                REQUIRE(moved <= a.cell_upper[p] + d.violation_tol);
                                REQUIRE(moved >= a.cell_lower[p] - d.violation_tol);
                            }
                        }
                    }
                    if (break_on && a.col_is_bin[j] == 0) {
                        const Candidate want = breakthrough_move(a, d, st, j);
                        REQUIRE(now.break_value[j] == want.value);
                        REQUIRE(now.break_base[j] == want.score.base);
                        REQUIRE(now.break_bonus[j] == want.score.bonus);
                        if (want.score.base != kNoMove) {
                            ++breakthroughs;
                            const double reached = st.objective + (cost * (want.value - st.x[j]));
                            const bool bound =
                                want.value == (cost > 0.0 ? a.col_lower[j] : a.col_upper[j]);
                            REQUIRE((bound ||
                                     reached <= st.target + (std::fabs(cost) * d.equality_tol) +
                                                    (1e-9 * (1.0 + std::fabs(st.target)))));
                        }
                    }
                }
                const std::int32_t j = now.last_move;
                if (after.minima == before.minima && j >= 0 && st.cand_base[j] <= 0) {
                    ++substituted;
                    const Candidate lift = st.violated.empty() && a.col_cost[j] != 0.0
                                               ? lift_move(a, d, st, j)
                                               : Candidate{st.x[j], {kNoMove, 0}};
                    if (lift.score.base > 0) {
                        REQUIRE(now.x[j] == lift.value);
                    } else {
                        REQUIRE(break_on);
                        const Candidate b = breakthrough_move(a, d, st, j);
                        REQUIRE(b.score.base > 0);
                        REQUIRE(now.x[j] == b.value);
                    }
                }
                st = std::move(now);
                before = after;
            }
            last[balance ? 1 : 0] = st;
            for (std::int32_t chunk = 0; chunk < 20 && before.improvements == 0; ++chunk) {
                REQUIRE(climber->run(kChunk, error));
                REQUIRE(climber->stats(0, before, error));
            }
            INFO("best " << before.best_objective << ", start " << start_objective);
            REQUIRE(before.improvements > 0);
            REQUIRE(before.best_objective < start_objective);
            std::vector<double> best;
            REQUIRE(climber->read_best(0, best, error));
            REQUIRE(core_test::is_feasible(lp, best));
        }
        require_same(last[0], last[1]);
    }
    REQUIRE(lifts > 0);
    REQUIRE(breakthroughs > 0);
    REQUIRE(substituted > 0);
}

namespace {

// An escape's best move as the host recomputes it: its column (-1 for none),
// value and score.
struct Escape {
    std::int32_t col = -1;
    double value = 0.0;
    Score score{kNoMove, kNoMove};
};

// Whether `(base, bonus, col)` beats escape `e`'s best, ties to the larger
// column, as the device's keys.
bool better(const Score& s, std::int32_t col, const Escape& e) {
    if (s.base != e.score.base) {
        return s.base > e.score.base;
    }
    if (s.bonus != e.score.bonus) {
        return s.bonus > e.score.bonus;
    }
    return col > e.col;
}

// Escape 2 from state `esc` (the state before the step, with the minimum's
// weights): every objective column's breakthrough move, binaries included,
// under the strong tabu, its score the candidate's with the objective's
// share and crossing bonus.
Escape escape_breakthrough(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                           const GridClimber::Options& o, const Memory& mem, std::uint64_t seed,
                           std::uint64_t step, const GridClimber::State& esc) {
    Escape best;
    for (std::int32_t j = 0; j < d.ncol; ++j) {
        if (a.col_cost[j] == 0.0) {
            continue;
        }
        const Candidate c = breakthrough_move(a, d, esc, j);
        const double delta = c.value - esc.x[j];
        if (c.score.base == kNoMove ||
            !admits(o, a, mem, gpu_fj::GridTabu::kStrong, seed, 0, step, j, delta)) {
            continue;
        }
        Score s = c.score;
        s.bonus += objective_move(a, esc, j, delta).bonus;
        if (better(s, j, best)) {
            best = {j, c.value, s};
        }
    }
    return best;
}

// Column `j`'s MTM value at `x` for a satisfied row `[lo, hi]` at `lhs`,
// coefficient `coeff` (cuOpt's `get_mtm_for_constraint`), written
// independently of the kernel: the first finite side, the lower first, made
// tight, rounded on an integer column down when `coeff * sign > 0` (`sign`
// -1 for the lower side), else up; past a bound, the lower bound when
// `coeff * sign > 0`, else the upper; none (NaN) for a free row.
double satisfied_mtm(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d, double lhs,
                     double lo, double hi, double coeff, std::int32_t j, double x) {
    const bool lower = std::isfinite(lo);
    if (!lower && !std::isfinite(hi)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double sign = lower ? -1.0 : 1.0;
    const bool positive = coeff * sign > 0.0;
    double v = x + (((lower ? lo : hi) - lhs) / coeff);
    const bool integer = a.col_is_int[j] != 0;
    if (integer) {
        v = positive ? std::floor(v + d.equality_tol) : std::ceil(v - d.equality_tol);
    }
    if (v < a.col_lower[j] || v > a.col_upper[j]) {
        v = positive ? a.col_lower[j] : a.col_upper[j];
    }
    return integer ? std::round(v) : v;
}

// Escape 3 from state `esc`: each objective column of a non-fixed range
// takes the best (ties to the smaller value) of its satisfied rows' MTM
// values, each row sampled as the device draws it (`GridDraw::kSatRow`),
// then passes the strong tabu; the grid's best.  `rows` counts what the
// draw saw.
struct SatRows {
    std::int64_t sampled = 0;  // satisfied rows the draw took
    std::int64_t skipped = 0;  // satisfied rows the draw left
    std::int64_t free = 0;     // taken rows with no finite side, which give no value
};

Escape escape_satisfied(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                        const GridClimber::Options& o, const Memory& mem, std::uint64_t seed,
                        std::uint64_t step, const GridClimber::State& esc, SatRows& rows) {
    const std::uint64_t draws = gpu_fj::grid_draw(seed, 0, step, gpu_fj::GridDraw::kSatRow);
    Escape best;
    for (std::int32_t j = 0; j < d.ncol; ++j) {
        if (a.col_cost[j] == 0.0 || a.col_lower[j] == a.col_upper[j]) {
            continue;
        }
        const std::int32_t begin = a.col_start[j];
        const std::int32_t end = a.col_start[j + 1];
        const double chance = std::fmin(1.0, 20.0 / static_cast<double>(end - begin));
        Escape column;
        for (std::int32_t p = begin; p < end; ++p) {
            const std::int32_t r = a.col_row[p];
            if (esc.violated_bit[r] != 0) {
                continue;
            }
            if (gpu_fj::grid_uniform(gpu_fj::grid_mix(draws ^ static_cast<std::uint64_t>(p))) >
                chance) {
                ++rows.skipped;
                continue;
            }
            ++rows.sampled;
            if (!std::isfinite(a.cell_lower[p]) && !std::isfinite(a.cell_upper[p])) {
                ++rows.free;
            }
            const double v = satisfied_mtm(a, d, esc.lhs[r], a.cell_lower[p], a.cell_upper[p],
                                           a.col_value[p], j, esc.x[j]);
            const double delta = v - esc.x[j];
            if (!std::isfinite(v) || std::fabs(delta) <= d.equality_tol) {
                continue;
            }
            Score s = score_move(a, d, esc.lhs, esc.weight_left, esc.weight_right, j, delta);
            const Score share = objective_move(a, esc, j, delta);
            s.base += share.base;
            s.bonus += share.bonus;
            const Score& b = column.score;
            if (s.base > b.base || (s.base == b.base && s.bonus > b.bonus) ||
                (s.base == b.base && s.bonus == b.bonus && v < column.value)) {
                column = {j, v, s};
            }
        }
        if (column.col < 0 || !admits(o, a, mem, gpu_fj::GridTabu::kStrong, seed, 0, step, j,
                                      column.value - esc.x[j])) {
            continue;
        }
        if (better(column.score, j, best)) {
            best = column;
        }
    }
    return best;
}

}  // namespace

// The objective escapes (#418) after the violated row's MTM (escape 1), from
// a feasible start aimed at its objective and from a bound start, with the
// tabu; on presolved instances and on unpresolved ones with a costed column
// over every row, whose satisfied rows outnumber the sample's 20, so the
// draw leaves some (escape 3 is rare: bell5's and gesa2's minima give it a
// few times, the dense column more).  At every local minimum the host recomputes escapes 2 and 3
// from the state before the step and the minimum's weights: escape 2's best (above a finite target)
// matches the device's, and is the move iff strictly better than escape 1's; escape 3 runs only
// when neither gave a move, its best matches, and is the move iff its base is positive.  Each
// branch is seen, and the satisfied-row draw both takes and leaves rows and
// reaches free rows, which give no value.  A seed records no escape.
TEST_CASE("gpu_fj: a grid climber's objective escapes follow escape 1 in cuOpt's order", "[gpu]") {
    constexpr std::uint64_t kSteps = 400;
    constexpr std::uint64_t kSeed = 3;
    constexpr std::int32_t kWeight = 4;
    std::int64_t minima = 0;
    std::int64_t breakthrough_taken = 0;  // escape 2 strictly beat escape 1
    std::int64_t breakthrough_lost = 0;   // escape 2 had a move, escape 1's was not worse
    std::int64_t satisfied_taken = 0;     // escape 3 ran and moved
    std::int64_t satisfied_declined = 0;  // escape 3 ran without a positive move
    SatRows rows;
    struct Case {
        const char* instance;
        bool dense;  // unpresolved, with a costed column over every row, and free rows
    };
    for (const auto& [instance, dense] :
         {Case{"bell5.mps", false}, Case{"lseu.mps", false}, Case{"gesa2.mps", false},
          Case{"bell5.mps", true}, Case{"dcmulti.mps", true}}) {
        INFO(instance << (dense ? " with a dense column" : ""));
        Highs highs;
        gpu_test::read(highs, instance);
        HighsLp lp;
        if (dense) {
            const auto nrow = static_cast<HighsInt>(highs.getLp().num_row_);
            std::vector<HighsInt> index(static_cast<std::size_t>(nrow));
            std::vector<double> value(static_cast<std::size_t>(nrow));
            for (HighsInt r = 0; r < nrow; ++r) {
                index[r] = r;
                value[r] = r % 2 == 0 ? 1.0 : -1.0;
            }
            REQUIRE(highs.addCol(1.0, 0.0, 50.0, nrow, index.data(), value.data()) ==
                    HighsStatus::kOk);
            const HighsInt dense_col = highs.getLp().num_col_ - 1;
            REQUIRE(highs.changeColIntegrality(dense_col, HighsVarType::kInteger) ==
                    HighsStatus::kOk);
            // Free rows, which the grid model keeps: a satisfied row with no
            // side to make tight.
            constexpr double kInf = std::numeric_limits<double>::infinity();
            for (int r = 0; r < 10; ++r) {
                const double one = 1.0;
                REQUIRE(highs.addRow(-kInf, kInf, 1, &dense_col, &one) == HighsStatus::kOk);
            }
            lp = highs.getLp();
        } else {
            REQUIRE(highs.presolve() == HighsStatus::kOk);
            lp = highs.getPresolvedLp();
        }
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        const auto model = build_model(d, feasibility());
        gpu_fj::GridModel::Arrays a;
        std::string error;
        REQUIRE(model->download(a, error));
        const std::vector<double> feasible = feasible_start(*model, d);
        for (const bool from_feasible : {true, false}) {
            INFO("feasible start " << from_feasible);
            GridClimber::Options o = feasibility();
            o.objective = true;
            o.objective_moves = true;
            o.tabu = true;
            auto climber = GridClimber::create(*model, o, error);
            INFO(error);
            REQUIRE(climber != nullptr);
            const std::vector<double> start = from_feasible ? feasible : gpu_test::bound_start(d);
            if (from_feasible) {
                climber->set_target_objective(static_cast<double>(objective_of(a, start).first));
            }
            REQUIRE(climber->seed(0, start, kSeed, false, error));
            GridClimber::Weights w;
            REQUIRE(climber->export_weights(0, w, error));
            w.objective = kWeight;
            REQUIRE(climber->import_weights(0, w, error));
            GridClimber::State st;
            REQUIRE(climber->read_state(0, st, error));
            // A seed leaves no escape recorded.
            for (std::size_t e = 0; e < st.escape_base.size(); ++e) {
                REQUIRE(st.escape_base[e] == kNoMove);
                REQUIRE(st.escape_bonus[e] == kNoMove);
            }
            REQUIRE(st.escape_taken == 0);
            GridClimber::Stats before;
            REQUIRE(climber->stats(0, before, error));
            for (std::uint64_t step = 0; step < kSteps && !before.finished; ++step) {
                INFO("step " << step);
                REQUIRE(climber->run(1, error));
                GridClimber::State now;
                REQUIRE(climber->read_state(0, now, error));
                GridClimber::Stats after;
                REQUIRE(climber->stats(0, after, error));
                if (after.minima > before.minima) {
                    ++minima;
                    GridClimber::State esc = st;
                    esc.weight_left = now.weight_left;
                    esc.weight_right = now.weight_right;
                    esc.objective_weight = now.objective_weight;
                    const Memory mem{st.tabu_up, st.tabu_down, st.last_small};
                    const bool first = now.escape_base[0] != kNoMove;
                    const bool breaks = std::isfinite(st.target) && st.objective > st.target;
                    const Escape second =
                        breaks ? escape_breakthrough(a, d, o, mem, kSeed, before.steps, esc)
                               : Escape{};
                    REQUIRE(now.escape_base[1] == second.score.base);
                    REQUIRE(now.escape_bonus[1] == second.score.bonus);
                    const bool beats =
                        second.col >= 0 && (second.score.base != now.escape_base[0]
                                                ? second.score.base > now.escape_base[0]
                                                : second.score.bonus > now.escape_bonus[0]);
                    REQUIRE((now.escape_taken == 2) == beats);
                    if (beats) {
                        ++breakthrough_taken;
                    } else if (second.col >= 0) {
                        ++breakthrough_lost;
                    }
                    const bool runs = !first && second.col < 0;
                    const Escape third =
                        runs ? escape_satisfied(a, d, o, mem, kSeed, before.steps, esc, rows)
                             : Escape{};
                    REQUIRE(now.escape_base[2] == third.score.base);
                    REQUIRE(now.escape_bonus[2] == third.score.bonus);
                    const bool moves = third.col >= 0 && third.score.base > 0;
                    REQUIRE((now.escape_taken == 3) == moves);
                    if (runs) {
                        ++(moves ? satisfied_taken : satisfied_declined);
                    }
                    const Escape& taken = now.escape_taken == 2 ? second : third;
                    if (now.escape_taken >= 2) {
                        REQUIRE(now.last_move == taken.col);
                        REQUIRE(now.x[taken.col] == taken.value);
                    }
                }
                st = std::move(now);
                before = after;
            }
        }
    }
    INFO("minima " << minima << ", breakthrough taken " << breakthrough_taken << ", lost "
                   << breakthrough_lost << ", satisfied taken " << satisfied_taken << ", declined "
                   << satisfied_declined << ", rows sampled " << rows.sampled << ", skipped "
                   << rows.skipped << ", free " << rows.free);
    REQUIRE(breakthrough_taken > 0);
    REQUIRE(breakthrough_lost > 0);
    REQUIRE(satisfied_taken > 0);
    REQUIRE(satisfied_declined > 0);
    REQUIRE(rows.sampled > 0);
    REQUIRE(rows.skipped > 0);
    REQUIRE(rows.free > 0);
}

// A launch replays the steps `run` takes, bit for bit (#320): the graph's
// steps, its budget halting it part way through the fourth replay, and the
// launch's queued replays leave every climber where `run` does, with the
// climbers due for their periodic recompute on different steps.  The launch
// goes before the `run` it is compared with, so that `run` also shows that
// polling left no error behind.
TEST_CASE("gpu_fj: a grid climber's launch takes the steps run takes, bit for bit", "[gpu]") {
    constexpr std::uint64_t kStagger = 30;
    // Instances whose climbers both step throughout, so both are due, on
    // different steps.
    std::int64_t both_unfinished = 0;
    for (const char* instance : gpu_test::kInstances) {
        INFO(instance);
        Highs highs;
        gpu_test::read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        GridClimber::Options options = feasibility(2);
        options.weight_smoothing_probability = 0.05;
        options.lhs_refresh_period = 70;
        const std::uint64_t n = (3 * static_cast<std::uint64_t>(options.steps_per_replay)) + 7;
        const auto model = build_model(d, options);
        std::string error;
        auto climber = GridClimber::create(*model, options, error);
        INFO(error);
        REQUIRE(climber != nullptr);
        std::vector<GridClimber::State> states(4);
        std::vector<GridClimber::Stats> stats(4);
        for (int pass = 0; pass < 2; ++pass) {
            INFO("pass " << pass);
            REQUIRE(climber->seed(0, gpu_test::interior_start(d), 99, false, error));
            REQUIRE(climber->seed(1, gpu_test::bound_start(d), 5, false, error));
            // Reseeded `kStagger` steps later, climber 1 is due for its
            // periodic recompute on other steps than climber 0 (#426).
            REQUIRE(climber->run(kStagger, error));
            REQUIRE(climber->seed(1, gpu_test::bound_start(d), 5, false, error));
            if (pass == 0) {
                REQUIRE(climber->launch(n, error));
                REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
            } else {
                REQUIRE(climber->run(n, error));
            }
            for (std::int32_t k = 0; k < 2; ++k) {
                const std::size_t at =
                    (2 * static_cast<std::size_t>(pass)) + static_cast<std::size_t>(k);
                REQUIRE(climber->read_state(k, states[at], error));
                REQUIRE(climber->stats(k, stats[at], error));
            }
        }
        for (std::size_t k = 0; k < 2; ++k) {
            INFO("climber " << k);
            require_same(states[k], states[2 + k]);
            require_same(stats[k], stats[2 + k]);
            if (!stats[k].finished) {
                REQUIRE(stats[k].steps == n + (k == 0 ? kStagger : 0));
            }
        }
        if (!stats[0].finished && !stats[1].finished) {
            ++both_unfinished;
        }
    }
    REQUIRE(both_unfinished > 0);
}

namespace {

// Adds three columns in every row, a binary, a general integer and a
// continuous one, each coefficient one of five values so that the MTM
// values repeat within a 32-cell slice and differ across it.
void add_dense_columns(Highs& highs) {
    const auto nrow = static_cast<std::int32_t>(highs.getLp().num_row_);
    std::vector<HighsInt> index(static_cast<std::size_t>(nrow));
    std::vector<double> value(static_cast<std::size_t>(nrow));
    for (std::int32_t r = 0; r < nrow; ++r) {
        index[r] = r;
        value[r] = (r % 2 == 0 ? 1.0 : -1.0) * (1.0 + (r % 5));
    }
    const std::array<std::pair<double, double>, 3> bounds = {
        {{0.0, 1.0}, {0.0, 50.0}, {-20.0, 20.0}}};
    for (const auto& [lo, hi] : bounds) {
        REQUIRE(highs.addCol(0.0, lo, hi, nrow, index.data(), value.data()) == HighsStatus::kOk);
    }
    const auto ncol = static_cast<HighsInt>(highs.getLp().num_col_);
    REQUIRE(highs.changeColIntegrality(ncol - 3, HighsVarType::kInteger) == HighsStatus::kOk);
    REQUIRE(highs.changeColIntegrality(ncol - 2, HighsVarType::kInteger) == HighsStatus::kOk);
}

// Whether some column of `d` has more than 32 times the median degree.
bool has_long_column(const gpu_fj::GridModelData& d) {
    std::vector<std::int32_t> degree(static_cast<std::size_t>(d.ncol));
    for (std::int32_t j = 0; j < d.ncol; ++j) {
        degree[j] = d.col_start[j + 1] - d.col_start[j];
    }
    const std::int32_t longest = *std::ranges::max_element(degree);
    std::ranges::nth_element(degree, degree.begin() + (d.ncol / 2));
    return longest > 32 * degree[d.ncol / 2];
}

}  // namespace

// The load-balanced refresh (#322) takes the block path's steps bit for bit:
// two climbers each way from the same seeds, the same state and counters
// after the seed, after each `run` chunk and after a launch whose budget
// halts it part way through a replay.  On the bundled instances, and on two
// with dense binary, integer and continuous columns added (more than 32
// times the median degree) and a row no point satisfies, so their climbers
// step throughout.
TEST_CASE("gpu_fj: a grid climber's load-balanced refresh takes the block path's steps", "[gpu]") {
    constexpr std::uint64_t kChunk = 150;
    constexpr int kChunks = 3;
    struct Case {
        const char* instance;
        bool dense;
    };
    std::vector<Case> cases;
    cases.reserve(gpu_test::kInstances.size() + 2);
    for (const char* instance : gpu_test::kInstances) {
        cases.push_back({instance, false});
    }
    cases.push_back({"p0548.mps", true});
    cases.push_back({"gesa2.mps", true});
    for (const Case& c : cases) {
        INFO(c.instance << (c.dense ? " with dense columns" : ""));
        Highs highs;
        gpu_test::read(highs, c.instance);
        if (c.dense) {
            add_dense_columns(highs);
            add_unsatisfiable_row(highs);
        }
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel host(s.problem);
        const gpu_fj::GridModelData d = host.data();
        if (c.dense) {
            REQUIRE(has_long_column(d));
        }
        GridClimber::Options options = c.dense ? never_finishing() : feasibility();
        options.climbers = 2;
        options.weight_smoothing_probability = 0.05;
        options.lhs_refresh_period = 70;
        const auto model = build_model(d, options);
        std::int32_t max_degree = 0;
        for (std::int32_t j = 0; j < d.ncol; ++j) {
            max_degree = std::max(max_degree, d.col_start[j + 1] - d.col_start[j]);
        }
        CHECK(model->max_degree() == max_degree);
        std::string error;
        auto block = GridClimber::create(*model, options, error);
        INFO(error);
        REQUIRE(block != nullptr);
        options.load_balance = true;
        // These models are far below the threshold, which would take the
        // block path again.
        options.load_balance_min_degree = 0;
        auto balanced = GridClimber::create(*model, options, error);
        INFO(error);
        REQUIRE(balanced != nullptr);
        const auto compare = [&] {
            for (std::int32_t k = 0; k < 2; ++k) {
                INFO("climber " << k);
                GridClimber::State a;
                GridClimber::State b;
                GridClimber::Stats sa;
                GridClimber::Stats sb;
                REQUIRE(block->read_state(k, a, error));
                REQUIRE(balanced->read_state(k, b, error));
                REQUIRE(block->stats(k, sa, error));
                REQUIRE(balanced->stats(k, sb, error));
                require_same(a, b);
                require_same(sa, sb);
            }
        };
        for (GridClimber* climber : {block.get(), balanced.get()}) {
            REQUIRE(climber->seed(0, gpu_test::interior_start(d), 99, false, error));
            REQUIRE(climber->seed(1, gpu_test::bound_start(d), 5, false, error));
        }
        compare();
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            INFO("chunk " << chunk);
            REQUIRE(block->run(kChunk, error));
            REQUIRE(balanced->run(kChunk, error));
            compare();
        }
        // An import rescores a seeded climber: climber 1's weights, the
        // left weights doubled, into climber 0 of each.
        GridClimber::Weights w;
        REQUIRE(block->export_weights(1, w, error));
        for (std::int32_t& v : w.left) {
            v *= 2;
        }
        for (GridClimber* climber : {block.get(), balanced.get()}) {
            REQUIRE(climber->import_weights(0, w, error));
        }
        compare();
        const std::uint64_t n = (3 * static_cast<std::uint64_t>(options.steps_per_replay)) + 7;
        for (GridClimber* climber : {block.get(), balanced.get()}) {
            REQUIRE(climber->launch(n, error));
            REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
        }
        compare();
        if (c.dense) {
            REQUIRE(steps_of(*balanced, 0) == (kChunks * kChunk) + n);
        }
    }
}

// On a climber that never finishes, a launch takes exactly its budget, a
// stop ends a launch of no practical budget within the two replays in
// flight (the next case shows the device's part), and every later launch
// is a no-op; `run` ignores the stop.
// Everything but `poll` is refused while a launch runs.
TEST_CASE("gpu_fj: a grid climber's launch takes its budget and ends on a stop", "[gpu]") {
    Highs highs;
    gpu_test::read(highs, "gesa2.mps");
    add_unsatisfiable_row(highs);
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    const GridClimber::Options options = never_finishing();
    const auto per = static_cast<std::uint64_t>(options.steps_per_replay);
    const auto model = build_model(d, options);
    gpu_fj::GridModel::Arrays a;
    std::string error;
    REQUIRE(model->download(a, error));
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    REQUIRE(climber->seed(0, gpu_test::interior_start(d), 3, false, error));

    REQUIRE(climber->launch(0, error));
    REQUIRE(climber->poll(error) == GridClimber::Poll::kDone);
    REQUIRE(steps_of(*climber, 0) == 0);

    REQUIRE(climber->launch(per + 7, error));
    // Refused until `poll` reports the launch done, which it has not yet.
    REQUIRE_FALSE(climber->launch(1, error));
    REQUIRE(error == "grid climber: launch: not while a launch runs");
    REQUIRE_FALSE(climber->run(1, error));
    REQUIRE(error == "grid climber: run: not while a launch runs");
    REQUIRE_FALSE(climber->seed(0, gpu_test::bound_start(d), 4, false, error));
    REQUIRE(error == "grid climber: seed: not while a launch runs");
    GridClimber::Stats stats;
    REQUIRE_FALSE(climber->stats(0, stats, error));
    REQUIRE(error == "grid climber: stats: not while a launch runs");
    std::vector<double> best;
    REQUIRE_FALSE(climber->read_best(0, best, error));
    GridClimber::State st;
    REQUIRE_FALSE(climber->read_state(0, st, error));
    REQUIRE(error == "grid climber: read_state: not while a launch runs");
    GridClimber::Weights w;
    REQUIRE_FALSE(climber->export_weights(0, w, error));
    REQUIRE(error == "grid climber: export_weights: not while a launch runs");
    w.left.assign(static_cast<std::size_t>(d.nrow), 1);
    w.right = w.left;
    REQUIRE_FALSE(climber->import_weights(0, w, error));
    REQUIRE(error == "grid climber: import_weights: not while a launch runs");
    REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
    REQUIRE(climber->poll(error) == GridClimber::Poll::kDone);
    REQUIRE(climber->stats(0, stats, error));
    REQUIRE(stats.steps == per + 7);
    REQUIRE_FALSE(stats.finished);

    REQUIRE(climber->launch(2 * per, error));
    REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
    const std::uint64_t before = steps_of(*climber, 0);
    REQUIRE(before == (3 * per) + 7);

    // At most the two replays a launch keeps in flight run before the stop,
    // since no `poll` enqueues more in between: one-sided, no clock.
    REQUIRE(climber->launch(std::numeric_limits<std::uint64_t>::max(), error));
    climber->request_stop();
    REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
    const std::uint64_t stopped = steps_of(*climber, 0);
    REQUIRE(stopped <= before + (2 * per));

    REQUIRE(climber->launch(10, error));
    REQUIRE(climber->poll(error) == GridClimber::Poll::kDone);
    REQUIRE(steps_of(*climber, 0) == stopped);

    REQUIRE(climber->run(5, error));
    REQUIRE(steps_of(*climber, 0) == stopped + 5);
    REQUIRE(climber->read_state(0, st, error));
    Seen seen;
    require_state(seen, a, d, st, st.weight_left, st.weight_right, false);
}

// The device reads the stop: a stop the host alone saw would let both
// replays `launch` enqueued run in full, exactly 2 S steps on a climber
// that never finishes.  With S large (a replay takes about 0.1 s on
// gesa2), a stop requested as `launch` returns halts the device part way:
// the bound is one-sided, as only a stall of the host thread for the
// replays' whole length could push the count up to it.  That residual
// race needs no clock to take out but a test hook into the stream, so it
// rests on the `[gpu]` cases' serial registration (`RUN_SERIAL`).
TEST_CASE("gpu_fj: a grid climber's stop halts the device part way through a replay", "[gpu]") {
    Highs highs;
    gpu_test::read(highs, "gesa2.mps");
    add_unsatisfiable_row(highs);
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    GridClimber::Options options = never_finishing();
    options.steps_per_replay = 2000;
    const auto per = static_cast<std::uint64_t>(options.steps_per_replay);
    const auto model = build_model(d, options);
    std::string error;
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    REQUIRE(climber->seed(0, gpu_test::interior_start(d), 3, false, error));
    REQUIRE(climber->launch(std::numeric_limits<std::uint64_t>::max(), error));
    climber->request_stop();
    REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
    const std::uint64_t stopped = steps_of(*climber, 0);
    INFO("steps " << stopped);
    REQUIRE(stopped < 2 * per);
}

namespace {

// A model past every grid the step caps at `kRefreshBlocks` (1024) blocks
// of 256 threads: more columns than those threads, for the periodic
// refresh, more rows than their warps, for the periodic recompute, and
// more nonzeros than either.  Row r covers every column j with
// j % kWideRows == r, and one more row no binary satisfies keeps a climber
// unfinished.
constexpr std::int32_t kWideRows = 9000;
constexpr std::int32_t kWideCols = 30 * kWideRows;
static_assert(kWideCols > 1024 * 256 && kWideRows > 1024 * (256 / 32));

HighsLp wide_lp() {
    HighsLp lp;
    lp.num_col_ = kWideCols;
    lp.num_row_ = kWideRows + 1;
    lp.col_cost_.assign(kWideCols, 1.0);
    lp.col_lower_.assign(kWideCols, 0.0);
    lp.col_upper_.assign(kWideCols, 1.0);
    lp.integrality_.assign(kWideCols, HighsVarType::kInteger);
    lp.row_lower_.assign(kWideRows, 1.0);
    lp.row_lower_.push_back(2.0);
    lp.row_upper_.assign(kWideRows + 1, kHighsInf);
    HighsSparseMatrix& m = lp.a_matrix_;
    m.format_ = MatrixFormat::kColwise;
    m.num_col_ = kWideCols;
    m.num_row_ = kWideRows + 1;
    // An empty matrix's `start_` holds its one 0.
    m.start_.clear();
    for (std::int32_t j = 0; j < kWideCols; ++j) {
        m.start_.push_back(static_cast<HighsInt>(m.index_.size()));
        m.index_.push_back(j % kWideRows);
        m.value_.push_back(1.0);
        if (j == 0) {
            m.index_.push_back(kWideRows);
            m.value_.push_back(1.0);
        }
    }
    m.start_.push_back(static_cast<HighsInt>(m.index_.size()));
    return lp;
}

}  // namespace

// The wide model's launch takes its whole budget; the step that ends it is a
// periodic recompute, after which every candidate must match.  On 0/1
// coefficients the incremental LHS is exact, so this checks the capped
// periodic refresh and the step count; a row the capped recompute skipped
// would not show.
TEST_CASE("gpu_fj: a grid climber's launch steps a model past its capped grids", "[gpu]") {
    const HighsLp lp = wide_lp();
    Highs highs;
    REQUIRE(highs.setOptionValue("output_flag", false) == HighsStatus::kOk);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    REQUIRE(d.nnz > std::int64_t{1024} * 256);
    GridClimber::Options options = never_finishing();
    options.lhs_refresh_period = 25;
    const std::uint64_t n = (2 * static_cast<std::uint64_t>(options.steps_per_replay)) + 25;
    REQUIRE(n % static_cast<std::uint64_t>(options.lhs_refresh_period) == 0);
    const auto model = build_model(d, options);
    gpu_fj::GridModel::Arrays a;
    std::string error;
    REQUIRE(model->download(a, error));
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    REQUIRE(climber->seed(0, gpu_test::bound_start(d), 11, false, error));
    REQUIRE(climber->launch(n, error));
    REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
    GridClimber::Stats stats;
    REQUIRE(climber->stats(0, stats, error));
    REQUIRE(stats.steps == n);
    REQUIRE_FALSE(stats.finished);
    GridClimber::State st;
    REQUIRE(climber->read_state(0, st, error));
    Seen seen;
    require_state(seen, a, d, st, st.weight_left, st.weight_right, true);
}

// The selection's ranks past one tile of a block's share (#425): the wide
// model's columns take more than 64 x 256 of the bitmap's lanes, so each
// block's share is many tiles.  Every column is admissible at the start and
// the count falls as the rows are met, so the random picks and the scan's
// short window (the larger column wins its ties) name the admissible column
// at a drawn rank: a wrong rank moves another column.
TEST_CASE("gpu_fj: a grid climber ranks a wide model's admissible columns", "[gpu]") {
    Highs highs;
    REQUIRE(highs.setOptionValue("output_flag", false) == HighsStatus::kOk);
    REQUIRE(highs.passModel(wide_lp()) == HighsStatus::kOk);
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    GridClimber::Options options = never_finishing();
    options.max_scanned_candidates = 1000;
    options.random_pick_probability = 0.5;
    const auto model = build_model(d, options);
    gpu_fj::GridModel::Arrays a;
    std::string error;
    REQUIRE(model->download(a, error));
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    constexpr std::uint64_t kSeed = 17;
    REQUIRE(climber->seed(0, gpu_test::bound_start(d), kSeed, false, error));
    GridClimber::State st;
    REQUIRE(climber->read_state(0, st, error));
    Memory mem;
    mem.up.assign(static_cast<std::size_t>(d.ncol), gpu_fj::kGridNever);
    mem.down = mem.up;
    Moves moves;
    for (std::uint64_t step = 0; step < 24; ++step) {
        INFO("step " << step);
        bool sampled = false;
        std::int32_t admissible = 0;
        const std::int32_t j =
            expected_move(moves, options, a, mem, st, kSeed, 0, step, sampled, admissible);
        REQUIRE(j >= 0);
        REQUIRE(climber->run(1, error));
        REQUIRE(climber->read_state(0, st, error));
        REQUIRE(st.last_move == j);
    }
    REQUIRE(moves.random > 0);
    REQUIRE(moves.argmax > 0);
}

// A climber's weights (#320): a `seed` with `keep_weights` keeps what its
// run left, one without resets them; the export gives each row's larger
// weight on both sides; an import sets them, rescoring a seeded climber's
// candidates, and an unseeded climber's next `seed` keeps them.
TEST_CASE("gpu_fj: a grid climber's weights persist, export and import", "[gpu]") {
    Highs highs;
    gpu_test::read(highs, "gesa2.mps");
    add_unsatisfiable_row(highs);
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    GridClimber::Options options = never_finishing();
    options.climbers = 2;
    const auto model = build_model(d, options);
    gpu_fj::GridModel::Arrays a;
    std::string error;
    REQUIRE(model->download(a, error));
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    const auto nrow = static_cast<std::size_t>(d.nrow);
    const std::vector<std::int32_t> reset(nrow, options.initial_weight);
    GridClimber::Weights w;
    REQUIRE_FALSE(climber->export_weights(1, w, error));
    REQUIRE(error.starts_with("grid climber: export_weights takes a climber with weights"));

    const std::vector<double> start = gpu_test::interior_start(d);
    REQUIRE(climber->seed(0, start, 3, false, error));
    REQUIRE(climber->seed(1, start, 4, false, error));
    REQUIRE(climber->launch(1000, error));
    REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
    GridClimber::Stats stats;
    REQUIRE(climber->stats(0, stats, error));
    REQUIRE(stats.minima > 0);
    GridClimber::State ran;
    REQUIRE(climber->read_state(0, ran, error));
    REQUIRE((ran.weight_left != reset || ran.weight_right != reset));

    REQUIRE(climber->export_weights(0, w, error));
    REQUIRE(w.objective == 0);
    REQUIRE(w.left.size() == nrow);
    REQUIRE(w.right == w.left);
    for (std::size_t r = 0; r < nrow; ++r) {
        REQUIRE(w.left[r] == std::max(ran.weight_left[r], ran.weight_right[r]));
    }

    Seen seen;
    GridClimber::State st;
    REQUIRE(climber->seed(0, gpu_test::bound_start(d), 5, true, error));
    REQUIRE(climber->read_state(0, st, error));
    require_state(seen, a, d, st, ran.weight_left, ran.weight_right, true);
    REQUIRE(climber->seed(0, gpu_test::bound_start(d), 5, false, error));
    REQUIRE(climber->read_state(0, st, error));
    require_state(seen, a, d, st, reset, reset, true);

    // Into a seeded climber: its candidates are scored with the import.
    REQUIRE(climber->import_weights(0, w, error));
    REQUIRE(climber->read_state(0, st, error));
    require_state(seen, a, d, st, w.left, w.right, true);

    // Into an unseeded one (a fresh climber's 1): kept by the next seed.
    auto fresh = GridClimber::create(*model, options, error);
    REQUIRE(fresh != nullptr);
    REQUIRE(fresh->import_weights(1, w, error));
    GridClimber::Weights out;
    REQUIRE(fresh->export_weights(1, out, error));
    REQUIRE(out.left == w.left);
    REQUIRE_FALSE(fresh->read_state(1, st, error));
    REQUIRE(fresh->seed(1, start, 6, true, error));
    REQUIRE(fresh->read_state(1, st, error));
    require_state(seen, a, d, st, w.left, w.right, true);

    GridClimber::Weights bad = w;
    bad.left.push_back(1);
    REQUIRE_FALSE(climber->import_weights(0, bad, error));
    REQUIRE(error.starts_with("grid climber: import_weights takes"));
    bad = w;
    bad.right[0] = -1;
    REQUIRE_FALSE(climber->import_weights(0, bad, error));
    REQUIRE(error.starts_with("grid climber: import_weights takes"));
    bad = w;
    bad.objective = -1;
    REQUIRE_FALSE(climber->import_weights(0, bad, error));
    REQUIRE(error.starts_with("grid climber: import_weights takes"));
    bad.objective = 1;
    REQUIRE_FALSE(climber->import_weights(0, bad, error));
    REQUIRE(error == "grid climber: an objective weight needs the objective mode");
    REQUIRE_FALSE(climber->import_weights(2, w, error));
    // A refused import changes nothing.
    REQUIRE(climber->read_state(0, st, error));
    require_state(seen, a, d, st, w.left, w.right, true);
}

// The long-lived race's epoch (#317's ruling 7, #340): one model upload and
// one climber, then as many seeds, launches and reads as the solve takes,
// with no device or pinned allocation after the first round.  The first
// round is outside the count, so a buffer a call sizes lazily is allowed
// once, as the race's first launch would take it.
TEST_CASE("gpu_fj: a grid climber's reseeds, launches and reads allocate nothing", "[gpu]") {
    Highs highs;
    gpu_test::read(highs, "gesa2.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    const GridClimber::Options options = feasibility(2);
    const std::uint64_t builds = gpu_fj::grid_model_builds();
    const auto model = build_model(d, options);
    REQUIRE(gpu_fj::grid_model_builds() == builds + 1);
    std::string error;
    auto climber = GridClimber::create(*model, options, error);
    INFO(error);
    REQUIRE(climber != nullptr);

    const std::vector<double> start = gpu_test::interior_start(d);
    std::vector<double> best;
    GridClimber::Stats stats;
    std::uint64_t seed = 1;
    std::uint64_t allocations = 0;
    for (int round = 0; round < 50; ++round) {
        for (std::int32_t k = 0; k < options.climbers; ++k) {
            REQUIRE(climber->seed(k, start, seed++, round > 0, error));
        }
        climber->set_target_objective(std::numeric_limits<double>::infinity());
        REQUIRE(climber->launch(4 * static_cast<std::uint64_t>(options.steps_per_replay), error));
        REQUIRE(finish(*climber, error) == GridClimber::Poll::kDone);
        for (std::int32_t k = 0; k < options.climbers; ++k) {
            REQUIRE(climber->stats(k, stats, error));
            REQUIRE(climber->read_best(k, best, error));
        }
        if (round == 0) {
            allocations = gpu_fj::device_allocations();
        }
    }
    REQUIRE(gpu_fj::device_allocations() == allocations);
    REQUIRE(gpu_fj::grid_model_builds() == builds + 1);
}

#endif  // MIP_HEURISTICS_HAS_GPU_FJ
