// The grid climber's state (#393, #394): after a `seed` and after each
// step, each climber's LHS, violated set and every candidate must match a
// recomputation on the host, and each step's move a host replay of its
// selection.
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
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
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

// Column `j`'s best candidate from the device's own LHS, weights and
// violated bits, with the device's arithmetic spelled the same way.
Candidate best_candidate(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                         const GridClimber::State& st, std::int32_t j) {
    const double x = st.x[j];
    const double tol = d.violation_tol;
    Candidate best{x};
    const auto consider = [&](double v) {
        if (v == x) {
            return;
        }
        const double delta = v - x;
        Score s;
        for (std::int32_t p = a.col_start[j]; p < a.col_start[j + 1]; ++p) {
            const std::int32_t r = a.col_row[p];
            const double old_lhs = st.lhs[r];
            const double new_lhs = std::fma(a.col_value[p], delta, old_lhs);
            if (std::isfinite(a.cell_upper[p])) {
                add_side(s, old_lhs - a.cell_upper[p], new_lhs - a.cell_upper[p],
                         st.weight_right[r], tol);
            }
            if (std::isfinite(a.cell_lower[p])) {
                add_side(s, a.cell_lower[p] - old_lhs, a.cell_lower[p] - new_lhs, st.weight_left[r],
                         tol);
            }
        }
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
        const double lhs = st.lhs[r];
        const double target = lhs > a.cell_upper[p] + tol ? a.cell_upper[p] : a.cell_lower[p];
        double v = std::fma(target - lhs, a.cell_inverse[p], x);
        if (a.col_is_int[j] != 0) {
            v = (target - lhs) * a.cell_inverse[p] > 0.0 ? std::ceil(v - d.equality_tol)
                                                         : std::floor(v + d.equality_tol);
        }
        consider(std::fmin(std::fmax(v, a.col_lower[j]), a.col_upper[j]));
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
// within a relative tolerance of a long-double sum; the violated set, the
// candidates and the weights exactly, from the device's own LHS.
// `ordered`: the violated list is in row order, as a full recompute leaves
// it; else it need only hold the violated rows once each, at their
// positions.
void require_state(Seen& seen, const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                   const GridClimber::State& st, std::int32_t weight, bool ordered) {
    for (std::int32_t r = 0; r < d.nrow; ++r) {
        long double sum = 0.0L;
        long double scale = 1.0L;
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
        REQUIRE(st.weight_left[r] == weight);
        REQUIRE(st.weight_right[r] == weight);
    }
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
};

// The column climber `climber` moves at step `step` from state `st` (-1 for
// none): the design note's selection (4.6) replayed from the same draws,
// written independently of the kernels.
std::int32_t expected_move(Moves& seen, const GridClimber::Options& o, const GridClimber::State& st,
                           std::uint64_t seed, std::int32_t climber, std::uint64_t step) {
    using gpu_fj::GridDraw;
    std::vector<std::int32_t> admissible;
    for (std::size_t j = 0; j < st.cand_base.size(); ++j) {
        if (st.cand_base[j] > 0) {
            admissible.push_back(static_cast<std::int32_t>(j));
        }
    }
    const auto a = static_cast<std::int32_t>(admissible.size());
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
        const auto score = [&](std::int32_t c) {
            return std::pair{st.cand_base[c], st.cand_bonus[c]};
        };
        if (best < 0 || score(j) > score(best)) {
            best = j;
            tied = 1;
        } else if (score(j) == score(best)) {
            ++tied;
            best = std::max(best, j);
        }
    }
    ++seen.argmax;
    if (tied > 1) {
        ++seen.ties;
    }
    return best;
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
                require_state(seen, a, d, st, options.initial_weight, true);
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
    Seen seen;
    Moves moves;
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
            for (std::int32_t k = 0; k < 2; ++k) {
                REQUIRE(climber->seed(k, starts[k], seeds[k], false, error));
                REQUIRE(climber->read_state(k, before[k], error));
            }
            for (std::uint64_t step = 0; step < kSteps; ++step) {
                INFO("step " << step);
                std::vector<std::int32_t> want(2);
                for (std::int32_t k = 0; k < 2; ++k) {
                    want[k] = expected_move(moves, options, before[k], seeds[k], k, step);
                }
                REQUIRE(climber->run(1, error));
                for (std::int32_t k = 0; k < 2; ++k) {
                    INFO("climber " << k);
                    GridClimber::State st;
                    REQUIRE(climber->read_state(k, st, error));
                    REQUIRE(st.last_move == want[k]);
                    // The moved column takes its candidate's value exactly.
                    std::vector<double> x = before[k].x;
                    if (const std::int32_t j = want[k]; j >= 0) {
                        x[j] = before[k].cand_value[j];
                    }
                    REQUIRE(st.x == x);
                    const bool recomputed =
                        (step + 1) % static_cast<std::uint64_t>(options.lhs_refresh_period) == 0;
                    require_state(seen, a, d, st, options.initial_weight, recomputed);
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
}

TEST_CASE("gpu_fj: a grid climber is refused when misused or when it does not fit", "[gpu]") {
    Highs highs;
    gpu_test::read(highs, "gesa2.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::GridHostModel host(s.problem);
    const gpu_fj::GridModelData d = host.data();
    const auto model = build_model(d, feasibility());
    std::string error;

    GridClimber::Options objective = feasibility();
    objective.objective = true;
    REQUIRE(GridClimber::create(*model, objective, error) == nullptr);
    REQUIRE(error == gpu_fj::kGridNoObjective);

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
    };
    for (std::size_t i = 0; i < bad.size(); ++i) {
        INFO("bad option " << i);
        GridClimber::Options options = feasibility();
        bad[i](options);
        error.clear();
        REQUIRE(GridClimber::create(*model, options, error) == nullptr);
        REQUIRE(error.starts_with("grid climber: lhs_refresh_period"));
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
    REQUIRE_FALSE(climber->launch(1, error));
    REQUIRE(error == gpu_fj::kGridNotYet);
}

#endif  // MIP_HEURISTICS_HAS_GPU_FJ
