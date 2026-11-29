// The grid climber's state (#393): after a `seed`, each climber's LHS,
// violated set and every candidate must match a recomputation on the host.
// Compiled only in a `MIP_HEURISTICS_CUDA` tree; the cases fail, never
// skip, on a machine with no usable device.

#ifdef MIP_HEURISTICS_HAS_GPU_FJ

#include "core_test_support.h"
#include "gpu/grid_climber.h"
#include "gpu/grid_model.h"
#include "gpu/host_model.h"
#include "gpu_test_support.h"
#include "Highs.h"

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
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
    double delta = 0.0;
    Score score{kNoMove, kNoMove};
};

// Column `j`'s best candidate from the device's own LHS, weights and
// violated bits, with the device's arithmetic spelled the same way.
Candidate best_candidate(const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                         const GridClimber::State& st, std::int32_t j) {
    const double x = st.x[j];
    const double tol = d.violation_tol;
    Candidate best;
    double best_value = x;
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
            (s.base == b.base && s.bonus == b.bonus && v < best_value)) {
            best = {delta, s};
            best_value = v;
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

// Checks climber state `st`, seeded at `start`, against the host: the LHS
// within a relative tolerance of a long-double sum; the violated set, the
// candidates and the weights exactly, from the device's own LHS.  Counts
// what it saw, so a caller can tell the check was not vacuous.
struct Seen {
    std::int64_t violated = 0;  // violated rows
    std::int64_t flips = 0;     // columns whose best move is a binary flip
    std::int64_t mtm = 0;       // columns whose best move is an MTM value
};

void require_seeded(Seen& seen, const gpu_fj::GridModel::Arrays& a, const gpu_fj::GridModelData& d,
                    const GridClimber::State& st, const std::vector<double>& start,
                    std::int32_t weight) {
    REQUIRE(st.x == start);
    for (std::int32_t r = 0; r < d.nrow; ++r) {
        long double sum = 0.0L;
        long double scale = 1.0L;
        for (std::int32_t p = a.row_start[r]; p < a.row_start[r + 1]; ++p) {
            const long double term =
                static_cast<long double>(a.row_value[p]) * start[a.row_index[p]];
            sum += term;
            scale += std::fabs(term);
        }
        const long double got = static_cast<long double>(st.lhs[r]) - st.lhs_comp[r];
        INFO("row " << r);
        REQUIRE(std::fabs(got - sum) <= 1e-12L * scale);
    }
    std::vector<std::int32_t> violated;
    for (std::int32_t r = 0; r < d.nrow; ++r) {
        const double lhs = st.lhs[r];
        const bool v =
            lhs > a.row_upper[r] + d.violation_tol || lhs < a.row_lower[r] - d.violation_tol;
        INFO("row " << r);
        REQUIRE(st.violated_bit[r] == (v ? 1 : 0));
        REQUIRE(st.violated_pos[r] == (v ? static_cast<std::int32_t>(violated.size()) : -1));
        if (v) {
            violated.push_back(r);
        }
        REQUIRE(st.weight_left[r] == weight);
        REQUIRE(st.weight_right[r] == weight);
    }
    REQUIRE(st.violated == violated);
    seen.violated += static_cast<std::int64_t>(violated.size());
    for (std::int32_t j = 0; j < d.ncol; ++j) {
        INFO("column " << j);
        const Candidate want = best_candidate(a, d, st, j);
        REQUIRE(st.refresh[j] == 0);
        REQUIRE(st.cand_base[j] == want.score.base);
        REQUIRE(st.cand_bonus[j] == want.score.bonus);
        REQUIRE(st.cand_delta[j] == want.delta);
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

std::unique_ptr<gpu_fj::GridModel> build_model(const gpu_fj::GridModelData& d,
                                               const GridClimber::Options& options) {
    std::string error;
    auto model = gpu_fj::GridModel::build(d, options, error);
    INFO(error);
    REQUIRE(model != nullptr);
    return model;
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
                require_seeded(seen, a, d, st, start, options.initial_weight);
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

    auto climber = GridClimber::create(*model, feasibility(), error);
    REQUIRE(climber != nullptr);
    const std::vector<double> start = gpu_test::bound_start(d);
    REQUIRE_FALSE(climber->seed(1, start, 0, false, error));
    REQUIRE_FALSE(climber->seed(0, std::vector<double>(start.size() + 1), 0, false, error));
    GridClimber::State st;
    REQUIRE_FALSE(climber->read_state(-1, st, error));
    REQUIRE_FALSE(climber->launch(1, error));
    REQUIRE(error == gpu_fj::kGridNotYet);
}

#endif  // MIP_HEURISTICS_HAS_GPU_FJ
