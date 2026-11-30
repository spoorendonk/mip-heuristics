// The GPU feasibility jump's model (#261) and its climbers' initial state
// (#262).  The host half runs in every tree: `HostModel` must hand the
// device the constraints and bounds `FjWorker` hands upstream FJ.  The
// `[gpu]` cases, compiled only in a `MIP_HEURISTICS_CUDA` tree, compare a
// climber's state after `init` with upstream FJ's, recomputed on the host;
// they fail, never skip, on a machine with no usable device.

#include "core_test_support.h"
#include "gpu/grid_climber.h"
#include "gpu/host_model.h"
#include "gpu_test_support.h"
#include "Highs.h"
#include "test_paths.h"

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
#include "fj_personas.h"
#include "fj_race.h"
#include "fj_worker.h"
#include "gpu/climber.h"
#include "gpu/device_model.h"
#include "gpu/grid_model.h"
#include "parallel/HighsParallel.h"
#include "parallel/HighsTaskExecutor.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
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

TEST_CASE("gpu_fj: the host model expands rows as FjWorker does", "[gpu_fj]") {
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const ProblemView& p = s.problem;
        const gpu_fj::HostModel host(p);
        const gpu_fj::GpuFjModel m = host.pod();
        REQUIRE(host.legal_bounds());
        REQUIRE(m.ncol == p.ncol);
        REQUIRE(m.nrow == p.nrow);
        REQUIRE(std::cmp_equal(m.nnz, p.nnz));

        // Every finite bound of a nonempty row is one constraint, `>=`
        // before `<=`, in row order.
        REQUIRE(m.equality_tol == p.epsilon);
        REQUIRE(m.violation_tol == p.feastol);
        std::int32_t con = 0;
        for (HighsInt row = 0; row < p.nrow; ++row) {
            REQUIRE(m.row_con_start[row] == con);
            const bool empty = (*p.ar_start)[row + 1] == (*p.ar_start)[row];
            const double lower = empty ? -kHighsInf : (*p.row_lower)[row];
            const double upper = empty ? kHighsInf : (*p.row_upper)[row];
            if (std::isfinite(lower)) {
                REQUIRE(con < m.ncon);
                REQUIRE(m.con_row[con] == row);
                REQUIRE(m.con_sense[con] == gpu_fj::ConSense::kGte);
                REQUIRE(m.con_rhs[con] == lower);
                ++con;
            }
            if (std::isfinite(upper)) {
                REQUIRE(con < m.ncon);
                REQUIRE(m.con_row[con] == row);
                REQUIRE(m.con_sense[con] == gpu_fj::ConSense::kLte);
                REQUIRE(m.con_rhs[con] == upper);
                ++con;
            }
        }
        REQUIRE(con == m.ncon);
        REQUIRE(m.row_con_start[p.nrow] == con);

        for (HighsInt col = 0; col < p.ncol; ++col) {
            const bool is_int = (*p.integrality)[col] != HighsVarType::kContinuous;
            REQUIRE(m.col_is_int[col] == (is_int ? 1 : 0));
            if (is_int) {
                REQUIRE(m.col_lower[col] == std::ceil((*p.col_lower)[col] - p.feastol));
                REQUIRE(m.col_upper[col] == std::floor((*p.col_upper)[col] + p.feastol));
            } else {
                REQUIRE(m.col_lower[col] == (*p.col_lower)[col]);
                REQUIRE(m.col_upper[col] == (*p.col_upper)[col]);
            }
        }
    }
}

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
    const gpu_fj::HostModel host(p);
    REQUIRE_FALSE(host.legal_bounds());
}

namespace {

// A one-column-per-entry model: `cols` columns with the given bounds,
// costs and integrality, and `rows` given column-wise as one coefficient
// per (row, column) pair, `0` for none.
HighsLp tiny_lp(const std::vector<double>& col_lower, const std::vector<double>& col_upper,
                const std::vector<double>& cost, const std::vector<double>& row_lower,
                const std::vector<double>& row_upper,
                const std::vector<std::vector<double>>& coeff_by_col, bool integer) {
    HighsLp lp;
    lp.num_col_ = static_cast<HighsInt>(col_lower.size());
    lp.num_row_ = static_cast<HighsInt>(row_lower.size());
    lp.col_lower_ = col_lower;
    lp.col_upper_ = col_upper;
    lp.col_cost_ = cost;
    lp.row_lower_ = row_lower;
    lp.row_upper_ = row_upper;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_.assign(1, 0);
    for (const std::vector<double>& col : coeff_by_col) {
        for (size_t row = 0; row < col.size(); ++row) {
            if (col[row] != 0.0) {
                lp.a_matrix_.index_.push_back(static_cast<HighsInt>(row));
                lp.a_matrix_.value_.push_back(col[row]);
            }
        }
        lp.a_matrix_.start_.push_back(static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }
    lp.integrality_.assign(col_lower.size(),
                           integer ? HighsVarType::kInteger : HighsVarType::kContinuous);
    return lp;
}

}  // namespace

TEST_CASE("gpu_fj: an empty row gives no constraint, as upstream stores none", "[gpu_fj]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    // Row 0 holds x; row 1 is empty, ranged (`make_problem` refuses an
    // empty row its zero activity violates).
    const HighsLp lp = tiny_lp({0.0}, {10.0}, {1.0}, {1.0, -1.0}, {5.0, 2.0}, {{1.0, 0.0}}, true);
    const Setup s(lp, highs.getOptions().log_options);
    const gpu_fj::HostModel host(s.problem);
    const gpu_fj::GpuFjModel m = host.pod();
    REQUIRE(m.ncon == 2);
    REQUIRE(m.con_row[0] == 0);
    REQUIRE(m.con_row[1] == 0);
    REQUIRE(m.row_con_start[1] == 2);
    REQUIRE(m.row_con_start[2] == 2);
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
// takes the columns as FJ does; its binary columns are the integer ones on
// `[0, 1]`, listed apart from the rest.
TEST_CASE("gpu_fj: the grid host model keeps rows whole and lists binaries", "[gpu_fj]") {
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::GridHostModel grid(s.problem);
        const gpu_fj::HostModel fj(s.problem);
        REQUIRE(grid.legal_bounds() == fj.legal_bounds());
        const gpu_fj::GridModelData d = grid.data();
        const gpu_fj::GpuFjModel m = fj.pod();
        REQUIRE(d.ncol == s.problem.ncol);
        REQUIRE(d.nrow == s.problem.nrow);
        REQUIRE(std::cmp_equal(d.nnz, s.problem.nnz));
        REQUIRE(d.row_lower == s.problem.row_lower->data());
        REQUIRE(d.row_upper == s.problem.row_upper->data());
        REQUIRE(d.row_start == m.row_start);
        REQUIRE(d.col_start == m.col_start);
        std::vector<std::int32_t> bin;
        std::vector<std::int32_t> nonbin;
        for (std::int32_t j = 0; j < d.ncol; ++j) {
            REQUIRE(d.col_lower[j] == m.col_lower[j]);
            REQUIRE(d.col_upper[j] == m.col_upper[j]);
            REQUIRE(d.col_is_int[j] == m.col_is_int[j]);
            const bool binary =
                m.col_is_int[j] != 0 && m.col_lower[j] == 0.0 && m.col_upper[j] == 1.0;
            REQUIRE((d.col_is_bin[j] != 0) == binary);
            (binary ? bin : nonbin).push_back(j);
        }
        REQUIRE(std::cmp_equal(d.nbin, bin.size()));
        REQUIRE(std::vector<std::int32_t>(d.bin_cols, d.bin_cols + d.nbin) == bin);
        REQUIRE(std::vector<std::int32_t>(d.nonbin_cols, d.nonbin_cols + (d.ncol - d.nbin)) ==
                nonbin);
    }
}

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
namespace {

// Upstream FJ's state after `FeasibilityJumpSolver::init`, recomputed on
// the host from the model as `FjWorker` hands it to upstream: each
// constraint's cells from the row-wise matrix, a column's cells in
// constraint order, then `resetIncumbent`, `JumpMove::updateValue` and
// `resetMoves` transliterated from v1.16.0's `feasibilityjump.hh`.
class Oracle {
public:
    Oracle(const gpu_fj::GpuFjModel& m, std::span<const double> start)
        : m_(m), cells_(static_cast<size_t>(m.ncol)), x_(start.begin(), start.end()) {
        const auto ncon = static_cast<size_t>(m.ncon);
        state_.lhs.assign(ncon, 0.0);
        state_.weight.assign(ncon, 1.0);
        state_.violated_pos.assign(ncon, -1);
        for (std::int32_t c = 0; c < m.ncon; ++c) {
            const std::int32_t row = m.con_row[c];
            double lhs = 0.0;
            for (std::int32_t k = m.row_start[row]; k < m.row_start[row + 1]; ++k) {
                cells_[m.row_index[k]].push_back({c, m.row_value[k]});
                lhs += m.row_value[k] * x_[m.row_index[k]];
            }
            state_.lhs[c] = lhs;
            if (con_score(c, lhs) < -m.violation_tol) {
                state_.violated_pos[c] = static_cast<std::int32_t>(state_.violated.size());
                state_.violated.push_back(c);
            }
        }
        state_.x = x_;
        reset_moves(0.0);
    }

    // `init`'s `resetMoves` loop under objective weight `w`.
    void reset_moves(double w) {
        const auto ncol = static_cast<size_t>(m_.ncol);
        state_.objective_weight = w;
        state_.jump.assign(ncol, 0.0);
        state_.score.assign(ncol, 0.0);
        state_.good.clear();
        state_.good_pos.assign(ncol, -1);
        for (std::int32_t j = 0; j < m_.ncol; ++j) {
            const double value = update_value(j);
            double score = 0.0;
            score -= w * m_.col_cost[j] * (value - x_[j]);
            for (const Cell& cell : cells_[j]) {
                const double lhs = state_.lhs[cell.con];
                const double candidate = lhs + (cell.coeff * (value - x_[j]));
                score += state_.weight[cell.con] *
                         (con_score(cell.con, candidate) - con_score(cell.con, lhs));
            }
            state_.jump[j] = value;
            state_.score[j] = score;
            if (score > 0.0) {
                state_.good_pos[j] = static_cast<std::int32_t>(state_.good.size());
                state_.good.push_back(j);
            }
        }
    }

    [[nodiscard]] const gpu_fj::Climber::State& state() const { return state_; }

private:
    struct Cell {
        std::int32_t con;
        double coeff;
    };

    [[nodiscard]] double con_score(std::int32_t c, double lhs) const {
        const double rhs = m_.con_rhs[c];
        return m_.con_sense[c] == gpu_fj::ConSense::kLte ? -(std::max(0., lhs - rhs))
                                                         : -(std::max(0., rhs - lhs));
    }

    static bool eq(double a, double b, double tol) { return std::fabs(a - b) < tol; }

    [[nodiscard]] double update_value(std::int32_t j) {
        const double tol = m_.equality_tol;
        const double incumbent = x_[j];
        const double lower = m_.col_lower[j];
        const double upper = m_.col_upper[j];
        double current_value = lower;
        double current_slope = 0.0;
        buffer_.clear();
        for (const Cell& cell : cells_[j]) {
            const bool lte = m_.con_sense[cell.con] == gpu_fj::ConSense::kLte;
            const double rhs = m_.con_rhs[cell.con];
            const std::pair<double, double> bound =
                lte ? std::pair{-kHighsInf, rhs} : std::pair{rhs, kHighsInf};
            const double residual = state_.lhs[cell.con] - (cell.coeff * incumbent);
            std::pair<double, double> range = {(1.0 / cell.coeff) * (bound.first - residual),
                                               (1.0 / cell.coeff) * (bound.second - residual)};
            if (cell.coeff < 0.0) {
                std::swap(range.first, range.second);
            }
            if (m_.col_is_int[j] != 0) {
                range = {std::ceil(range.first - tol), std::floor(range.second + tol)};
            }
            const double w = state_.weight[cell.con];
            if (range.first > current_value) {
                current_slope -= w;
                if (range.first < upper) {
                    buffer_.emplace_back(range.first, w);
                }
            }
            if (range.second <= current_value) {
                current_slope += w;
            } else if (range.second < upper) {
                buffer_.emplace_back(range.second, w);
            }
        }
        if (std::isfinite(lower)) {
            buffer_.emplace_back(lower, 0);
        }
        if (std::isfinite(upper)) {
            buffer_.emplace_back(upper, 0);
        }
        std::ranges::sort(buffer_);
        double current_score = 0.0;
        current_value = buffer_.empty() ? incumbent : buffer_[0].first;
        double best_score = current_score;
        double best_value = current_value;
        for (const auto& [value, weight] : buffer_) {
            current_score += (value - current_value) * current_slope;
            current_slope += weight;
            current_value = value;
            if (eq(best_value, incumbent, tol) ||
                (!eq(current_value, incumbent, tol) && current_score < best_score)) {
                best_score = current_score;
                best_value = current_value;
            }
            if (!eq(best_value, incumbent, tol) && current_slope >= 0.) {
                break;
            }
        }
        return best_value;
    }

    const gpu_fj::GpuFjModel& m_;
    std::vector<std::vector<Cell>> cells_;
    std::vector<double> x_;
    std::vector<std::pair<double, double>> buffer_;
    gpu_fj::Climber::State state_;
};

// Relative tolerance 1e-9; `bitwise` counts the values whose bits differ,
// a zero of the other sign included.
void require_close(const std::vector<double>& got, const std::vector<double>& want,
                   size_t& bitwise) {
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i) {
        INFO("index " << i << ": " << got[i] << " vs " << want[i]);
        REQUIRE(std::fabs(got[i] - want[i]) <=
                1e-9 * std::max(std::fabs(got[i]), std::fabs(want[i])));
        bitwise +=
            std::bit_cast<std::uint64_t>(got[i]) == std::bit_cast<std::uint64_t>(want[i]) ? 0 : 1;
    }
}

void require_state(const gpu_fj::Climber::State& got, const gpu_fj::Climber::State& want,
                   size_t& bitwise) {
    REQUIRE(got.x == want.x);
    REQUIRE(got.weight == want.weight);
    REQUIRE(got.objective_weight == want.objective_weight);
    require_close(got.lhs, want.lhs, bitwise);
    REQUIRE(got.violated == want.violated);
    REQUIRE(got.violated_pos == want.violated_pos);
    require_close(got.jump, want.jump, bitwise);
    require_close(got.score, want.score, bitwise);
    REQUIRE(got.good == want.good);
    REQUIRE(got.good_pos == want.good_pos);
}

using gpu_test::bound_start;
using gpu_test::interior_start;

// A climber's state after `init(start)` and, if `objective_weight` is
// set, `reset_moves(objective_weight)`.
gpu_fj::Climber::State device_state(const gpu_fj::GpuFjModel& m, std::span<const double> start,
                                    double objective_weight = 0.0) {
    std::string error;
    auto device = gpu_fj::DeviceModel::upload(m, error);
    INFO(error);
    REQUIRE(device != nullptr);
    auto climber = gpu_fj::Climber::create(*device, 1, error);
    REQUIRE(climber != nullptr);
    REQUIRE(climber->init(0, start, 0, error));
    if (objective_weight != 0.0) {
        REQUIRE(climber->reset_moves(0, objective_weight, error));
    }
    gpu_fj::Climber::State state;
    REQUIRE(climber->read(0, state, error));
    return state;
}

}  // namespace

// #409: setting the device flags on a context already live in the process
// succeeds (the runtime overwrites them), so a second `create_context`
// does too, and leaves no error for the next call to report.
TEST_CASE("gpu_fj: create_context succeeds on a context that is already live", "[gpu]") {
    std::string error;
    REQUIRE(gpu_fj::create_context(error));
    REQUIRE(error.empty());
    REQUIRE(gpu_fj::create_context(error));
    REQUIRE(error.empty());
    REQUIRE(gpu_fj::default_climbers(error) > 0);
    REQUIRE(error.empty());
}

TEST_CASE("gpu_fj: a climber's init state is upstream FJ's", "[gpu]") {
    std::string error;
    const double init = gpu_fj::init_context_seconds(error);
    INFO(error);
    REQUIRE(init >= 0.0);
    WARN("CUDA context init: " << init << " s");

    size_t negative = 0;
    size_t general_int = 0;
    size_t compared = 0;
    size_t bitwise = 0;
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::HostModel host(s.problem);
        const gpu_fj::GpuFjModel m = host.pod();
        for (std::int64_t k = 0; k < m.nnz; ++k) {
            negative += m.row_value[k] < 0.0 ? 1 : 0;
        }
        for (std::int32_t j = 0; j < m.ncol; ++j) {
            general_int +=
                m.col_is_int[j] != 0 && (m.col_lower[j] != 0.0 || m.col_upper[j] != 1.0) ? 1 : 0;
        }
        for (const std::vector<double>& start : {bound_start(m), interior_start(m)}) {
            Oracle oracle(m, start);
            require_state(device_state(m, start), oracle.state(), bitwise);
            // The objective term, which `init`'s zero weight leaves out.
            oracle.reset_moves(0.5);
            require_state(device_state(m, start, 0.5), oracle.state(), bitwise);
            compared += 2 * (static_cast<size_t>(m.ncon) + (2 * static_cast<size_t>(m.ncol)));
        }
    }
    REQUIRE(negative > 0);
    REQUIRE(general_int > 0);
    WARN(bitwise << " of " << compared << " values differ from upstream's bitwise");
}

TEST_CASE("gpu_fj: a negative coefficient's valid range is swapped", "[gpu]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    // -x <= -2.5, x integer in [0, 10], from x = 0: the valid range is
    // [2.5, inf], rounded to [3, inf], so the jump is to 3, the least move
    // that satisfies the row.  Unswapped, it would come out as [inf, 2.5],
    // whose finite end rounds down to 2: the rhs is fractional so that the
    // two differ.
    const HighsLp lp = tiny_lp({0.0}, {10.0}, {0.0}, {-kHighsInf}, {-2.5}, {{-1.0}}, true);
    const Setup s(lp, highs.getOptions().log_options);
    const gpu_fj::HostModel host(s.problem);
    const std::vector<double> start = {0.0};
    const gpu_fj::Climber::State state = device_state(host.pod(), start);
    REQUIRE(state.violated == std::vector<std::int32_t>{0});
    REQUIRE(state.jump == std::vector<double>{3.0});
    // The violation of 2.5 is removed at weight 1.
    REQUIRE(state.score == std::vector<double>{2.5});
    REQUIRE(state.good == std::vector<std::int32_t>{0});
}

TEST_CASE("gpu_fj: the objective term is subtracted from a move's score", "[gpu]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    // Two unconstrained integers in [0, 10] at 5, minimising +x0 - x1: each
    // jumps to its lower bound, so x0's move improves the objective by 5
    // and x1's worsens it by 5.  At objective weight 1 the scores are +5
    // and -5; an added term (HiGHS before v1.16.0) would give -5 and +5.
    const HighsLp lp = tiny_lp({0.0, 0.0}, {10.0, 10.0}, {1.0, -1.0}, {}, {}, {{}, {}}, true);
    const Setup s(lp, highs.getOptions().log_options);
    const gpu_fj::HostModel host(s.problem);
    const std::vector<double> start = {5.0, 5.0};
    const gpu_fj::Climber::State state = device_state(host.pod(), start, 1.0);
    REQUIRE(state.jump == std::vector<double>{0.0, 0.0});
    REQUIRE(state.score == std::vector<double>{5.0, -5.0});
    REQUIRE(state.good == std::vector<std::int32_t>{0});
}

namespace {

// A device call's result, with the error it reported.
void require_ok(bool ok, const std::string& error) {
    INFO(error);
    REQUIRE(ok);
}

// A climber on `m`, set up with `init(start, seed)`.  `device` must
// outlive it.
std::unique_ptr<gpu_fj::Climber> climber_on(const gpu_fj::DeviceModel& device,
                                            std::span<const double> start, std::uint64_t seed) {
    std::string error;
    auto climber = gpu_fj::Climber::create(device, 1, error);
    INFO(error);
    REQUIRE(climber != nullptr);
    require_ok(climber->init(0, start, seed, error), error);
    return climber;
}

std::unique_ptr<gpu_fj::DeviceModel> upload(
    const gpu_fj::GpuFjModel& m, std::int64_t max_related_cells = gpu_fj::kRelatedMaxCells) {
    std::string error;
    auto device = gpu_fj::DeviceModel::upload(m, error, max_related_cells);
    INFO(error);
    REQUIRE(device != nullptr);
    return device;
}

gpu_fj::Climber::State read_state(const gpu_fj::Climber& climber, std::int32_t k = 0) {
    std::string error;
    gpu_fj::Climber::State state;
    require_ok(climber.read(k, state, error), error);
    return state;
}

// Upstream's cells: a constraint's are its row's, a column's one per
// constraint of each of its rows.
std::int32_t con_cells(const gpu_fj::GpuFjModel& m, std::int32_t c) {
    const std::int32_t row = m.con_row[c];
    return m.row_start[row + 1] - m.row_start[row];
}

std::int32_t col_cells(const gpu_fj::GpuFjModel& m, std::int32_t j) {
    std::int32_t n = 0;
    for (std::int32_t p = m.col_start[j]; p < m.col_start[j + 1]; ++p) {
        const std::int32_t row = m.col_row[p];
        n += m.row_con_start[row + 1] - m.row_con_start[row];
    }
    return n;
}

double con_score(const gpu_fj::GpuFjModel& m, std::int32_t c, double lhs) {
    const double d =
        m.con_sense[c] == gpu_fj::ConSense::kLte ? lhs - m.con_rhs[c] : m.con_rhs[c] - lhs;
    return -std::max(0.0, d);
}

// Close up to rounding that grows with the weights' size.
void require_near(double got, double want, double scale) {
    INFO(got << " vs " << want << " at scale " << scale);
    REQUIRE(std::fabs(got - want) <= 1e-7 * (1.0 + scale + std::fabs(want)));
}

// A climber's state after any number of steps against a recomputation from
// its point, weights and (stale) jump values: every LHS, the violated set,
// every score, and the good set within the scores' positive ones.  Not all
// of them: upstream's objective-weight bump moves every score and leaves the
// good set alone, so a positive score joins it only once a move touches it.
void require_consistent(const gpu_fj::GpuFjModel& m, const gpu_fj::Climber::State& got) {
    const auto ncon = static_cast<size_t>(m.ncon);
    double max_weight = 1.0;
    for (const double w : got.weight) {
        max_weight = std::max(max_weight, w);
    }
    std::vector<double> lhs(ncon, 0.0);
    for (std::int32_t c = 0; c < m.ncon; ++c) {
        const std::int32_t row = m.con_row[c];
        double scale = 0.0;
        for (std::int32_t p = m.row_start[row]; p < m.row_start[row + 1]; ++p) {
            lhs[c] += m.row_value[p] * got.x[m.row_index[p]];
            scale += std::fabs(m.row_value[p] * got.x[m.row_index[p]]);
        }
        require_near(got.lhs[c], lhs[c], scale);
        const bool violated = con_score(m, c, got.lhs[c]) < -m.violation_tol;
        REQUIRE((got.violated_pos[c] != -1) == violated);
        if (violated) {
            REQUIRE(got.violated[got.violated_pos[c]] == c);
        }
    }
    REQUIRE(std::ranges::count_if(got.violated_pos, [](std::int32_t p) { return p != -1; }) ==
            static_cast<std::ptrdiff_t>(got.violated.size()));
    for (std::int32_t j = 0; j < m.ncol; ++j) {
        const double shift = got.jump[j] - got.x[j];
        double score = -got.objective_weight * m.col_cost[j] * shift;
        double scale = std::fabs(score);
        for (std::int32_t p = m.col_start[j]; p < m.col_start[j + 1]; ++p) {
            const std::int32_t row = m.col_row[p];
            for (std::int32_t c = m.row_con_start[row]; c < m.row_con_start[row + 1]; ++c) {
                const double term =
                    got.weight[c] *
                    (con_score(m, c, lhs[c] + (m.col_value[p] * shift)) - con_score(m, c, lhs[c]));
                score += term;
                scale += std::fabs(term) + (max_weight * std::fabs(lhs[c]));
            }
        }
        INFO("column " << j);
        require_near(got.score[j], score, scale);
        if (got.good_pos[j] != -1) {
            REQUIRE(got.score[j] > 0.0);
            REQUIRE(got.good[got.good_pos[j]] == j);
        }
    }
    REQUIRE(std::ranges::count_if(got.good_pos, [](std::int32_t p) { return p != -1; }) ==
            static_cast<std::ptrdiff_t>(got.good.size()));
}

template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

}  // namespace

TEST_CASE("gpu_fj: the step loop's chunks end at upstream's callback effort", "[gpu]") {
    STATIC_REQUIRE(gpu_fj::kCallbackEffort == kFjCallbackEffort);
}

// Upstream's cuPDLP-C wrapper ended every GPU solve in `cudaDeviceReset()`,
// which frees every device allocation in the process and destroys the
// context under any other thread still on the device: concurrent RINS
// sub-MIPs, each with its own Scylla PDLP, crashed one another (#299).  The
// patch drops the reset, so a climber uploaded before a PDLP solve still
// reads back, and still runs, after it.
TEST_CASE("gpu_fj: a cuPDLP solve leaves other device allocations alive (#299)", "[gpu]") {
    Highs highs;
    read(highs, "flugpl.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::HostModel host(s.problem);
    const gpu_fj::GpuFjModel m = host.pod();
    const std::vector<double> start = bound_start(m);
    const auto device = upload(m);
    const auto climber = climber_on(*device, start, 0);
    const gpu_fj::Climber::State before = read_state(*climber);

    Highs pdlp;
    pdlp.setOptionValue("output_flag", false);
    pdlp.setOptionValue("solver", "pdlp");
    pdlp.setOptionValue("solve_relaxation", true);
    pdlp.setOptionValue("presolve", "off");
    REQUIRE(pdlp.passModel(highs.getLp()) == HighsStatus::kOk);
    REQUIRE(pdlp.run() == HighsStatus::kOk);
    REQUIRE(pdlp.getInfo().pdlp_iteration_count > 0);

    size_t bitwise = 0;
    require_state(read_state(*climber), before, bitwise);
    std::string error;
    require_ok(climber->init(0, start, 0, error), error);
    require_state(read_state(*climber), before, bitwise);
    REQUIRE(bitwise == 0);
}

TEST_CASE("gpu_fj: a climber finds a feasible point on presolved bundled MIPs", "[gpu]") {
    // The instances `fj::run_until_stopped` must solve at SCIP's patience,
    // from FJ's own start, one climber with no restart.
    for (const char* instance : {"egout.mps", "bell5.mps", "lseu.mps", "gt2.mps"}) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        REQUIRE(highs.presolve() == HighsStatus::kOk);
        const HighsLp lp = highs.getPresolvedLp();
        const Setup s(lp, highs.getOptions().log_options);
        const gpu_fj::HostModel host(s.problem);
        const gpu_fj::GpuFjModel m = host.pod();
        const auto device = upload(m);
        const auto climber = climber_on(*device, bound_start(m), 0);
        // SCIP's 128 x nnz (`test_core.cpp`).
        const std::uint64_t cap = 128 * static_cast<std::uint64_t>(m.nnz);
        std::string error;
        gpu_fj::Climber::Chunk chunk;
        do {
            require_ok(climber->run(~std::uint64_t{0}, {&chunk, 1}, error), error);
        } while (!chunk.improved && !chunk.finished && chunk.total_effort < cap);
        REQUIRE(chunk.improved);
        std::vector<double> best;
        require_ok(climber->read_best(0, best, error), error);
        REQUIRE(is_feasible(lp, best));
        double objective = 0.0;
        for (std::int32_t j = 0; j < m.ncol; ++j) {
            objective += m.col_cost[j] * best[j];
        }
        // `incumbentObjective` is kept incrementally, so up to rounding.
        REQUIRE(std::fabs(objective - chunk.objective) <= 1e-9 * (1.0 + std::fabs(objective)));
    }
}

TEST_CASE("gpu_fj: after its chunks a climber's state matches a recomputation, per seed", "[gpu]") {
    constexpr int kChunks = 4;
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::HostModel host(s.problem);
        const gpu_fj::GpuFjModel m = host.pod();
        const auto device = upload(m);
        const std::vector<double> start = interior_start(m);
        const auto first = climber_on(*device, start, 7);
        const auto second = climber_on(*device, start, 7);
        std::string error;
        // Upstream's `effortAtLastCallback` starts at 0, before `init`'s effort.
        std::uint64_t last_effort = 0;
        for (int k = 0; k < kChunks; ++k) {
            gpu_fj::Climber::Chunk a;
            gpu_fj::Climber::Chunk b;
            require_ok(first->run(~std::uint64_t{0}, {&a, 1}, error), error);
            require_ok(second->run(~std::uint64_t{0}, {&b, 1}, error), error);
            REQUIRE(a.total_effort == b.total_effort);
            REQUIRE(a.improved == b.improved);
            // A chunk with no new best ends at the first step past one
            // callback period.
            if (!a.improved) {
                REQUIRE(a.total_effort - last_effort > gpu_fj::kCallbackEffort);
            }
            last_effort = a.total_effort;
        }
        const gpu_fj::Climber::State a = read_state(*first);
        const gpu_fj::Climber::State b = read_state(*second);
        REQUIRE(a.steps > 0);
        require_consistent(m, a);
        // The same seed, the same bytes.
        REQUIRE(same_bytes(a.x, b.x));
        REQUIRE(same_bytes(a.lhs, b.lhs));
        REQUIRE(same_bytes(a.weight, b.weight));
        REQUIRE(same_bytes(a.jump, b.jump));
        REQUIRE(same_bytes(a.score, b.score));
        REQUIRE(a.violated == b.violated);
        REQUIRE(a.good == b.good);
        REQUIRE(a.bumps == b.bumps);
        std::vector<double> best_a;
        std::vector<double> best_b;
        require_ok(first->read_best(0, best_a, error), error);
        require_ok(second->read_best(0, best_b, error), error);
        REQUIRE(same_bytes(best_a, best_b));
    }
}

TEST_CASE("gpu_fj: a stop ends the related-variable table's build", "[gpu]") {
    bool periodic = false;
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::HostModel host(s.problem);
        const gpu_fj::GpuFjModel m = host.pod();
        std::string error;
        int polls = 0;
        const auto built =
            gpu_fj::DeviceModel::upload(m, error, gpu_fj::kRelatedMaxCells, [&polls] {
                ++polls;
                return false;
            });
        INFO(error);
        REQUIRE(built != nullptr);
        REQUIRE(built->has_related_table());
        // Between two looks the build gathers under `kRelatedPollCells`
        // cells and then at most one row's, so the table's size sets how
        // few looks it can have taken.
        std::int64_t cells = 0;
        std::int64_t longest_row = 0;
        for (std::int32_t row = 0; row < m.nrow; ++row) {
            const std::int64_t len = m.row_start[row + 1] - m.row_start[row];
            const std::int64_t cons = m.row_con_start[row + 1] - m.row_con_start[row];
            cells += cons * len * (len - 1);
            longest_row = std::max(longest_row, cons * (len - 1));
        }
        const std::int64_t fewest =
            cells / (static_cast<std::int64_t>(gpu_fj::kRelatedPollCells) + longest_row);
        REQUIRE(polls >= std::max<std::int64_t>(fewest, 1));
        periodic = periodic || fewest >= 2;
        // A stop at any look ends the build there: no partial table reaches
        // the device, and a stop is no failure.
        for (const int stop_at : {1, (polls + 1) / 2, polls}) {
            int seen = 0;
            const auto stopped = gpu_fj::DeviceModel::upload(
                m, error, gpu_fj::kRelatedMaxCells, [&seen, stop_at] { return ++seen == stop_at; });
            REQUIRE(stopped == nullptr);
            REQUIRE(error.empty());
            REQUIRE(seen == stop_at);
        }
    }
    // At least one instance's table is long enough to need a second look.
    REQUIRE(periodic);
}

TEST_CASE("gpu_fj: the related-variable table's build looks inside a dense column", "[gpu]") {
    // Every column is in every row, so each one gathers more cells than a
    // look allows.  Looks between columns alone would number at most `ncol`.
    constexpr std::size_t kRows = 70;
    constexpr std::size_t kCols = 71;
    STATIC_REQUIRE(kRows * (kCols - 1) > gpu_fj::kRelatedPollCells);
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const HighsLp lp =
        tiny_lp(std::vector<double>(kCols, 0.0), std::vector<double>(kCols, 1.0),
                std::vector<double>(kCols, 0.0), std::vector<double>(kRows, -kHighsInf),
                std::vector<double>(kRows, 1.0),
                std::vector<std::vector<double>>(kCols, std::vector<double>(kRows, 1.0)), true);
    const Setup s(lp, highs.getOptions().log_options);
    const gpu_fj::HostModel host(s.problem);
    const gpu_fj::GpuFjModel m = host.pod();
    std::string error;
    int polls = 0;
    const auto built = gpu_fj::DeviceModel::upload(m, error, gpu_fj::kRelatedMaxCells, [&polls] {
        ++polls;
        return false;
    });
    INFO(error);
    REQUIRE(built != nullptr);
    REQUIRE(built->has_related_table());
    REQUIRE(polls > m.ncol);
}

namespace {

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
    for (const std::int64_t cap : {work - 1, std::int64_t{0}}) {
        INFO(cap);
        polls = 0;
        const auto none = build(cap, polls);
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

TEST_CASE("fj_race: a race no climber stepped in reports zero GPU steps", "[gpu][fj_gpu]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    read(highs, "egout.mps");
    Setup s(highs.getLp(), highs.getOptions().log_options);
    ProblemView p = s.problem;
    HighsInt col = 0;
    while ((*p.integrality)[col] == HighsVarType::kContinuous) {
        ++col;
    }
    // Bounds the host model refuses, so the GPU thread ends before a launch.
    std::vector<double> lower = *p.col_lower;
    std::vector<double> upper = *p.col_upper;
    lower[col] = 0.2;
    upper[col] = 0.8;
    p.col_lower = &lower;
    p.col_upper = &upper;
    HeuristicBudget budget = make_budget(kAttemptBudget, 1, kAttemptBudget);
    budget.fj_gpu = true;
    BestSink sink(*p.integrality, 0);
    const DispatchOutcome outcome = fj::race(p, budget, s.exec, sink);
    // An absent count reads as 1, so only a reported zero passes.
    REQUIRE(outcome.gpu_steps.value_or(1) == 0);
}

namespace {

// Records, for each accepted GPU find (slot `num_workers` and up), whether
// `on_accept` ran on a thread with a HiGHS executor, and stops the race at
// the first.
class GpuReleaseSink : public SolutionSink {
public:
    GpuReleaseSink(const std::vector<HighsVarType>& integrality, int first_gpu_slot,
                   std::atomic<bool>& stop)
        : SolutionSink(integrality, 0), first_gpu_slot_(first_gpu_slot), stop_(stop) {}

    std::atomic<int> released{0};
    std::atomic<int> without_executor{0};

private:
    void on_accept(double /*objective*/, const std::vector<double>& /*solution*/, int /*source*/,
                   const WorkerTrace& trace, size_t /*effort_at*/) override {
        if (trace.worker < first_gpu_slot_) {
            return;
        }
        if (HighsTaskExecutor::getThisWorkerDeque() == nullptr) {
            without_executor.fetch_add(1, std::memory_order_relaxed);
        }
        released.fetch_add(1, std::memory_order_relaxed);
        stop_.store(true, std::memory_order_relaxed);
    }

    int first_gpu_slot_;
    std::atomic<bool>& stop_;
};

}  // namespace

// #409: the first-dispatch race's GPU finds reach `on_accept` on a thread
// with a HiGHS executor, never on the climbers' own plain thread: the chain's
// `IncumbentSink` calls `trySolution` there, whose repair LP builds an
// executor on a thread with none.  No clock: the CPU side runs until the
// first GPU find is released, which stops the race.
TEST_CASE("fj_race: a GPU find reaches on_accept on a thread with an executor", "[gpu][fj_gpu]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    read(highs, "bell5.mps");
    Setup s(highs.getLp(), highs.getOptions().log_options);
    std::atomic<bool> stop{false};
    s.exec.stop = &stop;
    HeuristicBudget budget = make_until_stopped_budget(kAttemptBudget, 0);
    // Finite, so a GPU that never finds ends the test, failing it below.
    budget.total = kAttemptBudget << 20;
    budget.fj_gpu = true;
    GpuReleaseSink sink(*s.problem.integrality, static_cast<int>(s.exec.num_workers), stop);
    const DispatchOutcome outcome = fj::race(s.problem, budget, s.exec, sink);
    REQUIRE(outcome.gpu_steps.value_or(0) > 0);
    REQUIRE(sink.released.load() > 0);
    REQUIRE(sink.without_executor.load() == 0);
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
            fj::race_long_lived(s.problem, s.exec, 3, none, sink, report);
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

TEST_CASE("gpu_fj: the related-variable table takes the touched-cell scan's steps", "[gpu]") {
    // A cap of 0 forces the fallback; both paths must agree bit for bit,
    // since the table holds each neighbour's cells in the scan's order.
    constexpr int kChunks = 4;
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::HostModel host(s.problem);
        const gpu_fj::GpuFjModel m = host.pod();
        const auto with = upload(m);
        const auto without = upload(m, 0);
        REQUIRE(with->has_related_table());
        REQUIRE_FALSE(without->has_related_table());
        const std::vector<double> start = interior_start(m);
        const auto first = climber_on(*with, start, 11);
        const auto second = climber_on(*without, start, 11);
        std::string error;
        for (int k = 0; k < kChunks; ++k) {
            gpu_fj::Climber::Chunk a;
            gpu_fj::Climber::Chunk b;
            require_ok(first->run(~std::uint64_t{0}, {&a, 1}, error), error);
            require_ok(second->run(~std::uint64_t{0}, {&b, 1}, error), error);
            REQUIRE(a.total_effort == b.total_effort);
            REQUIRE(a.improved == b.improved);
        }
        const gpu_fj::Climber::State a = read_state(*first);
        const gpu_fj::Climber::State b = read_state(*second);
        REQUIRE(a.steps > 0);
        REQUIRE(a.steps == b.steps);
        require_consistent(m, a);
        REQUIRE(same_bytes(a.x, b.x));
        REQUIRE(same_bytes(a.lhs, b.lhs));
        REQUIRE(same_bytes(a.weight, b.weight));
        REQUIRE(same_bytes(a.jump, b.jump));
        REQUIRE(same_bytes(a.score, b.score));
        REQUIRE(a.violated == b.violated);
        REQUIRE(a.good == b.good);
    }
}

TEST_CASE("gpu_fj: a step's effort is upstream's", "[gpu]") {
    constexpr int kSteps = 400;
    std::uint64_t bumps = 0;
    for (const char* instance : {"p0548.mps", "bell5.mps", "flugpl.mps"}) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::HostModel host(s.problem);
        const gpu_fj::GpuFjModel m = host.pod();
        const auto device = upload(m);
        const auto climber = climber_on(*device, bound_start(m), 3);
        gpu_fj::Climber::State pre = read_state(*climber);
        // `init`: `nNonzeros`, then each `resetMoves`'s cells.
        std::uint64_t cells = 0;
        for (std::int32_t c = 0; c < m.ncon; ++c) {
            cells += static_cast<std::uint64_t>(con_cells(m, c));
        }
        REQUIRE(pre.total_effort == 2 * cells);
        std::string error;
        for (int step = 0; step < kSteps; ++step) {
            gpu_fj::Climber::Chunk chunk;
            require_ok(climber->run(1, {&chunk, 1}, error), error);
            const gpu_fj::Climber::State post = read_state(*climber);
            if (post.steps == pre.steps) {
                // Stopped at a callback before the step.
                REQUIRE(post.total_effort == pre.total_effort);
                continue;
            }
            REQUIRE(post.steps == pre.steps + 1);
            const std::int32_t v = post.last_var;
            auto want = static_cast<std::uint64_t>(col_cells(m, v));
            for (std::int32_t p = m.col_start[v]; p < m.col_start[v + 1]; ++p) {
                const std::int32_t row = m.col_row[p];
                for (std::int32_t c = m.row_con_start[row]; c < m.row_con_start[row + 1]; ++c) {
                    want += static_cast<std::uint64_t>(con_cells(m, c));
                }
            }
            const std::uint64_t got = post.total_effort - pre.total_effort;
            if (post.bumps != pre.bumps) {
                ++bumps;
                REQUIRE(pre.good.empty());
                auto bump = static_cast<std::uint64_t>(m.ncol);
                if (!pre.violated.empty()) {
                    bump = 0;
                    for (const std::int32_t c : pre.violated) {
                        bump += static_cast<std::uint64_t>(con_cells(m, c));
                    }
                }
                REQUIRE(got == want + bump);
            } else {
                // The sample, unless the step took a random good variable.
                const auto sample =
                    static_cast<std::uint64_t>(std::min<size_t>(25, pre.good.size()));
                REQUIRE((got == want + sample || got == want));
            }
            pre = post;
        }
    }
    REQUIRE(bumps > 0);
}

TEST_CASE("gpu_fj: climber k of a batch takes a lone climber's steps, bytes and all", "[gpu]") {
    constexpr std::int32_t kBatch = 4;
    constexpr int kChunks = 3;
    for (const char* instance : kInstances) {
        INFO(instance);
        Highs highs;
        read(highs, instance);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const gpu_fj::HostModel host(s.problem);
        const gpu_fj::GpuFjModel m = host.pod();
        const auto device = upload(m);
        const std::array<std::vector<double>, 2> starts = {bound_start(m), interior_start(m)};
        auto start_of = [&](std::int32_t k) -> std::span<const double> {
            return starts[static_cast<size_t>(k % 2)];
        };
        auto seed_of = [](std::int32_t k) { return 11 + static_cast<std::uint64_t>(k); };
        std::string error;
        auto batch = gpu_fj::Climber::create(*device, kBatch, error);
        INFO(error);
        REQUIRE(batch != nullptr);
        REQUIRE(batch->count() == kBatch);
        for (std::int32_t k = 0; k < kBatch; ++k) {
            require_ok(batch->init(k, start_of(k), seed_of(k), error), error);
        }
        std::vector<gpu_fj::Climber::Chunk> chunks(kBatch);
        std::vector<std::vector<gpu_fj::Climber::Chunk>> batch_chunks(kChunks);
        for (int i = 0; i < kChunks; ++i) {
            require_ok(batch->run(~std::uint64_t{0}, chunks, error), error);
            batch_chunks[static_cast<size_t>(i)] = chunks;
        }
        for (std::int32_t k = 0; k < kBatch; ++k) {
            INFO("climber " << k);
            const auto lone = climber_on(*device, start_of(k), seed_of(k));
            for (int i = 0; i < kChunks; ++i) {
                gpu_fj::Climber::Chunk chunk;
                require_ok(lone->run(~std::uint64_t{0}, {&chunk, 1}, error), error);
                const gpu_fj::Climber::Chunk& got =
                    batch_chunks[static_cast<size_t>(i)][static_cast<size_t>(k)];
                REQUIRE(got.total_effort == chunk.total_effort);
                REQUIRE(got.effort_since_improvement == chunk.effort_since_improvement);
                REQUIRE(got.improved == chunk.improved);
                REQUIRE(std::bit_cast<std::uint64_t>(got.objective) ==
                        std::bit_cast<std::uint64_t>(chunk.objective));
                REQUIRE(got.finished == chunk.finished);
            }
            const gpu_fj::Climber::State a = read_state(*batch, k);
            const gpu_fj::Climber::State b = read_state(*lone);
            REQUIRE(a.steps > 0);
            REQUIRE(a.steps == b.steps);
            REQUIRE(same_bytes(a.x, b.x));
            REQUIRE(same_bytes(a.lhs, b.lhs));
            REQUIRE(same_bytes(a.weight, b.weight));
            REQUIRE(same_bytes(a.jump, b.jump));
            REQUIRE(same_bytes(a.score, b.score));
            REQUIRE(a.violated == b.violated);
            REQUIRE(a.good == b.good);
            REQUIRE(a.bumps == b.bumps);
            REQUIRE(std::bit_cast<std::uint64_t>(a.objective_weight) ==
                    std::bit_cast<std::uint64_t>(b.objective_weight));
            std::vector<double> best_a;
            std::vector<double> best_b;
            require_ok(batch->read_best(k, best_a, error), error);
            require_ok(lone->read_best(0, best_b, error), error);
            REQUIRE(same_bytes(best_a, best_b));
        }
    }
}

TEST_CASE("gpu_fj: a batch is refused when it does not fit, or is misused", "[gpu]") {
    std::string error;
    REQUIRE(gpu_fj::default_climbers(error) > 0);
    Highs highs;
    read(highs, "p0548.mps");
    const Setup s(highs.getLp(), highs.getOptions().log_options);
    const gpu_fj::HostModel host(s.problem);
    const gpu_fj::GpuFjModel m = host.pod();
    const auto device = upload(m);
    // Hundreds of bytes a climber, two billion climbers: far past any
    // device, so refused before a byte is allocated.
    REQUIRE(gpu_fj::Climber::create(*device, std::numeric_limits<std::int32_t>::max(), error) ==
            nullptr);
    INFO(error);
    REQUIRE(error.contains("needs"));
    REQUIRE(gpu_fj::Climber::create(*device, 0, error) == nullptr);

    auto batch = gpu_fj::Climber::create(*device, 2, error);
    REQUIRE(batch != nullptr);
    std::vector<gpu_fj::Climber::Chunk> chunks(2);
    const std::vector<double> start = bound_start(m);
    REQUIRE_FALSE(batch->init(2, start, 0, error));
    require_ok(batch->init(0, start, 0, error), error);
    // Climber 1 has had no init.
    REQUIRE_FALSE(batch->run(~std::uint64_t{0}, chunks, error));
    require_ok(batch->init(1, start, 1, error), error);
    REQUIRE_FALSE(batch->run(~std::uint64_t{0}, {chunks.data(), 1}, error));
    require_ok(batch->run(~std::uint64_t{0}, chunks, error), error);
    gpu_fj::Climber::State state;
    REQUIRE_FALSE(batch->read(-1, state, error));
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
// violated rows) at the end.  Simon's decision on #315 dropped the old
// batch's arm.  Hidden: run it by hand from a directory holding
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

namespace {

// Whether today's race would get its `default_climbers()` batch onto the
// device for `m`: with the related table, else without it, as `fj_race`
// tries them.  A refusal's last reason goes to stderr, so one that is not
// memory shows.
const char* old_batch_fit(const gpu_fj::GpuFjModel& m, std::int32_t climbers) {
    std::string error;
    for (const std::int64_t cap : {gpu_fj::kRelatedMaxCells, std::int64_t{0}}) {
        error.clear();
        const auto device = gpu_fj::DeviceModel::upload(m, error, cap);
        if (device != nullptr && gpu_fj::Climber::create(*device, climbers, error) != nullptr) {
            return cap > 0 ? "table" : "no_table";
        }
    }
    std::fprintf(stderr, "old batch refused: %s\n", error.c_str());
    return "refused";
}

}  // namespace

// #389: the grid model's build on each listed model, presolved as FJ's
// dispatch sees it: the whole build's and the table's seconds, slices,
// cells and bytes, and whether today's batch fits the same model.
// Hidden: run it by hand from a directory holding `grid_model_bench.txt`
// (`read_bench_input`'s format; `seconds=` is ignored).  One CSV line per
// model.
TEST_CASE("gpu_fj: the grid model's build time and bytes", "[.grid_model_bench]") {
    const BenchInput input = read_bench_input("grid_model_bench.txt");
    std::string error;
    const std::int32_t k_default = gpu_fj::default_climbers(error);
    INFO(error);
    REQUIRE(k_default > 0);
    REQUIRE(gpu_fj::init_context_seconds(error) >= 0.0);
    std::printf(
        "instance,ncol,nrow,nnz,model_bytes,build_s,table_s,slices,table,cells,table_bytes,"
        "scratch_bytes,old_batch\n");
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
        // Before the grid model is on the device, so the two do not share it.
        const gpu_fj::HostModel fj(s.problem);
        const char* old = old_batch_fit(fj.pod(), k_default);
        const Clock::time_point t0 = Clock::now();
        const auto model = gpu_fj::GridModel::build(d, gpu_fj::GridClimber::Options{}, error);
        const double build_s = seconds_since(t0);
        INFO(error);
        REQUIRE(model != nullptr);
        const std::string name = path.substr(path.find_last_of('/') + 1);
        std::printf(
            "%s,%d,%d,%lld,%llu,%.4f,%.4f,%lld,%d,%lld,%llu,%llu,%s\n", name.c_str(), d.ncol,
            d.nrow, static_cast<long long>(d.nnz),
            static_cast<unsigned long long>(gpu_fj::GridClimber::device_bytes(
                d.ncol, d.nrow, d.nnz, gpu_fj::GridClimber::Options{})),
            build_s, model->related_seconds(), static_cast<long long>(model->related_slices()),
            model->has_related_table() ? 1 : 0, static_cast<long long>(model->related_cells()),
            static_cast<unsigned long long>(model->related_bytes()),
            static_cast<unsigned long long>(model->related_scratch_bytes()), old);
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
