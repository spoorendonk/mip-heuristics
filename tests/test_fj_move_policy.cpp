// cuOpt's per-lane tabu, move sampling and escapes in HiGHS's vendored
// FeasibilityJump (#367, #380, #381, #382): `FeasibilityJumpSolver::
// setMovePolicy` as `apply_patch.cmake` inserts it, and the lane table that
// sets it (`lane_move_policy`).
//
// The tabu tests read the marks the solver records at each move, and the
// filter test watches the search one step at a time: a callback at every
// step, which sees each move as a change in a column's marks and each local
// minimum as a weight bump.

#include "core_test_support.h"
#include "fj_personas.h"
#include "io/HighsIO.h"
#include "mip/feasibilityjump.hh"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace {

namespace fj = external_feasibilityjump;
using Policy = fj::FeasibilityJumpSolver::MovePolicy;
using Marks = fj::FeasibilityJumpSolver::TabuMarks;

constexpr double kTolerance = 1e-5;

struct SilentLog {
    bool output_flag = false;
    bool log_to_console = false;
    HighsInt log_dev_level = 0;
    HighsLogOptions options;

    SilentLog() {
        options.output_flag = &output_flag;
        options.log_to_console = &log_to_console;
        options.log_dev_level = &log_dev_level;
    }
};

struct Row {
    fj::RowType sense;
    double rhs;
    std::vector<int> index;
    // Empty for unit coefficients.
    std::vector<double> coeff;

    [[nodiscard]] double coefficient(size_t k) const { return coeff.empty() ? 1.0 : coeff[k]; }
};

// An integer model in [0, `ub`] (binary by default), and a solver over it.
struct Harness {
    SilentLog log;
    fj::FeasibilityJumpSolver solver{log.options, 0, kTolerance, kTolerance};
    std::vector<double> start;

    Harness(const std::vector<double>& cost, const std::vector<Row>& rows, double ub = 1.0) {
        for (const double c : cost) {
            solver.addVar(fj::VarType::Integer, 0.0, ub, c);
        }
        for (const Row& r : rows) {
            std::vector<double> value(r.index.size());
            for (size_t k = 0; k < value.size(); ++k) {
                value[k] = r.coefficient(k);
            }
            solver.addConstraint(r.sense, r.rhs, static_cast<int>(r.index.size()), r.index.data(),
                                 value.data(), 0);
        }
        start.assign(cost.size(), 0.0);
        // A callback at every step that spends effort.
        solver.setCallbackEffort(0);
    }

    // Runs `steps` callbacks, `each` called at every one.
    template <class Each>
    void run(size_t steps, Each&& each) {
        size_t calls = 0;
        solver.solve(start.data(), [&](fj::FJStatus) {
            ++calls;
            each();
            return calls >= steps ? fj::CallbackControlFlow::Terminate
                                  : fj::CallbackControlFlow::Continue;
        });
    }
    void run(size_t steps) {
        run(steps, [] {});
    }
};

// Ten columns, an objective that pulls them all to 1, and rows that cap
// pairs and never let the model be feasible: many good-column steps, and
// local minima between them.
const std::vector<double> kCost = {-1.0, -2.0, -1.0, -3.0, -1.0, -2.0, -1.0, -1.0, -2.0, -1.0};
const std::vector<Row> kRows = {
    {fj::RowType::Lte, 1.0, {0, 1, 2}}, {fj::RowType::Lte, 1.0, {2, 3, 4}},
    {fj::RowType::Lte, 1.0, {4, 5, 6}}, {fj::RowType::Lte, 1.0, {6, 7, 8}},
    {fj::RowType::Gte, 2.0, {8, 9, 0}}, {fj::RowType::Gte, 2.0, {1, 3, 5}},
    {fj::RowType::Gte, 4.0, {0, 9}}};

constexpr size_t kSteps = 4000;

// Integers in [0, `kCoverUb`] that can never meet both the covering row and
// the caps: never feasible, and its local minima sit at many violations.
const std::vector<double> kCoverCost = {1.0, 1.0, 1.0, 1.0};
const std::vector<Row> kCoverRows = {{fj::RowType::Gte, 5.0, {0, 1, 2, 3}, {1.0, 2.0, 3.0, 0.5}},
                                     {fj::RowType::Lte, 3.0, {0, 1, 2}, {2.0, 1.0, 4.0}},
                                     {fj::RowType::Lte, 1.0, {0, 1, 2, 3}}};
constexpr double kCoverUb = 4.0;

// `nrow` is the rows of the model both harnesses were built on.
void check_same_search(Harness& a, Harness& b, size_t nrow = kRows.size()) {
    a.run(kSteps);
    b.run(kSteps);
    CHECK(a.solver.effort() == b.solver.effort());
    CHECK(a.solver.numWeightBumps() == b.solver.numWeightBumps());
    const auto nrows = static_cast<int>(nrow);
    for (int r = 0; r < nrows; ++r) {
        CHECK(a.solver.constraintWeight(r) == b.solver.constraintWeight(r));
    }
}

// Every column's marks now: the baseline a step's change is read against.
std::vector<Marks> marks_of(const Harness& h) {
    std::vector<Marks> marks;
    marks.reserve(h.start.size());
    const auto ncol = static_cast<int>(h.start.size());
    for (int col = 0; col < ncol; ++col) {
        marks.push_back(h.solver.tabuMarks(col));
    }
    return marks;
}

// Every column's value now.
std::vector<double> values_of(const Harness& h) {
    std::vector<double> values(h.start.size());
    const auto ncol = static_cast<int>(h.start.size());
    for (int col = 0; col < ncol; ++col) {
        values[col] = h.solver.incumbentValue(col);
    }
    return values;
}

double lhs_of(const Row& r, const std::vector<double>& x) {
    double lhs = 0.0;
    for (size_t k = 0; k < r.index.size(); ++k) {
        lhs += r.coefficient(k) * x[r.index[k]];
    }
    return lhs;
}

// A row's violation, as the solver's `Constraint::score` negated.
double violation_of(const Row& r, const std::vector<double>& x) {
    const double lhs = lhs_of(r, x);
    switch (r.sense) {
        case fj::RowType::Equal:
            return std::fabs(lhs - r.rhs);
        case fj::RowType::Lte:
            return std::max(0.0, lhs - r.rhs);
        case fj::RowType::Gte:
            return std::max(0.0, r.rhs - lhs);
    }
    return 0.0;
}

bool moved_up(const Marks& before, const Marks& after) {
    return after.lastIncrease != before.lastIncrease;
}
bool moved_down(const Marks& before, const Marks& after) {
    return after.lastDecrease != before.lastDecrease;
}

}  // namespace

TEST_CASE("move policy: the default policy is upstream's search, draw for draw",
          "[core][fj_move_policy]") {
    Harness upstream(kCost, kRows);
    Harness defaulted(kCost, kRows);
    defaulted.solver.setMovePolicy(Policy{});
    check_same_search(upstream, defaulted);
    // Lane 0, and every slot with the option off, take the default.
    CHECK(lane_move_policy(0, true, 7) == FjMovePolicy{});
    CHECK(lane_move_policy(kLanePeriod, false, 7) == FjMovePolicy{});
}

TEST_CASE(
    "move policy: a row-scan cap no row reaches, or degree balance with no hub, draws as "
    "upstream",
    "[core][fj_move_policy]") {
    Harness upstream(kCost, kRows);
    Harness capped(kCost, kRows);
    // 3 entries x mean degree 2 is below the cap, so nothing is skipped and
    // the scan starts at the row's first entry.
    capped.solver.setMovePolicy(Policy{.nnzSamples = 1000});
    check_same_search(upstream, capped);

    Harness upstream2(kCost, kRows);
    Harness balanced(kCost, kRows);
    balanced.solver.setMovePolicy(Policy{.degreeBalance = true});
    check_same_search(upstream2, balanced);
}

TEST_CASE("move policy: a tight row-scan cap changes the search", "[core][fj_move_policy]") {
    Harness upstream(kCost, kRows);
    Harness capped(kCost, kRows);
    capped.solver.setMovePolicy(Policy{.nnzSamples = 1});
    upstream.run(kSteps);
    capped.run(kSteps);
    CHECK(capped.solver.effort() != upstream.solver.effort());
}

TEST_CASE("move policy: a move marks its column for the tenure, its reverse for half",
          "[core][fj_move_policy]") {
    Harness h(kCost, kRows);
    // [6, 7): every tenure is 6.
    h.solver.setMovePolicy(Policy{.tabuTenureMin = 6, .tabuTenureMax = 7});
    h.run(kSteps);
    size_t moved = 0;
    const auto ncol = static_cast<int>(kCost.size());
    for (int col = 0; col < ncol; ++col) {
        const Marks m = h.solver.tabuMarks(col);
        const bool up = m.lastIncrease != SIZE_MAX;
        const bool down = m.lastDecrease != SIZE_MAX;
        if (!up && !down) {
            continue;
        }
        ++moved;
        const bool last_up = up && (!down || m.lastIncrease > m.lastDecrease);
        if (last_up) {
            CHECK(m.noDecreaseUntil == m.lastIncrease + 6);
            CHECK(m.noIncreaseUntil == m.lastIncrease + 3);
        } else {
            CHECK(m.noIncreaseUntil == m.lastDecrease + 6);
            CHECK(m.noDecreaseUntil == m.lastDecrease + 3);
        }
    }
    CHECK(moved > 0);
}

TEST_CASE("move policy: tenures are drawn half-open from the policy's range",
          "[core][fj_move_policy]") {
    Harness h(kCost, kRows);
    h.solver.setMovePolicy(Policy{.tabuTenureMin = 3, .tabuTenureMax = 13});
    std::vector<Marks> before = marks_of(h);
    std::set<size_t> tenures;
    const auto ncol = static_cast<int>(kCost.size());
    h.run(kSteps, [&] {
        for (int col = 0; col < ncol; ++col) {
            const Marks now = h.solver.tabuMarks(col);
            if (moved_up(before[col], now)) {
                tenures.insert(now.noDecreaseUntil - now.lastIncrease);
            } else if (moved_down(before[col], now)) {
                tenures.insert(now.noIncreaseUntil - now.lastDecrease);
            }
            before[col] = now;
        }
    });
    REQUIRE(tenures.size() > 1);
    CHECK(*tenures.begin() >= 3);
    CHECK(*tenures.rbegin() <= 12);
}

TEST_CASE("move policy: no good-column step takes a move its column's tabu forbids",
          "[core][fj_move_policy]") {
    // `kRows` without its row no point satisfies, which leaves the search
    // almost no improving move: the weight bumps then make good columns.
    const std::vector<Row> rows(kRows.begin(), kRows.end() - 1);
    Harness h(kCost, rows);
    h.solver.setMovePolicy(Policy{.tabuTenureMin = 4, .tabuTenureMax = 5});
    const auto ncol = static_cast<int>(kCost.size());
    std::vector<Marks> before = marks_of(h);
    size_t bumps = 0;
    size_t checked = 0;
    h.run(kSteps, [&] {
        // Between two callbacks the solver ran one step, at the clock now.
        const size_t clock = h.solver.currentMoveClock();
        const bool local_minimum = h.solver.numWeightBumps() != bumps;
        bumps = h.solver.numWeightBumps();
        for (int col = 0; col < ncol; ++col) {
            const Marks now = h.solver.tabuMarks(col);
            if (!local_minimum) {
                if (moved_up(before[col], now)) {
                    CHECK(clock >= before[col].noIncreaseUntil);
                    ++checked;
                } else if (moved_down(before[col], now)) {
                    CHECK(clock >= before[col].noDecreaseUntil);
                    ++checked;
                }
            }
            before[col] = now;
        }
    });
    CHECK(checked > 50);
}

TEST_CASE("move policy: the good-column sample is the violated or satisfied size",
          "[core][fj_move_policy]") {
    // Row 0 holds at the zero start; row 1 does not.
    Harness h({0.0, 0.0}, {{fj::RowType::Lte, 1.0, {0, 1}}, {fj::RowType::Gte, 1.0, {0, 1}}});
    CHECK(h.solver.goodSampleSize() == 25);
    h.solver.setMovePolicy(Policy{.violatedSamples = 40, .satisfiedSamples = 7});
    // One search, to the first feasible point, one move away: a second
    // `solve` that does not resume needs a `resetSearch` first.
    size_t calls = 0;
    size_t at_start = 0;
    h.solver.solve(h.start.data(), [&](fj::FJStatus status) {
        if (++calls == 1) {
            at_start = h.solver.goodSampleSize();
        }
        return status.solution != nullptr || calls > 100 ? fj::CallbackControlFlow::Terminate
                                                         : fj::CallbackControlFlow::Continue;
    });
    CHECK(at_start == 40);
    CHECK(h.solver.goodSampleSize() == 7);
}

TEST_CASE("move policy: degree balance changes the search on a hub column",
          "[core][fj_move_policy]") {
    // Column 0 is in every one of 600 rows `x0 + x_i >= 1`, far above the
    // cap of 512; its cost keeps it at 0 against them.
    std::vector<double> cost(601, 1.0);
    cost[0] = 1000.0;
    std::vector<Row> rows;
    for (int i = 1; i <= 600; ++i) {
        rows.push_back({fj::RowType::Gte, 1.0, {0, i}});
    }
    Harness upstream(cost, rows);
    Harness balanced(cost, rows);
    balanced.solver.setMovePolicy(Policy{.degreeBalance = true});
    upstream.run(kSteps);
    balanced.run(kSteps);
    CHECK((balanced.solver.effort() != upstream.solver.effort() ||
           balanced.solver.numWeightBumps() != upstream.solver.numWeightBumps()));
}

TEST_CASE("move policy: the lane table is cuOpt's", "[core][fj_move_policy]") {
    constexpr uint64_t kSeed = 12345;
    for (size_t lane = 1; lane < kLanePeriod; ++lane) {
        const FjMovePolicy p = lane_move_policy(lane, false, kSeed);
        CAPTURE(lane);
        CHECK(p.tabu_min == kLaneTabuMin[lane % 8]);
        CHECK(p.tabu_max == kLaneTabuMax[lane % 8]);
        CHECK(p.degree_balance == (lane == 5));
        // cuOpt's kick table, written as `apply_lane_diversification`
        // computes it, overrides and lanes 6 and 7's reset included (#380).
        constexpr std::array<size_t, 8> kBase = {40, 80, 150, 25, 60, 120, 200, 90};
        const size_t policy = lane % 8;
        size_t interval = 0;
        if (lane >= 8) {
            interval = kBase[policy];
        } else if (policy == 1 || policy == 5) {
            interval = kBase[policy] / 2;
        }
        bool directed = lane == 7;
        for (const auto& [l, v] : {std::pair<size_t, size_t>{2, 35}, {8, 25}, {12, 20}, {11, 40}}) {
            if (lane == l) {
                directed = true;
                interval = v;
            }
        }
        if (lane == 6 || lane == 7) {
            directed = false;
            interval = 0;
        }
        CHECK(p.kick_interval == interval);
        CHECK(p.kick_vars == 3 + (lane % 3));
        CHECK(p.directed_kick == directed);
        // cuOpt's `restart` and `degrade` tables by `lane % 8` (#381).
        constexpr std::array<size_t, 8> kRestart = {250, 130, 400, 250, 130, 500, 350, 250};
        constexpr std::array<double, 8> kDegrade = {1.12, 1.04, 1.20, 1.12, 1.06, 1.25, 1.15, 1.12};
        CHECK(p.restore_window == kRestart[policy]);
        CHECK(p.restore_degrade == kDegrade[policy]);
        // cuOpt's `perturb_interval` draw (#382).
        CHECK(p.perturb_interval >= 10);
        CHECK(p.perturb_interval < 2001);
        // cuOpt's pair lift, on every lane but 0 (#398).
        CHECK(p.pair_lift);
        // cuOpt's `use_compound_repair`, on lanes 3, 5 and 11 (#399).
        CHECK(p.compound_repair == (lane == 3 || lane == 5 || lane == 11));
        // cuOpt's tight-row exchange, on every lane but 0 (#400).
        CHECK(p.tight_row_exchange);
        // cuOpt's move magnitude hold, on every lane but 0 (#405).
        CHECK(p.magnitude_limit == kStartMagnitudeLimit);
        // The slot's lane is what counts, and the draw is the seed's.
        CHECK(lane_move_policy(lane + kLanePeriod, false, kSeed) == p);
        const auto in = [](size_t v, SampleRange r) { return v >= r.lo && v < r.hi; };
        if (lane == 7 || lane == 8) {
            CHECK(p.violated_samples == 192);
            CHECK(p.satisfied_samples == 64);
            CHECK(p.nnz_samples == 100'000);
        } else if (lane == 11) {
            CHECK(in(p.violated_samples, kLane11ViolatedSamples));
            CHECK(in(p.satisfied_samples, kLane11SatisfiedSamples));
            CHECK(in(p.nnz_samples, kLaneNnzSamples));
        } else if (lane == 12) {
            CHECK(in(p.violated_samples, kLane12ViolatedSamples));
            CHECK(in(p.satisfied_samples, kLane12SatisfiedSamples));
            CHECK(in(p.nnz_samples, kLaneNnzSamples));
        } else {
            CHECK(in(p.violated_samples, kLaneViolatedSamples));
            CHECK(in(p.satisfied_samples, kLaneSatisfiedSamples));
            CHECK(in(p.nnz_samples, kLaneNnzSamples));
        }
    }
    // Lane 9 on an extreme hub: fixed sizes and degree balance; another lane
    // ignores the hub.
    const FjMovePolicy hub = lane_move_policy(9, true, kSeed);
    CHECK(hub.violated_samples == 8);
    CHECK(hub.satisfied_samples == 3);
    CHECK(hub.nnz_samples == 2000);
    CHECK(hub.degree_balance);
    CHECK(hub.directed_kick);
    CHECK(hub.kick_interval == 80);
    CHECK(hub.kick_vars == 3);
    CHECK(lane_move_policy(3, true, kSeed) == lane_move_policy(3, false, kSeed));
    // Lanes draw apart, and so do seeds.
    std::set<size_t> sizes;
    for (size_t lane = 1; lane < kLanePeriod; ++lane) {
        sizes.insert(lane_move_policy(lane, false, kSeed).nnz_samples);
    }
    CHECK(sizes.size() > 5);
    CHECK(lane_move_policy(3, false, kSeed) != lane_move_policy(3, false, kSeed + 1));
}

TEST_CASE("move policy: an extreme hub is a column above 512 and 64 times the mean",
          "[core][fj_move_policy]") {
    SilentLog log;
    // `hub_col_rows` rows `x0 + x_i >= 1` over a hub column and one other each.
    const auto star = [](HighsInt hub_col_rows) {
        HighsLp lp;
        lp.num_col_ = hub_col_rows + 1;
        lp.num_row_ = hub_col_rows;
        lp.col_cost_.assign(lp.num_col_, 1.0);
        lp.col_lower_.assign(lp.num_col_, 0.0);
        lp.col_upper_.assign(lp.num_col_, 1.0);
        lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
        lp.row_lower_.assign(lp.num_row_, 1.0);
        lp.row_upper_.assign(lp.num_row_, kHighsInf);
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.num_col_ = lp.num_col_;
        lp.a_matrix_.num_row_ = lp.num_row_;
        lp.a_matrix_.start_ = {0};
        for (HighsInt r = 0; r < hub_col_rows; ++r) {
            lp.a_matrix_.index_.push_back(r);
            lp.a_matrix_.value_.push_back(1.0);
        }
        lp.a_matrix_.start_.push_back(hub_col_rows);
        for (HighsInt c = 1; c <= hub_col_rows; ++c) {
            lp.a_matrix_.index_.push_back(c - 1);
            lp.a_matrix_.value_.push_back(1.0);
            lp.a_matrix_.start_.push_back(hub_col_rows + c);
        }
        return lp;
    };
    const HighsLp wide = star(600);
    const HighsLp narrow = star(500);
    const core_test::Setup hub(wide, log.options);
    const core_test::Setup no_hub(narrow, log.options);
    CHECK(extreme_hub_model(hub.problem));
    CHECK_FALSE(extreme_hub_model(no_hub.problem));
}

TEST_CASE("move policy: kicks fire on an infeasible search and change it",
          "[core][fj_move_policy]") {
    // `kRows` is never feasible, so every local minimum is in the infeasible
    // stretch and the count reaches each multiple of the interval (#380).
    Harness upstream(kCost, kRows);
    Harness random(kCost, kRows);
    Harness directed(kCost, kRows);
    random.solver.setMovePolicy(Policy{.kickInterval = 1, .kickVars = 3});
    directed.solver.setMovePolicy(Policy{.kickInterval = 1, .kickVars = 3, .directedKick = true});
    upstream.run(kSteps);
    random.run(kSteps);
    directed.run(kSteps);
    CHECK(upstream.solver.numKicks() == 0);
    CHECK(random.solver.numKicks() > 0);
    CHECK(directed.solver.numKicks() > 0);
    CHECK(random.solver.effort() != upstream.solver.effort());
    CHECK(directed.solver.effort() != random.solver.effort());
}

TEST_CASE("move policy: no kick after the search's first feasible point",
          "[core][fj_move_policy]") {
    // Eight queens: one per rank and file, at most one per diagonal.  It is
    // feasible, and the search stalls, and kicks, on its way there.
    constexpr int kN = 8;
    std::vector<Row> rows;
    for (int i = 0; i < kN; ++i) {
        Row rank{fj::RowType::Equal, 1.0, {}};
        Row file{fj::RowType::Equal, 1.0, {}};
        for (int j = 0; j < kN; ++j) {
            rank.index.push_back((i * kN) + j);
            file.index.push_back((j * kN) + i);
        }
        rows.push_back(rank);
        rows.push_back(file);
    }
    for (int d = 2 - kN; d <= kN - 2; ++d) {
        Row down{fj::RowType::Lte, 1.0, {}};
        Row up{fj::RowType::Lte, 1.0, {}};
        for (int i = 0; i < kN; ++i) {
            if (i - d >= 0 && i - d < kN) {
                down.index.push_back((i * kN) + i - d);
            }
            const int j = d + kN - 1 - i;  // i + j on the up diagonal
            if (j >= 0 && j < kN) {
                up.index.push_back((i * kN) + j);
            }
        }
        rows.push_back(down);
        rows.push_back(up);
    }
    Harness h(std::vector<double>(static_cast<size_t>(kN) * kN, 0.0), rows);
    h.solver.setMovePolicy(Policy{.kickInterval = 1, .kickVars = 3});
    std::optional<size_t> at_feasible;
    size_t calls = 0;
    h.solver.solve(h.start.data(), [&](fj::FJStatus status) {
        ++calls;
        if (status.solution != nullptr && !at_feasible) {
            at_feasible = h.solver.numKicks();
        }
        if (at_feasible) {
            CHECK(h.solver.numKicks() == *at_feasible);
        }
        return calls >= kSteps ? fj::CallbackControlFlow::Terminate
                               : fj::CallbackControlFlow::Continue;
    });
    REQUIRE(at_feasible.has_value());
    // The gate is reached: the search kicked before its feasible point.
    REQUIRE(at_feasible.value_or(0) > 0);
}

TEST_CASE("move policy: kicks fall on cuOpt's schedule", "[core][fj_move_policy]") {
    // An independent reading of `track_infeasible_checkpoint` on `kRows`,
    // never feasible: at each local minimum (a weight bump), from the point
    // the step started at, the total violation either improves on the best
    // (the count restarts) or, when the count before it is a positive
    // multiple of the interval, kicks; the count then goes up.
    constexpr size_t kInterval = 3;
    Harness h(kCost, kRows);
    h.solver.setMovePolicy(Policy{.kickInterval = kInterval, .kickVars = 2});
    std::vector<double> before = values_of(h);
    size_t bumps = 0;
    size_t count = 0;
    size_t expected = 0;
    size_t improvements = 0;
    double best = std::numeric_limits<double>::infinity();
    h.run(kSteps, [&] {
        const size_t now = h.solver.numWeightBumps();
        REQUIRE(now - bumps <= 1);
        if (now > bumps) {
            double severity = 0.0;
            for (const Row& r : kRows) {
                severity += violation_of(r, before);
            }
            REQUIRE(severity > 0.0);
            if (severity < best) {
                best = severity;
                count = 0;
                ++improvements;
            } else {
                if (count > 0 && count % kInterval == 0) {
                    ++expected;
                }
                ++count;
            }
        }
        bumps = now;
        CHECK(h.solver.numKicks() == expected);
        before = values_of(h);
    });
    CHECK(expected > 1);
    CHECK(improvements > 1);
}

TEST_CASE("move policy: a directed kick takes the column that best meets its row",
          "[core][fj_move_policy]") {
    // On `kCoverRows` every directed kick finds a column, and its choice is
    // checked against cuOpt's rule, recomputed from the point the step
    // started at.
    const std::vector<Row>& rows = kCoverRows;
    constexpr double kUb = kCoverUb;
    Harness h(kCoverCost, rows, kUb);
    h.solver.setMovePolicy(Policy{.kickInterval = 1, .kickVars = 3, .directedKick = true});
    std::vector<double> before = values_of(h);
    size_t seen = 0;
    h.run(kSteps, [&] {
        const size_t now = h.solver.numDirectedKicks();
        REQUIRE(now - seen <= 1);
        if (now > seen) {
            const fj::FeasibilityJumpSolver::DirectedKick kick = h.solver.lastDirectedKick();
            REQUIRE(kick.row < rows.size());
            const Row& r = rows[kick.row];
            REQUIRE(violation_of(r, before) > kTolerance);
            const double lacks = r.rhs - lhs_of(r, before);
            const double toward = lacks > 0.0 ? 1.0 : -1.0;
            double best_error = std::numeric_limits<double>::infinity();
            int best_var = -1;
            double best_value = 0.0;
            for (size_t k = 0; k < r.index.size(); ++k) {
                const double coeff = r.coefficient(k);
                const double old = before[r.index[k]];
                double value = old + (lacks / coeff);
                value = value > old ? std::ceil(value) : std::floor(value);
                value = std::clamp(value, 0.0, kUb);
                const double progress = toward * coeff * (value - old);
                if (progress <= kTolerance) {
                    continue;
                }
                const double error = std::fabs(progress - std::fabs(lacks));
                if (error < best_error) {
                    best_error = error;
                    best_var = r.index[k];
                    best_value = value;
                }
            }
            CHECK(std::cmp_equal(kick.var, best_var));
            CHECK(kick.from == before[kick.var]);
            CHECK(kick.to == best_value);
        }
        seen = now;
        before = values_of(h);
    });
    // Every kick here finds a column, so none falls back to a random one.
    CHECK(seen > 1);
    CHECK(h.solver.numKicks() == seen);
}

TEST_CASE("move policy: a reset search kicks as a fresh one", "[core][fj_move_policy]") {
    const Policy policy{.kickInterval = 2, .kickVars = 4, .directedKick = true};
    Harness fresh(kCost, kRows);
    Harness reused(kCost, kRows);
    fresh.solver.setMovePolicy(policy);
    reused.solver.setMovePolicy(policy);
    reused.run(kSteps / 2);
    reused.solver.resetWeights();
    reused.solver.resetSearch(0);
    CHECK(reused.solver.numKicks() == 0);
    CHECK(reused.solver.numDirectedKicks() == 0);
    CHECK(reused.solver.lastDirectedKick().var == UINT32_MAX);
    fresh.run(kSteps);
    reused.run(kSteps);
    CHECK(reused.solver.effort() == fresh.solver.effort());
    CHECK(reused.solver.numKicks() == fresh.solver.numKicks());
}

namespace {

// An independent reading of cuOpt's `track_infeasible_checkpoint` with the
// count raised before the exhausted-restores return (#381's recorded
// deviation), on a model never feasible.  `at_minimum` takes the total
// violation of the point a local minimum started at, and that point.
struct CheckpointReference {
    size_t kick_interval;
    size_t window;
    double degrade;
    size_t restart_window;  // 4 x window x min(4, 1 + nnz / 80000)

    double best = std::numeric_limits<double>::infinity();
    double checkpoint_severity = std::numeric_limits<double>::infinity();
    std::vector<double> snapshot;
    size_t count = 0;
    size_t streak = 0;
    size_t kicks = 0;
    size_t restores = 0;
    size_t restarts = 0;
    bool restored = false;
    // The checkpoint a restart cleared, and whether this minimum restarted.
    std::vector<double> restart_from;
    bool restarted = false;

    static constexpr size_t kMaxStreak = 20;
    static constexpr double kRefresh = 0.99;

    void clear_checkpoint() {
        snapshot.clear();
        best = std::numeric_limits<double>::infinity();
        checkpoint_severity = std::numeric_limits<double>::infinity();
        count = 0;
    }

    void at_minimum(double severity, const std::vector<double>& point) {
        restored = false;
        restarted = false;
        if (severity < best) {
            best = severity;
            count = 0;
            streak = 0;
            if (severity < checkpoint_severity * kRefresh) {
                snapshot = point;
                checkpoint_severity = severity;
            }
            return;
        }
        if (kick_interval > 0 && count > 0 && count % kick_interval == 0) {
            ++kicks;
        }
        if (count >= restart_window && streak >= kMaxStreak) {
            ++restarts;
            restart_from = snapshot;
            restarted = true;
            clear_checkpoint();
            streak = 0;
            return;
        }
        ++count;
        if (streak >= kMaxStreak || count < window || severity <= best * degrade ||
            snapshot.empty()) {
            return;
        }
        ++restores;
        ++streak;
        count = 0;
        restored = true;
    }
};

}  // namespace

TEST_CASE("move policy: restores and restarts fall on cuOpt's schedule", "[core][fj_move_policy]") {
    // `kCoverRows` is never feasible, so every local minimum is before the
    // first feasible point, and its minima climb above the best often.  A
    // short window and no degrade slack reach the 20 restores and the
    // restart window (4 x 2 x 1 on 11 nonzeros) quickly.
    constexpr size_t kInterval = 3;
    constexpr size_t kWindow = 2;
    constexpr size_t kRestartSteps = 5 * kSteps;
    // Per kind (hard, soft): the columns a restart step left away from the
    // checkpoint it cleared, summed over restarts, and the restarts.
    std::array<size_t, 2> moved_off = {0, 0};
    std::array<size_t, 2> restarts = {0, 0};
    for (const bool soft : {false, true}) {
        CAPTURE(soft);
        Harness h(kCoverCost, kCoverRows, kCoverUb);
        h.solver.setMovePolicy(Policy{.kickInterval = kInterval,
                                      .kickVars = 2,
                                      .restoreWindow = kWindow,
                                      .restoreDegrade = 1.0,
                                      .softRestart = soft});
        CheckpointReference ref{.kick_interval = kInterval,
                                .window = kWindow,
                                .degrade = 1.0,
                                .restart_window = 4 * kWindow};
        std::vector<double> before = values_of(h);
        size_t bumps = 0;
        h.run(kRestartSteps, [&] {
            const size_t now = h.solver.numWeightBumps();
            REQUIRE(now - bumps <= 1);
            const std::vector<double> after = values_of(h);
            if (now > bumps) {
                double severity = 0.0;
                for (const Row& r : kCoverRows) {
                    severity += violation_of(r, before);
                }
                REQUIRE(severity > 0.0);
                ref.at_minimum(severity, before);
                if (ref.restored) {
                    // The step goes on from the checkpoint to one move.
                    size_t differ = 0;
                    for (size_t col = 0; col < after.size(); ++col) {
                        differ += after[col] != ref.snapshot[col] ? 1 : 0;
                    }
                    CHECK(differ <= 1);
                }
                if (ref.restarted) {
                    REQUIRE(ref.restart_from.size() == after.size());
                    for (size_t col = 0; col < after.size(); ++col) {
                        moved_off[soft ? 1 : 0] += after[col] != ref.restart_from[col] ? 1 : 0;
                    }
                }
            }
            bumps = now;
            CHECK(h.solver.numKicks() == ref.kicks);
            CHECK(h.solver.numRestores() == ref.restores);
            CHECK(h.solver.numRestarts() == ref.restarts);
            before = after;
        });
        CHECK(ref.kicks > 1);
        CHECK(ref.restores > CheckpointReference::kMaxStreak);
        CHECK(ref.restarts > 0);
        restarts[soft ? 1 : 0] = ref.restarts;
    }
    // A soft restart starts from the checkpoint and redraws a column with
    // probability 0.3, then the step moves at most one: on average at most
    // 0.3 of the columns plus one stay away from it.  A hard one redraws
    // every column, so it leaves more of them away.
    const auto mean = [&](size_t kind) {
        return static_cast<double>(moved_off[kind]) / static_cast<double>(restarts[kind]);
    };
    const auto ncol = static_cast<double>(kCoverCost.size());
    CHECK(mean(1) <= (0.3 * ncol) + 1.0);
    CHECK(mean(0) > mean(1));
}

TEST_CASE("move policy: a restore window alone tracks without kicking", "[core][fj_move_policy]") {
    Harness upstream(kCoverCost, kCoverRows, kCoverUb);
    Harness restoring(kCoverCost, kCoverRows, kCoverUb);
    restoring.solver.setMovePolicy(Policy{.restoreWindow = 2, .restoreDegrade = 1.0});
    upstream.run(kSteps);
    restoring.run(kSteps);
    CHECK(restoring.solver.numKicks() == 0);
    CHECK(restoring.solver.numRestores() > 0);
    CHECK(restoring.solver.effort() != upstream.solver.effort());
}

TEST_CASE("move policy: soft and hard restarts search apart", "[core][fj_move_policy]") {
    const Policy hard_policy{
        .kickInterval = 3, .kickVars = 3, .restoreWindow = 2, .restoreDegrade = 1.0};
    Policy soft_policy = hard_policy;
    soft_policy.softRestart = true;
    Harness hard(kCoverCost, kCoverRows, kCoverUb);
    Harness soft(kCoverCost, kCoverRows, kCoverUb);
    hard.solver.setMovePolicy(hard_policy);
    soft.solver.setMovePolicy(soft_policy);
    hard.run(5 * kSteps);
    soft.run(5 * kSteps);
    REQUIRE(hard.solver.numRestarts() > 0);
    REQUIRE(soft.solver.numRestarts() > 0);
    CHECK(hard.solver.effort() != soft.solver.effort());
}

TEST_CASE("move policy: a reset search restores as a fresh one", "[core][fj_move_policy]") {
    const Policy policy{.kickInterval = 3, .restoreWindow = 2, .restoreDegrade = 1.0};
    Harness fresh(kCoverCost, kCoverRows, kCoverUb);
    Harness reused(kCoverCost, kCoverRows, kCoverUb);
    fresh.solver.setMovePolicy(policy);
    reused.solver.setMovePolicy(policy);
    reused.run(kSteps);
    REQUIRE(reused.solver.numRestores() > 0);
    reused.solver.resetWeights();
    reused.solver.resetSearch(0);
    CHECK(reused.solver.numRestores() == 0);
    CHECK(reused.solver.numRestarts() == 0);
    fresh.run(kSteps);
    reused.run(kSteps);
    CHECK(reused.solver.effort() == fresh.solver.effort());
    CHECK(reused.solver.numRestores() == fresh.solver.numRestores());
    CHECK(reused.solver.numRestarts() == fresh.solver.numRestarts());
}

namespace {

// Twelve integers in [0, 3]: eight with a cost, pulled up against a
// capacity, and four without, two of which a row keeps off 0.  Feasible, and
// the search stalls at its feasible points (#382).
const std::vector<double> kKnapCost = {-3.0, -2.0, -4.0, -1.0, -5.0, -2.0,
                                       -3.0, -2.0, 0.0,  0.0,  0.0,  0.0};
const std::vector<Row> kKnapRows = {{fj::RowType::Lte,
                                     10.0,
                                     {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
                                     {3.0, 2.0, 4.0, 1.0, 5.0, 2.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0}},
                                    {fj::RowType::Gte, 1.0, {8, 9}}};
constexpr double kKnapUb = 3.0;

bool satisfies(const std::vector<Row>& rows, const std::vector<double>& x) {
    return std::ranges::all_of(rows,
                               [&](const Row& r) { return violation_of(r, x) <= kTolerance; });
}

}  // namespace

TEST_CASE("move policy: perturbations fall on cuOpt's schedule, from the best point",
          "[core][fj_move_policy]") {
    // An independent reading of `should_perturb` and `perturb`: a step that
    // selects at a point with no row violated, more than the interval after
    // the step that found the best or the last perturbation, perturbs; the
    // point it leaves is the best but for at most min(24, 2 + streak)
    // objective columns and the step's one move.
    constexpr size_t kInterval = 5;
    Harness h(kKnapCost, kKnapRows, kKnapUb);
    h.solver.setMovePolicy(Policy{.perturbInterval = kInterval});
    std::vector<double> best;
    std::vector<double> before;
    std::optional<size_t> last_clock;
    size_t anchor = 0;
    size_t streak = 0;
    size_t perturbs = 0;
    size_t widest = 0;
    size_t max_streak = 0;
    size_t calls = 0;
    h.solver.solve(h.start.data(), [&](fj::FJStatus status) {
        ++calls;
        const size_t clock = h.solver.currentMoveClock();
        const std::vector<double> now = values_of(h);
        if (last_clock && clock != *last_clock) {
            // Step `clock` selected at `before` and left `now`.
            REQUIRE(clock == *last_clock + 1);
            const bool due = satisfies(kKnapRows, before) && clock - anchor > kInterval;
            const size_t n = h.solver.numPerturbs();
            CHECK(n == perturbs + (due ? 1 : 0));
            if (n > perturbs) {
                REQUIRE(best.size() == now.size());
                const size_t kick = std::min<size_t>(24, 2 + streak);
                size_t off = 0;
                size_t off_free = 0;
                for (size_t col = 0; col < now.size(); ++col) {
                    if (now[col] != best[col]) {
                        ++off;
                        off_free += kKnapCost[col] == 0.0 ? 1 : 0;
                    }
                }
                CHECK(off <= kick + 1);
                CHECK(off_free <= 1);
                widest = std::max(widest, off);
                anchor = clock;
                ++streak;
                max_streak = std::max(max_streak, streak);
            }
            perturbs = n;
        }
        if (status.solution != nullptr) {
            best = now;
            anchor = clock;
            streak = 0;
        }
        last_clock = clock;
        before = now;
        return calls >= kSteps ? fj::CallbackControlFlow::Terminate
                               : fj::CallbackControlFlow::Continue;
    });
    CHECK(perturbs > 2);
    // The streak widens the kick past `kPerturbVars` and the move.
    CHECK(max_streak > 2);
    CHECK(widest > 3);
}

TEST_CASE("move policy: restarts stop at the first feasible point while restores go on (#385)",
          "[core][fj_move_policy]") {
    // cuOpt runs its randomized restart only before the first feasible
    // point, and its checkpoint restore past it (#381).  `kCoverRows` with
    // the last cap loosened to 3 is feasible at one point, (0, 3, 0, 0), and
    // the objective pulls the search off it to local minima with the cover
    // row violated, many in a row: ungated, the restore streak runs out and
    // the restart fires past that point.  The shortest window and no degrade
    // slack restore at those minima often.
    const std::vector<Row> rows = {{fj::RowType::Gte, 5.0, {0, 1, 2, 3}, {1.0, 2.0, 3.0, 0.5}},
                                   {fj::RowType::Lte, 3.0, {0, 1, 2}, {2.0, 1.0, 4.0}},
                                   {fj::RowType::Lte, 3.0, {0, 1, 2, 3}}};
    Harness h(kCoverCost, rows, kCoverUb);
    h.solver.setMovePolicy(Policy{.restoreWindow = 1, .restoreDegrade = 1.0});
    std::optional<size_t> restarts_at_first;
    size_t restores_at_first = 0;
    bool restarted_after = false;
    size_t calls = 0;
    h.solver.solve(h.start.data(), [&](fj::FJStatus status) {
        ++calls;
        if (status.solution != nullptr && !restarts_at_first) {
            restarts_at_first = h.solver.numRestarts();
            restores_at_first = h.solver.numRestores();
        }
        if (restarts_at_first && h.solver.numRestarts() != *restarts_at_first) {
            restarted_after = true;
        }
        return calls >= 5 * kSteps ? fj::CallbackControlFlow::Terminate
                                   : fj::CallbackControlFlow::Continue;
    });
    REQUIRE(restarts_at_first.has_value());
    CHECK_FALSE(restarted_after);
    CHECK(h.solver.numRestores() > restores_at_first);
}

TEST_CASE("move policy: no perturbation while a row is violated", "[core][fj_move_policy]") {
    // `kRows` is never feasible: the shortest interval leaves the search
    // upstream's, draw for draw.
    Harness upstream(kCost, kRows);
    Harness perturbing(kCost, kRows);
    perturbing.solver.setMovePolicy(Policy{.perturbInterval = 1});
    check_same_search(upstream, perturbing);
    CHECK(perturbing.solver.numPerturbs() == 0);
}

TEST_CASE("move policy: no interval is upstream's search on a feasible model",
          "[core][fj_move_policy]") {
    // `recordBest` runs at every new best: a policy with no interval keeps
    // no point and searches as no policy does, through the new bests the
    // infeasible `kRows` never reaches.
    Harness upstream(kKnapCost, kKnapRows, kKnapUb);
    Harness defaulted(kKnapCost, kKnapRows, kKnapUb);
    defaulted.solver.setMovePolicy(Policy{});
    check_same_search(upstream, defaulted, kKnapRows.size());
    CHECK(defaulted.solver.numPerturbs() == 0);
}

TEST_CASE("move policy: a perturbation step takes no exchange", "[core][fj_move_policy]") {
    // Eight binaries, all with a cost, three of the first six on (an exact-k
    // row, one exchange group) under a capacity: feasible, with stalls, and
    // a local minimum often has an exchange to take.
    const std::vector<double> cost = {-3.0, -1.0, -4.0, -2.0, -5.0, -1.0, -2.0, -3.0};
    const std::vector<Row> rows = {{fj::RowType::Equal, 3.0, {0, 1, 2, 3, 4, 5}},
                                   {fj::RowType::Lte,
                                    9.0,
                                    {0, 1, 2, 3, 4, 5, 6, 7},
                                    {2.0, 1.0, 3.0, 2.0, 4.0, 1.0, 3.0, 2.0}}};
    Harness h(cost, rows);
    h.solver.setExchangeGroups({0, 6}, {0, 1, 2, 3, 4, 5});
    h.solver.setMovePolicy(Policy{.perturbInterval = 3});
    size_t perturbs = 0;
    size_t exchanges = 0;
    size_t shared = 0;
    h.run(kSteps, [&] {
        const size_t p = h.solver.numPerturbs();
        const size_t e = h.solver.numExchangeMoves();
        shared += p > perturbs && e > exchanges ? 1 : 0;
        perturbs = p;
        exchanges = e;
    });
    CHECK(perturbs > 0);
    CHECK(exchanges > 0);
    CHECK(shared == 0);
}

TEST_CASE("move policy: a feasible stall perturbs and changes the search",
          "[core][fj_move_policy]") {
    Harness upstream(kKnapCost, kKnapRows, kKnapUb);
    Harness perturbing(kKnapCost, kKnapRows, kKnapUb);
    perturbing.solver.setMovePolicy(Policy{.perturbInterval = 10});
    upstream.run(kSteps);
    perturbing.run(kSteps);
    CHECK(upstream.solver.numPerturbs() == 0);
    CHECK(perturbing.solver.numPerturbs() > 0);
    CHECK(perturbing.solver.effort() != upstream.solver.effort());
}

TEST_CASE("move policy: a reset search perturbs as a fresh one", "[core][fj_move_policy]") {
    const Policy policy{.perturbInterval = 5};
    Harness fresh(kKnapCost, kKnapRows, kKnapUb);
    Harness reused(kKnapCost, kKnapRows, kKnapUb);
    fresh.solver.setMovePolicy(policy);
    reused.solver.setMovePolicy(policy);
    reused.run(kSteps);
    REQUIRE(reused.solver.numPerturbs() > 0);
    reused.solver.resetWeights();
    reused.solver.resetSearch(0);
    CHECK(reused.solver.numPerturbs() == 0);
    fresh.run(kSteps);
    reused.run(kSteps);
    CHECK(reused.solver.effort() == fresh.solver.effort());
    CHECK(reused.solver.numPerturbs() == fresh.solver.numPerturbs());
}

namespace {

// Eight binaries in four pairs, `x[2k] <= x[2k + 1]`, under a cap of two
// pairs: an even column pays to come on, its odd partner costs to.  Feasible
// at 0, and no single flip from a feasible point improves the objective and
// keeps every row: an even column alone breaks its pair row, an odd one
// alone only costs.  The pair (2k, 2k + 1) does both (#398).
const std::vector<double> kPairCost = {-3.0, 1.0, -4.0, 1.0, -2.0, 1.0, -5.0, 1.0};
const std::vector<Row> kPairRows = {{fj::RowType::Lte, 0.0, {0, 1}, {1.0, -1.0}},
                                    {fj::RowType::Lte, 0.0, {2, 3}, {1.0, -1.0}},
                                    {fj::RowType::Lte, 0.0, {4, 5}, {1.0, -1.0}},
                                    {fj::RowType::Lte, 0.0, {6, 7}, {1.0, -1.0}},
                                    {fj::RowType::Lte, 4.0, {0, 1, 2, 3, 4, 5, 6, 7}}};

double objective_of(const std::vector<double>& cost, const std::vector<double>& x) {
    double z = 0.0;
    for (size_t col = 0; col < x.size(); ++col) {
        z += cost[col] * x[col];
    }
    return z;
}

}  // namespace

TEST_CASE("move policy: a pair lift flips two columns of a row, feasible to feasible",
          "[core][fj_move_policy]") {
    // An independent reading of `find_lift_2opt_move`: a step that applied a
    // pair lift selected at a point with no row violated and left a point
    // with none, two binary columns flipped, sharing a row, and the
    // objective strictly lower.
    Harness h(kPairCost, kPairRows);
    h.solver.setMovePolicy(Policy{.pairLift = true});
    std::vector<double> before;
    std::optional<size_t> last_clock;
    size_t lifts = 0;
    size_t calls = 0;
    h.solver.solve(h.start.data(), [&](fj::FJStatus) {
        ++calls;
        const size_t clock = h.solver.currentMoveClock();
        const std::vector<double> now = values_of(h);
        if (last_clock && clock != *last_clock) {
            REQUIRE(clock == *last_clock + 1);
            const size_t n = h.solver.numPairLifts();
            CHECK(n <= lifts + 1);
            if (n > lifts) {
                CHECK(satisfies(kPairRows, before));
                CHECK(satisfies(kPairRows, now));
                std::vector<int> flipped;
                for (size_t col = 0; col < now.size(); ++col) {
                    if (now[col] != before[col]) {
                        CHECK(std::fabs(now[col] - before[col]) == 1.0);
                        flipped.push_back(static_cast<int>(col));
                    }
                }
                REQUIRE(flipped.size() == 2);
                CHECK(std::ranges::any_of(kPairRows, [&](const Row& r) {
                    return std::ranges::count(r.index, flipped[0]) == 1 &&
                           std::ranges::count(r.index, flipped[1]) == 1;
                }));
                CHECK(objective_of(kPairCost, now) < objective_of(kPairCost, before));
            }
            lifts = n;
        }
        last_clock = clock;
        before = now;
        return calls >= kSteps ? fj::CallbackControlFlow::Terminate
                               : fj::CallbackControlFlow::Continue;
    });
    CHECK(lifts > 0);
}

TEST_CASE("move policy: no pair lift while a row is violated", "[core][fj_move_policy]") {
    // `kRows` is never feasible: the pair lift leaves the search upstream's,
    // draw for draw.
    Harness upstream(kCost, kRows);
    Harness lifting(kCost, kRows);
    lifting.solver.setMovePolicy(Policy{.pairLift = true});
    check_same_search(upstream, lifting);
    CHECK(lifting.solver.numPairLifts() == 0);
}

TEST_CASE("move policy: a pair lift changes the search on a feasible model",
          "[core][fj_move_policy]") {
    Harness upstream(kPairCost, kPairRows);
    Harness defaulted(kPairCost, kPairRows);
    Harness lifting(kPairCost, kPairRows);
    defaulted.solver.setMovePolicy(Policy{});
    lifting.solver.setMovePolicy(Policy{.pairLift = true});
    check_same_search(upstream, defaulted, kPairRows.size());
    CHECK(defaulted.solver.numPairLifts() == 0);
    lifting.run(kSteps);
    CHECK(lifting.solver.numPairLifts() > 0);
    CHECK(lifting.solver.effort() != upstream.solver.effort());
}

TEST_CASE("move policy: a reset search pair-lifts as a fresh one", "[core][fj_move_policy]") {
    const Policy policy{.pairLift = true};
    Harness fresh(kPairCost, kPairRows);
    Harness reused(kPairCost, kPairRows);
    fresh.solver.setMovePolicy(policy);
    reused.solver.setMovePolicy(policy);
    reused.run(kSteps);
    REQUIRE(reused.solver.numPairLifts() > 0);
    reused.solver.resetWeights();
    reused.solver.resetSearch(0);
    CHECK(reused.solver.numPairLifts() == 0);
    fresh.run(kSteps);
    reused.run(kSteps);
    CHECK(reused.solver.effort() == fresh.solver.effort());
    CHECK(reused.solver.numPairLifts() == fresh.solver.numPairLifts());
}

namespace {

// The rows' violations weighted by the solver's current row weights.
double weighted_violation(const Harness& h, const std::vector<Row>& rows,
                          const std::vector<double>& x) {
    double total = 0.0;
    for (size_t r = 0; r < rows.size(); ++r) {
        total += h.solver.constraintWeight(static_cast<int>(r)) * violation_of(rows[r], x);
    }
    return total;
}

// Runs `kSteps` callbacks under `policy` with the compound repair on, and
// checks, independently of the solver's code, each step that applied one:
// it started with a row violated, moved exactly two columns, one of them in
// a row violated before, and lowered the weighted violation (these models
// are never feasible, so the objective weight stays 0 and the pair's score
// is that drop).  The weights a step's repair scored with are those after
// its local minimum's bump, which are the ones read after the step.
// Returns the repairs applied.
size_t check_compound_repairs(const std::vector<double>& cost, const std::vector<Row>& rows,
                              double ub, Policy policy) {
    Harness h(cost, rows, ub);
    policy.compoundRepair = true;
    h.solver.setMovePolicy(policy);
    std::vector<double> before;
    std::optional<size_t> last_clock;
    size_t repairs = 0;
    h.run(kSteps, [&] {
        const size_t clock = h.solver.currentMoveClock();
        const std::vector<double> now = values_of(h);
        if (last_clock && clock != *last_clock) {
            REQUIRE(clock == *last_clock + 1);
            const size_t n = h.solver.numCompoundRepairs();
            CHECK(n <= repairs + 1);
            if (n > repairs) {
                CHECK_FALSE(satisfies(rows, before));
                std::vector<int> moved;
                for (size_t col = 0; col < now.size(); ++col) {
                    if (now[col] != before[col]) {
                        moved.push_back(static_cast<int>(col));
                    }
                }
                REQUIRE(moved.size() == 2);
                CHECK(std::ranges::any_of(rows, [&](const Row& r) {
                    return violation_of(r, before) > kTolerance &&
                           (std::ranges::count(r.index, moved[0]) == 1 ||
                            std::ranges::count(r.index, moved[1]) == 1);
                }));
                CHECK(weighted_violation(h, rows, now) < weighted_violation(h, rows, before));
            }
            repairs = n;
        }
        last_clock = clock;
        before = now;
    });
    return repairs;
}

}  // namespace

TEST_CASE("move policy: a compound repair moves two columns and lowers the weighted violation",
          "[core][fj_move_policy]") {
    const Policy tabu{.tabuTenureMin = 4, .tabuTenureMax = 10};
    for (const Policy& policy : {Policy{}, tabu}) {
        CAPTURE(policy.tabuTenureMax);
        CHECK(check_compound_repairs(kCost, kRows, 1.0, policy) > 0);
        CHECK(check_compound_repairs(kCoverCost, kCoverRows, kCoverUb, policy) > 0);
    }
}

TEST_CASE("move policy: a compound repair changes the search on an infeasible model",
          "[core][fj_move_policy]") {
    Harness upstream(kCoverCost, kCoverRows, kCoverUb);
    Harness defaulted(kCoverCost, kCoverRows, kCoverUb);
    Harness repairing(kCoverCost, kCoverRows, kCoverUb);
    defaulted.solver.setMovePolicy(Policy{});
    repairing.solver.setMovePolicy(Policy{.compoundRepair = true});
    check_same_search(upstream, defaulted, kCoverRows.size());
    CHECK(defaulted.solver.numCompoundRepairs() == 0);
    repairing.run(kSteps);
    CHECK(repairing.solver.numCompoundRepairs() > 0);
    CHECK(repairing.solver.effort() != upstream.solver.effort());
}

TEST_CASE("move policy: a reset search compound-repairs as a fresh one", "[core][fj_move_policy]") {
    const Policy policy{.compoundRepair = true};
    Harness fresh(kCoverCost, kCoverRows, kCoverUb);
    Harness reused(kCoverCost, kCoverRows, kCoverUb);
    fresh.solver.setMovePolicy(policy);
    reused.solver.setMovePolicy(policy);
    reused.run(kSteps);
    REQUIRE(reused.solver.numCompoundRepairs() > 0);
    reused.solver.resetWeights();
    reused.solver.resetSearch(0);
    CHECK(reused.solver.numCompoundRepairs() == 0);
    fresh.run(kSteps);
    reused.run(kSteps);
    CHECK(reused.solver.effort() == fresh.solver.effort());
    CHECK(reused.solver.numCompoundRepairs() == fresh.solver.numCompoundRepairs());
}

namespace {

// Integers in [0, `kTightUb`] in four rows of two, each held tight at every
// feasible point that pays (two equalities, a `<=` the objective presses up
// against, a `>=` it presses down against), the column with the larger cost
// in its row the worse.  From a feasible point, a single move breaks its row
// or worsens the objective; stepping the worse column by 1 and its partner
// by what keeps the row's activity improves it (#400).
const std::vector<double> kTightCost = {2.0, 1.0, -1.0, -3.0, -1.0, -3.0, 2.0, 3.0};
const std::vector<Row> kTightRows = {{fj::RowType::Equal, 3.0, {0, 1}},
                                     {fj::RowType::Equal, 3.0, {2, 3}},
                                     {fj::RowType::Lte, 4.0, {4, 5}, {1.0, 2.0}},
                                     {fj::RowType::Gte, 2.0, {6, 7}}};
constexpr double kTightUb = 3.0;

// The same model as the adapter writes it (`FjWorker::add_rows`) with
// `mip_heuristic_fj_native_equal` off: each
// equality a `>=` then a `<=` over the same entries, and the `<=` row a
// ranged one, `1 <= x4 + 2 x5 <= 4`, tight on its `<=` half only.
const std::vector<Row> kSplitTightRows = {{fj::RowType::Gte, 3.0, {0, 1}},
                                          {fj::RowType::Lte, 3.0, {0, 1}},
                                          {fj::RowType::Gte, 3.0, {2, 3}},
                                          {fj::RowType::Lte, 3.0, {2, 3}},
                                          {fj::RowType::Gte, 1.0, {4, 5}, {1.0, 2.0}},
                                          {fj::RowType::Lte, 4.0, {4, 5}, {1.0, 2.0}},
                                          {fj::RowType::Gte, 2.0, {6, 7}}};
// The two equalities alone, as the adapter writes them by default
// (`mip_heuristic_fj_native_equal`): an exchange there is found only on an
// `Equal` row.
const std::vector<double> kEqualCost = {2.0, 1.0, -1.0, -3.0};
const std::vector<Row> kEqualRows = {kTightRows[0], kTightRows[1]};
// That ranged row alone: an exchange there is found only through its `<=`
// half.
const std::vector<double> kRangedCost = {-1.0, -3.0};
const std::vector<Row> kRangedRows = {{fj::RowType::Gte, 1.0, {0, 1}, {1.0, 2.0}},
                                      {fj::RowType::Lte, 4.0, {0, 1}, {1.0, 2.0}}};

// Runs `kSteps` callbacks under `policy` with the tight-row exchange on,
// and checks, independently of the solver's code, each step that applied
// one: it started with no row violated, moved exactly two columns, one by
// exactly 1, both in a row that was tight before and has the same activity
// after, and lowered the objective.  With `allow_clamp`, the activity may
// move when a column lands on a bound: a helper whose target lies past its
// bound is clamped there, as cuOpt's, which a ranged row tight on its `>=`
// half meets.  Returns the exchanges applied.
size_t check_tight_row_exchanges(const std::vector<double>& cost, const std::vector<Row>& rows,
                                 Policy policy, bool allow_clamp = false) {
    Harness h(cost, rows, kTightUb);
    policy.tightRowExchange = true;
    h.solver.setMovePolicy(policy);
    std::vector<double> before;
    std::optional<size_t> last_clock;
    size_t exchanges = 0;
    h.run(kSteps, [&] {
        const size_t clock = h.solver.currentMoveClock();
        const std::vector<double> now = values_of(h);
        if (last_clock && clock != *last_clock) {
            REQUIRE(clock == *last_clock + 1);
            const size_t n = h.solver.numTightRowExchanges();
            CHECK(n <= exchanges + 1);
            if (n > exchanges) {
                CHECK(satisfies(rows, before));
                std::vector<int> moved;
                for (size_t col = 0; col < now.size(); ++col) {
                    if (now[col] != before[col]) {
                        moved.push_back(static_cast<int>(col));
                    }
                }
                REQUIRE(moved.size() == 2);
                CHECK(std::ranges::any_of(
                    moved, [&](int col) { return std::fabs(now[col] - before[col]) == 1.0; }));
                CHECK(std::ranges::any_of(rows, [&](const Row& r) {
                    return std::ranges::count(r.index, moved[0]) == 1 &&
                           std::ranges::count(r.index, moved[1]) == 1 &&
                           std::fabs(lhs_of(r, before) - r.rhs) <= kTolerance &&
                           (std::fabs(lhs_of(r, now) - lhs_of(r, before)) <= kTolerance ||
                            (allow_clamp && std::ranges::any_of(moved, [&](int col) {
                                 return now[col] == 0.0 || now[col] == kTightUb;
                             })));
                }));
                CHECK(objective_of(cost, now) < objective_of(cost, before));
            }
            exchanges = n;
        }
        last_clock = clock;
        before = now;
    });
    return exchanges;
}

}  // namespace

TEST_CASE("move policy: a tight-row exchange keeps a tight row's activity and lowers the objective",
          "[core][fj_move_policy]") {
    const Policy tabu{.tabuTenureMin = 4, .tabuTenureMax = 10};
    for (const Policy& policy : {Policy{}, tabu}) {
        CAPTURE(policy.tabuTenureMax);
        CHECK(check_tight_row_exchanges(kTightCost, kTightRows, policy) > 0);
        CHECK(check_tight_row_exchanges(kEqualCost, kEqualRows, policy) > 0);
        CHECK(check_tight_row_exchanges(kTightCost, kSplitTightRows, policy, true) > 0);
        CHECK(check_tight_row_exchanges(kRangedCost, kRangedRows, policy, true) > 0);
    }
}

TEST_CASE("move policy: no tight-row exchange while a row is violated", "[core][fj_move_policy]") {
    // `kRows` is never feasible: the exchange leaves the search upstream's,
    // draw for draw.
    Harness upstream(kCost, kRows);
    Harness exchanging(kCost, kRows);
    exchanging.solver.setMovePolicy(Policy{.tightRowExchange = true});
    check_same_search(upstream, exchanging);
    CHECK(exchanging.solver.numTightRowExchanges() == 0);
}

TEST_CASE("move policy: a tight-row exchange changes the search on a feasible model",
          "[core][fj_move_policy]") {
    Harness upstream(kTightCost, kTightRows, kTightUb);
    Harness defaulted(kTightCost, kTightRows, kTightUb);
    Harness exchanging(kTightCost, kTightRows, kTightUb);
    defaulted.solver.setMovePolicy(Policy{});
    exchanging.solver.setMovePolicy(Policy{.tightRowExchange = true});
    check_same_search(upstream, defaulted, kTightRows.size());
    CHECK(defaulted.solver.numTightRowExchanges() == 0);
    exchanging.run(kSteps);
    CHECK(exchanging.solver.numTightRowExchanges() > 0);
    CHECK(exchanging.solver.effort() != upstream.solver.effort());
}

namespace {

// Columns on `[0, 1e9]` (an integer, then a continuous one) and an integer
// on `[2e7, 1e9]`, wholly past `kStartMagnitudeLimit`, each in a row that
// wants it at 5e8 or more: an unheld jump lands each on 5e8 (#405).
constexpr double kFarUb = 1e9;
constexpr double kFarRhs = 5e8;
constexpr double kPastLb = 2e7;

struct FarHarness {
    SilentLog log;
    fj::FeasibilityJumpSolver solver{log.options, 0, kTolerance, kTolerance};
    std::vector<double> start = {0.0, 0.0, kPastLb};

    FarHarness() {
        solver.addVar(fj::VarType::Integer, 0.0, kFarUb, 0.0);
        solver.addVar(fj::VarType::Continuous, 0.0, kFarUb, 0.0);
        solver.addVar(fj::VarType::Integer, kPastLb, kFarUb, 0.0);
        for (int col = 0; col < 3; ++col) {
            const double one = 1.0;
            solver.addConstraint(fj::RowType::Gte, kFarRhs, 1, &col, &one, 0);
        }
        solver.setCallbackEffort(0);
    }

    // The largest value each column takes over `steps` callbacks, and
    // whether an integer column ever left an integer value.
    std::vector<double> run_max(size_t steps, bool& integral) {
        std::vector<double> top = start;
        integral = true;
        size_t calls = 0;
        solver.solve(start.data(), [&](fj::FJStatus) {
            ++calls;
            for (int col = 0; col < 3; ++col) {
                const double v = solver.incumbentValue(col);
                top[col] = std::max(top[col], v);
                if (col != 1 && v != std::round(v)) {
                    integral = false;
                }
            }
            return calls >= steps ? fj::CallbackControlFlow::Terminate
                                  : fj::CallbackControlFlow::Continue;
        });
        return top;
    }
};

}  // namespace

TEST_CASE("move policy: a magnitude hold keeps every move inside the limit",
          "[core][fj_move_policy]") {
    constexpr size_t kFarSteps = 200;
    bool integral = false;
    FarHarness upstream;
    const std::vector<double> free = upstream.run_max(kFarSteps, integral);
    // The test bites: unheld, both columns on [0, 1e9] pass the limit.
    REQUIRE(free[0] > kStartMagnitudeLimit);
    REQUIRE(free[1] > kStartMagnitudeLimit);

    FarHarness held;
    held.solver.setMovePolicy(Policy{.magnitudeLimit = kStartMagnitudeLimit});
    const std::vector<double> top = held.run_max(kFarSteps, integral);
    CHECK(integral);
    CHECK(top[0] == kStartMagnitudeLimit);
    CHECK(top[1] == kStartMagnitudeLimit);
    // A domain wholly past the limit keeps its bounds, as cuOpt's.
    CHECK(top[2] >= kFarRhs);
}

TEST_CASE("move policy: a magnitude hold no move reaches leaves the search upstream's",
          "[core][fj_move_policy]") {
    // `kRows` is binary: no move reaches 1e7, so the hold never binds.
    Harness upstream(kCost, kRows);
    Harness held(kCost, kRows);
    held.solver.setMovePolicy(Policy{.magnitudeLimit = kStartMagnitudeLimit});
    check_same_search(upstream, held);
}

TEST_CASE("move policy: a reset search tight-row-exchanges as a fresh one",
          "[core][fj_move_policy]") {
    const Policy policy{.tightRowExchange = true};
    Harness fresh(kTightCost, kTightRows, kTightUb);
    Harness reused(kTightCost, kTightRows, kTightUb);
    fresh.solver.setMovePolicy(policy);
    reused.solver.setMovePolicy(policy);
    reused.run(kSteps);
    REQUIRE(reused.solver.numTightRowExchanges() > 0);
    reused.solver.resetWeights();
    reused.solver.resetSearch(0);
    CHECK(reused.solver.numTightRowExchanges() == 0);
    fresh.run(kSteps);
    reused.run(kSteps);
    CHECK(reused.solver.effort() == fresh.solver.effort());
    CHECK(reused.solver.numTightRowExchanges() == fresh.solver.numTightRowExchanges());
}
