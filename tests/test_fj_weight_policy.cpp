// cuOpt's per-lane weight policy in HiGHS's vendored FeasibilityJump (#366):
// `FeasibilityJumpSolver::setWeightPolicy` as `apply_patch.cmake` inserts it,
// and the lane table that sets it (`lane_weight_policy`).
//
// Most models hold a row no binary point satisfies, `x + y >= 3`, so every
// local minimum is a weight update on it and none ever reaches feasibility,
// beside a row that always holds, `x + z <= 5`, whose weight the test sets.
// Each test asserts the fixed point a knob drives the weights to, which no
// path of the search changes, rather than a trajectory.

#include "fj_personas.h"
#include "io/HighsIO.h"
#include "mip/feasibilityjump.hh"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {

namespace fj = external_feasibilityjump;
using Policy = fj::FeasibilityJumpSolver::WeightPolicy;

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
};

// A binary model with unit coefficients, and a solver over it.
struct Harness {
    SilentLog log;
    fj::FeasibilityJumpSolver solver{log.options, 0, kTolerance, kTolerance};
    std::vector<double> start;

    Harness(const std::vector<double>& cost, const std::vector<Row>& rows) {
        for (const double c : cost) {
            solver.addVar(fj::VarType::Integer, 0.0, 1.0, c);
        }
        for (const Row& r : rows) {
            const std::vector<double> value(r.index.size(), 1.0);
            solver.addConstraint(r.sense, r.rhs, static_cast<int>(r.index.size()), r.index.data(),
                                 value.data(), 0);
        }
        start.assign(cost.size(), 0.0);
        // A callback at every step that spends effort.
        solver.setCallbackEffort(0);
    }

    // Runs `steps` callbacks, or to the first feasible point if `to_feasible`.
    void run(size_t steps, bool to_feasible = false) {
        size_t calls = 0;
        solver.solve(start.data(), [&](fj::FJStatus status) {
            ++calls;
            const bool stop = calls >= steps || (to_feasible && status.solution != nullptr);
            return stop ? fj::CallbackControlFlow::Terminate : fj::CallbackControlFlow::Continue;
        });
    }
};

// Row 0, `x + y >= 3`, is never satisfied; row 1, `x + z <= 5`, always is.
const std::vector<Row> kStuck = {{fj::RowType::Gte, 3.0, {0, 1}}, {fj::RowType::Lte, 5.0, {0, 2}}};

constexpr size_t kSteps = 4000;

}  // namespace

TEST_CASE("weight policy: the default policy is upstream's search, draw for draw",
          "[core][fj_weight_policy]") {
    const std::vector<double> cost = {1.0, -2.0, 1.0};
    const std::vector<Row> rows = {{fj::RowType::Gte, 1.0, {0, 1}},
                                   {fj::RowType::Lte, 1.0, {1, 2}},
                                   {fj::RowType::Gte, 3.0, {0, 1}}};
    Harness upstream(cost, rows);
    Harness defaulted(cost, rows);
    defaulted.solver.setWeightPolicy(Policy{});
    upstream.run(kSteps);
    defaulted.run(kSteps);
    CHECK(defaulted.solver.effort() == upstream.solver.effort());
    CHECK(defaulted.solver.numWeightBumps() == upstream.solver.numWeightBumps());
    CHECK(defaulted.solver.currentObjectiveWeight() == upstream.solver.currentObjectiveWeight());
    for (int r = 0; r < 3; ++r) {
        CHECK(defaulted.solver.constraintWeight(r) == upstream.solver.constraintWeight(r));
    }
    // Lane 0, and every slot with the option off, take the default.
    CHECK(lane_weight_policy(0, true) == FjWeightPolicy{});
    CHECK(lane_weight_policy(kLanePeriod, false) == FjWeightPolicy{});
}

TEST_CASE("weight policy: smoothing replaces the update and drains satisfied rows to 0",
          "[core][fj_weight_policy]") {
    Harness h({0.0, 0.0, 0.0}, kStuck);
    h.solver.setWeightPolicy(Policy{.smoothingProbability = 1.0});
    h.solver.setConstraintWeight(1, 11.0);
    h.run(kSteps);
    REQUIRE(h.solver.numWeightBumps() > 11);
    // Every local minimum smoothed: the violated row was never bumped.
    CHECK(h.solver.constraintWeight(0) == 1.0);
    CHECK(h.solver.constraintWeight(1) == 0.0);
}

TEST_CASE("weight policy: SAPS bumps multiplicatively, capped, and smooths toward 1",
          "[core][fj_weight_policy]") {
    const auto saps_bump = [](double w) {
        return std::min(1.0e5, std::round(std::max(w + 1.0, kSapsMultiplier * w)));
    };
    SECTION("the bump") {
        for (const size_t steps : {size_t{40}, kSteps}) {
            Harness h({0.0, 0.0, 0.0}, kStuck);
            h.solver.setWeightPolicy(Policy{.sapsMultiplier = kSapsMultiplier});
            h.run(steps);
            double expected = 1.0;
            for (size_t b = 0; b < h.solver.numWeightBumps(); ++b) {
                expected = saps_bump(expected);
            }
            REQUIRE(h.solver.numWeightBumps() > 0);
            CHECK(h.solver.constraintWeight(0) == expected);
            CHECK(h.solver.constraintWeight(1) == 1.0);
        }
        // The long run reaches cuOpt's cap.
        Harness h({0.0, 0.0, 0.0}, kStuck);
        h.solver.setWeightPolicy(Policy{.sapsMultiplier = kSapsMultiplier});
        h.run(kSteps);
        CHECK(h.solver.constraintWeight(0) == 1.0e5);
    }
    SECTION("the smoothing") {
        Harness h({0.0, 0.0, 0.0}, kStuck);
        h.solver.setWeightPolicy(
            Policy{.smoothingProbability = 1.0, .sapsMultiplier = kSapsMultiplier});
        h.solver.setConstraintWeight(1, 11.0);
        h.run(kSteps);
        // cuOpt's rounding stops the pull at 3: round(2 * 0.8 + 1) = 3.
        double fixed = 11.0;
        for (int i = 0; i < 20; ++i) {
            fixed = std::max(1.0, std::round(((fixed - 1.0) * 0.8) + 1.0));
        }
        REQUIRE(fixed == 3.0);
        CHECK(h.solver.constraintWeight(0) == 1.0);
        CHECK(h.solver.constraintWeight(1) == fixed);
    }
}

TEST_CASE("weight policy: donation takes the bump from a satisfied neighbour, down to 1",
          "[core][fj_weight_policy]") {
    for (const bool donation : {false, true}) {
        Harness h({0.0, 0.0, 0.0}, kStuck);
        h.solver.setWeightPolicy(Policy{.donation = donation});
        h.solver.setConstraintWeight(1, 10.0);
        h.run(kSteps);
        const size_t bumps = h.solver.numWeightBumps();
        REQUIRE(bumps > 100);
        // The violated row gets its bump whoever pays for it.
        CHECK(h.solver.constraintWeight(0) == 1.0 + static_cast<double>(bumps));
        CHECK(h.solver.constraintWeight(1) == (donation ? 1.0 : 10.0));
    }
}

TEST_CASE("weight policy: the first feasible point raises the objective weight to its floor",
          "[core][fj_weight_policy]") {
    // min x + y over x + y >= 1: one move from all zeros is feasible.
    const std::vector<Row> cover = {{fj::RowType::Gte, 1.0, {0, 1}}};
    const auto weight_at_first_point = [&](const Policy& policy, std::vector<double> start) {
        Harness h({1.0, 1.0}, cover);
        h.start = std::move(start);
        h.solver.setWeightPolicy(policy);
        h.run(kSteps, /*to_feasible=*/true);
        return h.solver.currentObjectiveWeight();
    };
    const Policy floor8{.objectiveFloor = true, .objectiveWeightFloor = 8.0};
    CHECK(weight_at_first_point(Policy{}, {0.0, 0.0}) == 0.0);
    // Crossed: the floor plus cuOpt's bump, up to its cap.
    CHECK(weight_at_first_point(floor8, {0.0, 0.0}) == 12.0);
    CHECK(weight_at_first_point({.objectiveFloor = true, .objectiveWeightFloor = 62.0},
                                {0.0, 0.0}) == 64.0);
    // A feasible start: the floor alone.
    CHECK(weight_at_first_point(floor8, {1.0, 0.0}) == 8.0);

    // Costs of 1000: cuOpt's `obj_magnitude` is 1000, so every objective
    // weight of the policy is per 1000 of objective here.
    Harness scaled({1000.0, 1000.0}, cover);
    scaled.solver.setWeightPolicy(
        {.objectiveFloor = true, .objectiveWeightFloor = 8.0, .initialObjectiveWeight = 2.0});
    CHECK(scaled.solver.currentObjectiveWeight() == 2.0 / 1000.0);
    scaled.run(kSteps, /*to_feasible=*/true);
    CHECK(std::abs(scaled.solver.currentObjectiveWeight() - (12.0 / 1000.0)) < 1e-15);
}

TEST_CASE("weight policy: every improving feasible point bumps the objective weight again",
          "[core][fj_weight_policy]") {
    // min -x - y - z over x + y + z <= 3, from the feasible all-zeros start:
    // the start takes the floor alone, and each improving point after it
    // the floor's bump, as cuOpt's incumbent gate does.
    Harness h({-1.0, -1.0, -1.0}, {{fj::RowType::Lte, 3.0, {0, 1, 2}}});
    h.solver.setWeightPolicy({.objectiveFloor = true, .objectiveWeightFloor = 8.0});
    std::vector<double> weights;
    h.solver.solve(h.start.data(), [&](fj::FJStatus status) {
        if (status.solution != nullptr) {
            weights.push_back(h.solver.currentObjectiveWeight());
        }
        return weights.size() >= 3 ? fj::CallbackControlFlow::Terminate
                                   : fj::CallbackControlFlow::Continue;
    });
    CHECK(weights == std::vector<double>{8.0, 12.0, 16.0});
}

TEST_CASE("weight policy: a feasible start resumed before its first check gets the floor alone",
          "[core][fj_weight_policy]") {
    // The callback before step 0's incumbent check ends the first `solve`;
    // the resumed one still finds the start unmoved.
    Harness h({1.0, 1.0}, {{fj::RowType::Gte, 1.0, {0, 1}}});
    h.start = {1.0, 0.0};
    h.solver.setWeightPolicy({.objectiveFloor = true, .objectiveWeightFloor = 8.0});
    h.solver.solve(h.start.data(),
                   [](fj::FJStatus /*status*/) { return fj::CallbackControlFlow::Terminate; });
    REQUIRE(h.solver.currentObjectiveWeight() == 0.0);
    bool found = false;
    h.solver.solve(
        h.start.data(),
        [&](fj::FJStatus status) {
            found = found || status.solution != nullptr;
            return found ? fj::CallbackControlFlow::Terminate : fj::CallbackControlFlow::Continue;
        },
        /*resume=*/true);
    REQUIRE(found);
    CHECK(h.solver.currentObjectiveWeight() == 8.0);
}

TEST_CASE("weight policy: the initial objective weight starts every search",
          "[core][fj_weight_policy]") {
    const std::vector<Row> cover = {{fj::RowType::Gte, 1.0, {0, 1}}};
    Harness h({1.0, 1.0}, cover);
    h.solver.setWeightPolicy(
        {.objectiveFloor = true, .objectiveWeightFloor = 2.0, .initialObjectiveWeight = 4.0});
    CHECK(h.solver.currentObjectiveWeight() == 4.0);
    // No move from all zeros scores above 0 under pressure 4, but the local
    // minimum's fallback takes one; the weight is still 4 when it crosses,
    // and the crossing takes max(4, 2) + 4.
    h.run(kSteps, /*to_feasible=*/true);
    CHECK(h.solver.currentObjectiveWeight() == 8.0);
    h.solver.resetWeights();
    CHECK(h.solver.currentObjectiveWeight() == 4.0);
}

TEST_CASE("weight policy: smoothing decays the objective weight to the floor",
          "[core][fj_weight_policy]") {
    // max x over x + y <= 1, from the feasible all-zeros start: a feasible
    // local minimum at x = 1 raises the objective weight upstream's way,
    // and a smoothing there lowers it.
    const std::vector<Row> pack = {{fj::RowType::Lte, 1.0, {0, 1}}};
    for (const double smoothing : {0.0, 1.0}) {
        Harness h({-1.0, 0.0}, pack);
        h.solver.setWeightPolicy({.smoothingProbability = smoothing,
                                  .objectiveFloor = true,
                                  .objectiveWeightFloor = 8.0,
                                  .initialObjectiveWeight = 20.0});
        h.run(kSteps);
        REQUIRE(h.solver.numWeightBumps() > 12);
        if (smoothing > 0.0) {
            CHECK(h.solver.currentObjectiveWeight() == 8.0);
        } else {
            CHECK(h.solver.currentObjectiveWeight() > 20.0);
        }
    }
}

TEST_CASE("weight policy: the lane table is cuOpt's", "[core][fj_weight_policy]") {
    for (size_t slot = 1; slot < 2 * kLanePeriod; ++slot) {
        const size_t lane = slot % kLanePeriod;
        if (lane == 0) {
            continue;
        }
        const FjWeightPolicy p = lane_weight_policy(slot, false);
        CHECK(p.objective_floor);
        CHECK(p.smoothing == (lane == 6 ? kSapsSmoothingProbability : kLaneSmoothing[lane % 8]));
        CHECK(p.saps == (lane == 6 ? kSapsMultiplier : 0.0));
        CHECK(p.donation == (lane == 5 || lane == 13 || lane == 14));
        CHECK(p.initial_objective_weight == 0.0);
    }
    CHECK(lane_weight_policy(1, false).floor == 32.0);
    CHECK(lane_weight_policy(2, false).floor == 32.0);
    CHECK(lane_weight_policy(3, false).floor == 1.0);
    CHECK(lane_weight_policy(4, false).floor == 8.0);
    CHECK(lane_weight_policy(5, false).floor == 16.0);
    CHECK(lane_weight_policy(8, false).floor == 2.0);
    CHECK(lane_weight_policy(15, false).floor == 8.0);
    CHECK(lane_weight_policy(3, true).initial_objective_weight == 4.0);
    CHECK(lane_weight_policy(9, true).initial_objective_weight == 8.0);
    CHECK(lane_weight_policy(15, true).initial_objective_weight == 16.0);
    CHECK(lane_weight_policy(5, true).initial_objective_weight == 0.0);
}
