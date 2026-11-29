// cuOpt's fundamental-cycle pivot in HiGHS's vendored FeasibilityJump
// (#384): `FeasibilityJumpSolver::setNetworkBasis` as `apply_patch.cmake`
// inserts it, on a triangle network built by hand.
//
// Nodes A (supply 1), B (demand 1) and C.  Arc e0 A -> B, e1 A -> C and
// e2 C -> B, each a binary y_e (column e) opening a flow f_e (column 3 + e)
// of capacity 2.  The direct arc e0 has fixed cost 10, the path e1, e2
// fixed cost 1 an arc; no unit costs.  A pivot on the tree {e0, e1} with e2
// closed reroutes the unit by e1, e2 (objective 10 to 2); the reverse pivot
// on the tree {e1, e2} with e0 closed costs 8.

#include "io/HighsIO.h"
#include "mip/feasibilityjump.hh"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <vector>

namespace {

namespace fj = external_feasibilityjump;
using Basis = fj::FeasibilityJumpSolver::NetworkBasis;

constexpr double kTolerance = 1e-6;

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

constexpr int kA = 0;
constexpr int kB = 1;
constexpr int kC = 2;
constexpr double kCapacity = 2.0;
const std::vector<double> kFix = {10.0, 1.0, 1.0};
// The unit by e0 alone, and by e1 then e2.
const std::vector<double> kDirect = {1, 0, 0, 1, 0, 0};
const std::vector<double> kPath = {0, 1, 1, 0, 1, 1};

struct Network {
    SilentLog log;
    fj::FeasibilityJumpSolver solver{log.options, 0, kTolerance, kTolerance};
    std::vector<double> start;

    explicit Network(const std::vector<double>& x) : start(x) {
        for (const double f : kFix) {
            solver.addVar(fj::VarType::Integer, 0.0, 1.0, f);
        }
        for (int e = 0; e < 3; ++e) {
            solver.addVar(fj::VarType::Continuous, 0.0, kCapacity, 0.0);
        }
        for (int e = 0; e < 3; ++e) {
            const std::vector<int> index = {3 + e, e};
            const std::vector<double> value = {1.0, -kCapacity};
            solver.addConstraint(fj::RowType::Lte, 0.0, 2, index.data(), value.data(), 0);
        }
        const auto node = [&](double rhs, std::vector<int> index, std::vector<double> value) {
            solver.addConstraint(fj::RowType::Equal, rhs, static_cast<int>(index.size()),
                                 index.data(), value.data(), 0);
        };
        node(-1.0, {3, 4}, {-1.0, -1.0});  // A: out e0, out e1
        node(1.0, {3, 5}, {1.0, 1.0});     // B: in e0, in e2
        node(0.0, {4, 5}, {1.0, -1.0});    // C: in e1, out e2
        solver.setCallbackEffort(0);
    }

    static Basis basis(const std::vector<int>& tree) {
        Basis b;
        b.arcs = {{.binary = 0,
                   .flow = 3,
                   .source = kA,
                   .target = kB,
                   .capacity = kCapacity,
                   .fix = kFix[0],
                   .unit = 0.0},
                  {.binary = 1,
                   .flow = 4,
                   .source = kA,
                   .target = kC,
                   .capacity = kCapacity,
                   .fix = kFix[1],
                   .unit = 0.0},
                  {.binary = 2,
                   .flow = 5,
                   .source = kC,
                   .target = kB,
                   .capacity = kCapacity,
                   .fix = kFix[2],
                   .unit = 0.0}};
        b.inTree.assign(3, 0);
        for (const int e : tree) {
            b.inTree[e] = 1;
        }
        b.adjacencyStart = {0, 2, 4, 6};
        b.adjacency = {0, 1, 0, 2, 1, 2};
        for (int e = 0; e < 3; ++e) {
            if (b.inTree[e] == 0) {
                b.closedArcs.push_back(e);
            }
        }
        return b;
    }

    // Runs to the first step after the start was found feasible, the step
    // whose top follows the first pivot's; true if it got there.
    bool run_past_first_step() {
        bool seen_solution = false;
        bool reached = false;
        solver.solve(start.data(), [&](fj::FJStatus status) {
            if (status.solution != nullptr) {
                seen_solution = true;
                return fj::CallbackControlFlow::Continue;
            }
            if (seen_solution) {
                reached = true;
                return fj::CallbackControlFlow::Terminate;
            }
            return fj::CallbackControlFlow::Continue;
        });
        return reached;
    }

    [[nodiscard]] double objective() const {
        double sum = 0.0;
        for (int e = 0; e < 3; ++e) {
            sum += kFix[e] * solver.incumbentValue(e);
        }
        return sum;
    }
};

}  // namespace

TEST_CASE("network pivot: an improving pivot reroutes the flow and swaps the tree",
          "[core][fj_network_pivot]") {
    Network n(kDirect);
    // Tree {e0, e1}: e1, shut at flow 0, keeps C in the tree's component.
    n.solver.setNetworkBasis(Network::basis({0, 1}), 0.0);
    REQUIRE(n.run_past_first_step());
    CHECK(n.solver.numPivots() == 1);
    CHECK(n.solver.incumbentValue(0) == 0.0);
    CHECK(n.solver.incumbentValue(1) == 1.0);
    CHECK(n.solver.incumbentValue(2) == 1.0);
    CHECK(n.solver.incumbentValue(3) == 0.0);
    CHECK(n.solver.incumbentValue(4) == 1.0);
    CHECK(n.solver.incumbentValue(5) == 1.0);
    CHECK(n.objective() == 2.0);
    CHECK_FALSE(n.solver.arcInTree(0));
    CHECK(n.solver.arcInTree(1));
    CHECK(n.solver.arcInTree(2));
}

TEST_CASE("network pivot: a dearer pivot is refused cold and taken hot",
          "[core][fj_network_pivot]") {
    Network cold(kPath);
    cold.solver.setNetworkBasis(Network::basis({1, 2}), 0.0);
    REQUIRE(cold.run_past_first_step());
    CHECK(cold.solver.numPivots() == 0);
    CHECK(cold.solver.arcInTree(1));
    CHECK(cold.solver.arcInTree(2));
    CHECK_FALSE(cold.solver.arcInTree(0));

    // At a temperature this high, exp(-8 / T) is 1 to the double's last
    // bits, and the draw below it.
    Network hot(kPath);
    hot.solver.setNetworkBasis(Network::basis({1, 2}), 1e12);
    REQUIRE(hot.run_past_first_step());
    CHECK(hot.solver.numPivots() == 1);
    CHECK(hot.solver.arcInTree(0));
    // e1 is the first path arc driven to 0: it leaves.
    CHECK_FALSE(hot.solver.arcInTree(1));
    CHECK(hot.solver.arcInTree(2));
    CHECK(hot.objective() == 10.0);
}

TEST_CASE("network pivot: a cleared basis searches as one never set", "[core][fj_network_pivot]") {
    constexpr size_t kSteps = 2000;
    Network plain(kDirect);
    Network cleared(kDirect);
    cleared.solver.setNetworkBasis(Network::basis({0, 1}), 0.0);
    cleared.solver.clearNetworkBasis();
    for (Network* n : {&plain, &cleared}) {
        size_t calls = 0;
        n->solver.solve(n->start.data(), [&](fj::FJStatus) {
            return ++calls >= kSteps ? fj::CallbackControlFlow::Terminate
                                     : fj::CallbackControlFlow::Continue;
        });
    }
    CHECK(cleared.solver.numPivots() == 0);
    CHECK(plain.solver.effort() == cleared.solver.effort());
    for (int col = 0; col < 6; ++col) {
        CHECK(plain.solver.incumbentValue(col) == cleared.solver.incumbentValue(col));
    }
}
