#include "fj_substitution.h"
#include "fj_worker.h"
#include "Highs.h"
#include "test_common.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

// ── FJ standalone: HiGHS dispatches FJ via fj::run ──

TEST_CASE("FJ standalone: flugpl", "[heuristic][fj]") {
    REQUIRE(solve_suite("flugpl.mps", "fj") == Catch::Approx(1201500.0).epsilon(1e-6));
}

// ── FJ personas (#206): behind `mip_heuristic_fj_personas`, default on ──

TEST_CASE("FJ personas: p0548 keeps its optimum and logs its row structure",
          "[heuristic][fj][fj_personas]") {
    const ScopedThreadPin pin;
    double objective = 0.0;
    const auto lines = solve_capturing_log(
        "p0548.mps",
        [](Highs& h) {
            select_heuristics(h, "fj");
            require_option(h, "mip_heuristic_fj_personas", true);
            require_option(h, "log_dev_level", 3);
            // Lane 1 is the completion (#369) and lane 3 covering.
            require_option(h, "threads", 4);
        },
        [&](Highs& h) { h.getInfoValue("objective_function_value", objective); });
    CHECK(objective == Catch::Approx(8691.0).epsilon(1e-6));
    CHECK(log_contains(lines, "[FjPersonas] partitioning="));
}

TEST_CASE("FJ personas: a partitioning model gets a covering and an exact-k slot",
          "[heuristic][fj][fj_personas]") {
    // issue-2095 keeps 23 `= 1` binary rows through presolve: partitioning,
    // so exact-k, rows that bind from below.  Nine workers reach lane 8, the
    // exact-k lane; lane 3 is the one covering lane among them (#365).
    const ScopedThreadPin pin;
    const auto lines = solve_capturing_log("issue-2095.mps", [](Highs& h) {
        select_heuristics(h, "fj");
        require_option(h, "mip_heuristic_fj_personas", true);
        require_option(h, "log_dev_level", 3);
        require_option(h, "threads", 9);
        require_option(h, "mip_max_nodes", 1);
    });
    CHECK(log_contains(lines, "slots_covering=1 slots_exact_k=1"));
    // Lane 1 is the structural completion (#369); 11, 12 and 15 are past
    // nine workers.
    CHECK(log_contains(lines,
                       "slots_completion=1 slots_covering_completion=0 "
                       "slots_ambiguous_lock=0 slots_ordinal_midpoint=0"));
}

TEST_CASE("FJ exchange: a partitioning model gets an exchange slot without personas",
          "[heuristic][fj][fj_exchange]") {
    // The exchange (#218) needs the detection pass on its own: slot 1 of
    // four is cuOpt's first exchange lane, and the exact-k slot stays unset.
    const ScopedThreadPin pin;
    const auto lines = solve_capturing_log("issue-2095.mps", [](Highs& h) {
        select_heuristics(h, "fj");
        require_option(h, "mip_heuristic_fj_personas", false);
        require_option(h, "mip_heuristic_fj_exchange", true);
        require_option(h, "log_dev_level", 3);
        require_option(h, "threads", 4);
        require_option(h, "mip_max_nodes", 1);
    });
    CHECK(log_contains(lines, "slots_covering=0 slots_exact_k=0 slots_exchange=1"));
}

TEST_CASE("FJ personas and exchange: on by default, no detection pass with both off",
          "[heuristic][fj][fj_personas][fj_exchange]") {
    const ScopedThreadPin pin;
    const auto solve = [](bool off) {
        return solve_capturing_log("issue-2095.mps", [off](Highs& h) {
            select_heuristics(h, "fj");
            if (off) {
                require_option(h, "mip_heuristic_fj_personas", false);
                require_option(h, "mip_heuristic_fj_exchange", false);
            }
            require_option(h, "log_dev_level", 3);
            require_option(h, "threads", 4);
            require_option(h, "mip_max_nodes", 1);
        });
    };
    // Four workers: lane 1 the completion and an exchange lane, lane 3 covering.
    const auto on = solve(false);
    CHECK(log_contains(on, "slots_covering=1 slots_exact_k=0 slots_exchange=1"));
    const auto off = solve(true);
    CHECK(heuristic_reported_effort(off, "fj"));
    CHECK_FALSE(log_contains(off, "[FjPersonas]"));
}

// ── FJ native equality rows (#462): behind `mip_heuristic_fj_native_equal`, default on ──

TEST_CASE("FJ native equal: the option reaches the chain's workers", "[heuristic][fj]") {
    // Every model a run's workers built, by whether it kept equality rows
    // whole, and the fewest and most constraints of those a slot that
    // searches the model itself built.  Presolve off: egout's 43 equality
    // rows reach FJ as they are, so the option drops some.  A substituting
    // slot (`lane_substitutes`) is left out of the count: its reduced model
    // keeps an eliminated equality as a ranged row, two constraints, and can
    // empty a row, which FJ adds none for, and whether that slot reduces at
    // all, and how far its capped reduction gets, is timing.
    std::mutex mtx;
    size_t fewest = 0;
    size_t most = 0;
    size_t native_models = 0;
    size_t split_models = 0;
    FjWorker::set_weights_observer_for_test([&](const FjAppliedWeightsForTest& a) {
        std::scoped_lock lock(mtx);
        ++(a.native_equal ? native_models : split_models);
        if (a.slot >= 0 && lane_substitutes(static_cast<size_t>(a.slot))) {
            return;
        }
        const size_t n = a.constraint_side.size();
        fewest = most == 0 ? n : std::min(fewest, n);
        most = std::max(most, n);
    });
    // Cleared on a throw too, so no later case calls into this frame.
    struct Unhook {
        Unhook() = default;
        Unhook(const Unhook&) = delete;
        Unhook& operator=(const Unhook&) = delete;
        ~Unhook() { FjWorker::set_weights_observer_for_test({}); }
    } const unhook;
    // Off, on, and left at its default, which is on.
    std::vector<size_t> constraints;
    for (const std::optional<bool> native :
         {std::optional(false), std::optional(true), std::optional<bool>()}) {
        {
            std::scoped_lock lock(mtx);
            fewest = 0;
            most = 0;
            native_models = 0;
            split_models = 0;
        }
        double objective = 0.0;
        solve_capturing_log(
            "egout.mps",
            [native](Highs& h) {
                select_heuristics(h, "fj");
                require_option(h, "presolve", std::string("off"));
                if (native) {
                    require_option(h, "mip_heuristic_fj_native_equal", *native);
                }
            },
            [&](Highs& h) { h.getInfoValue("objective_function_value", objective); });
        CHECK(objective == Catch::Approx(568.1007).epsilon(1e-6));
        const std::scoped_lock lock(mtx);
        // Every worker of the run had the option's value.
        CHECK((native.value_or(true) ? split_models : native_models) == 0);
        // At least one slot searched the model itself, and all of them built
        // the same model.
        CHECK(most > 0);
        CHECK(fewest == most);
        constraints.push_back(most);
    }
    REQUIRE(constraints[0] > 0);
    CHECK(constraints[1] < constraints[0]);
    CHECK(constraints[2] == constraints[1]);
}
