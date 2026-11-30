#include "heuristic_common.h"
#include "Highs.h"
#include "prop_engine.h"
#include "repair_walk.h"
#include "rng.h"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

// ===================================================================
// PropEngine unit tests
// ===================================================================

// Helper: build a small test model for PropEngine tests.
// 3 variables: x0 (binary), x1 (integer [0,5]), x2 (continuous [0,10])
// 2 constraints:
//   row 0: x0 + x1 >= 2   (row_lo=2, row_hi=inf)
//   row 1: x1 + x2 <= 8   (row_lo=-inf, row_hi=8)
namespace {
struct SmallModel {
    static constexpr HighsInt kNcol = 3;
    static constexpr HighsInt kNrow = 2;
    std::vector<HighsInt> ar_start = {0, 2, 4};
    std::vector<HighsInt> ar_index = {0, 1, 1, 2};
    std::vector<double> ar_value = {1.0, 1.0, 1.0, 1.0};
    std::vector<double> col_lb = {0.0, 0.0, 0.0};
    std::vector<double> col_ub = {1.0, 5.0, 10.0};
    std::array<double, 2> row_lo = {2.0, -kHighsInf};
    std::array<double, 2> row_hi = {kHighsInf, 8.0};
    std::vector<HighsVarType> integrality = {HighsVarType::kInteger, HighsVarType::kInteger,
                                             HighsVarType::kContinuous};
    CscMatrix csc;

    SmallModel() { csc = build_csc(kNcol, kNrow, ar_start, ar_index, ar_value); }

    PropEngine make_engine(double feastol = 1e-6) {
        return {kNcol,           kNrow,         ar_start.data(),    ar_index.data(),
                ar_value.data(), csc,           col_lb.data(),      col_ub.data(),
                row_lo.data(),   row_hi.data(), integrality.data(), feastol};
    }
};
}  // namespace

TEST_CASE("PropEngine: fix and propagate", "[prop-engine]") {
    SmallModel m;
    auto eng = m.make_engine();

    // Initial state: all variables unfixed with global bounds
    REQUIRE_FALSE(eng.var(0).fixed);
    REQUIRE(eng.var(1).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(1).ub == Catch::Approx(5.0));

    // Fix x0 = 0, propagate: row 0 (x0+x1 >= 2) forces x1 >= 2
    REQUIRE(eng.fix(0, 0.0));
    REQUIRE(eng.propagate(0) == PropResult::kFixpoint);
    REQUIRE(eng.var(0).fixed);
    REQUIRE(eng.var(0).val == Catch::Approx(0.0));
    REQUIRE(eng.var(1).lb >= 2.0 - 1e-6);

    // Fix x1 = 5, propagate: row 1 (x1+x2 <= 8) forces x2 <= 3
    REQUIRE(eng.fix(1, 5.0));
    REQUIRE(eng.propagate(1) == PropResult::kFixpoint);
    REQUIRE(eng.var(2).ub <= 3.0 + 1e-6);
}

TEST_CASE("PropEngine: backtrack restores state", "[prop-engine]") {
    SmallModel m;
    auto eng = m.make_engine();

    HighsInt vs_m = eng.vs_mark();
    HighsInt sol_m = eng.sol_mark();

    REQUIRE(eng.fix(0, 1.0));
    REQUIRE(eng.propagate(0) == PropResult::kFixpoint);
    REQUIRE(eng.var(0).fixed);

    eng.backtrack_to(vs_m, sol_m);
    REQUIRE_FALSE(eng.var(0).fixed);
    REQUIRE(eng.var(0).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(0).ub == Catch::Approx(1.0));
    REQUIRE(eng.var(1).lb == Catch::Approx(0.0));
}

TEST_CASE("PropEngine: tighten bounds and auto-fix", "[prop-engine]") {
    SmallModel m;
    auto eng = m.make_engine();

    REQUIRE(eng.tighten_lb(1, 3.0));
    REQUIRE(eng.var(1).lb >= 3.0 - 1e-6);
    REQUIRE(eng.var(1).ub == Catch::Approx(5.0));

    // Tighten ub to match lb — should auto-fix
    REQUIRE(eng.tighten_ub(1, 3.0));
    REQUIRE(eng.var(1).fixed);
    REQUIRE(eng.var(1).val == Catch::Approx(3.0));
}

TEST_CASE("PropEngine: infeasible propagation", "[prop-engine]") {
    SmallModel m;
    auto eng = m.make_engine();

    // Fix x0=0, tighten x1 ub to 1. Propagation from row 0 (x0+x1 >= 2)
    // tries to tighten x1 lb to 2, but ub is 1 → lb > ub → infeasible.
    REQUIRE(eng.fix(0, 0.0));
    REQUIRE(eng.tighten_ub(1, 1.0));
    REQUIRE(eng.propagate(0) == PropResult::kInfeasible);
}

TEST_CASE("PropEngine: reset clears state", "[prop-engine]") {
    SmallModel m;
    auto eng = m.make_engine();

    eng.fix(0, 1.0);
    static_cast<void>(eng.propagate(0));  // side effect only; verdict unused
    REQUIRE(eng.var(0).fixed);

    eng.reset();
    REQUIRE_FALSE(eng.var(0).fixed);
    REQUIRE(eng.var(0).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(0).ub == Catch::Approx(1.0));
    REQUIRE(eng.var(1).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(1).ub == Catch::Approx(5.0));
}

TEST_CASE("PropEngine: effort tracking", "[prop-engine]") {
    SmallModel m;
    auto eng = m.make_engine();

    size_t before = eng.effort();
    eng.fix(0, 1.0);
    static_cast<void>(eng.propagate(0));  // side effect only; verdict unused
    REQUIRE(eng.effort() > before);

    eng.add_effort(100);
    REQUIRE(eng.effort() >= before + 100);
}

// ===================================================================
// Reset-equivalence tests: a reset() engine must behave identically
// to a freshly-constructed one. These guard the per-worker PropEngine
// reuse path in FprScratch: if reset leaves any stale internal state
// (undo stacks, activity caches, PQ, worklist flags, effort counter),
// the second fpr_attempt call would silently miscompute or stall.
// ===================================================================

namespace {
// Capture the full observable state of a PropEngine so tests can compare
// "fresh construction" against "reset after a prior attempt".
struct EngineSnapshot {
    std::vector<VarState> vars;
    std::vector<double> solution;
    std::vector<double> min_activity;
    std::vector<double> max_activity;
    size_t effort;
    HighsInt vs_mark;
    HighsInt sol_mark;
    HighsInt act_mark;
    bool activities_initialized;
    bool pq_initialized;
    HighsInt pq_top;

    static EngineSnapshot of(const PropEngine& eng) {
        EngineSnapshot s;
        s.vars.reserve(eng.ncol());
        s.solution.reserve(eng.ncol());
        for (HighsInt j = 0; j < eng.ncol(); ++j) {
            s.vars.push_back(eng.var(j));
            s.solution.push_back(eng.sol(j));
        }
        s.activities_initialized = eng.activities_initialized();
        if (s.activities_initialized) {
            s.min_activity.reserve(eng.nrow());
            s.max_activity.reserve(eng.nrow());
            for (HighsInt i = 0; i < eng.nrow(); ++i) {
                s.min_activity.push_back(eng.row_min_activity(i));
                s.max_activity.push_back(eng.row_max_activity(i));
            }
        }
        s.effort = eng.effort();
        s.vs_mark = eng.vs_mark();
        s.sol_mark = eng.sol_mark();
        s.act_mark = eng.act_mark();
        s.pq_initialized = eng.pq_initialized();
        s.pq_top = eng.pq_initialized() ? eng.pq_top() : -1;
        return s;
    }
};

void require_snapshots_equal(const EngineSnapshot& a, const EngineSnapshot& b) {
    REQUIRE(a.vars.size() == b.vars.size());
    for (size_t j = 0; j < a.vars.size(); ++j) {
        INFO("var " << j);
        REQUIRE(a.vars[j].lb == Catch::Approx(b.vars[j].lb));
        REQUIRE(a.vars[j].ub == Catch::Approx(b.vars[j].ub));
        REQUIRE(a.vars[j].val == Catch::Approx(b.vars[j].val));
        REQUIRE(a.vars[j].fixed == b.vars[j].fixed);
    }
    REQUIRE(a.solution.size() == b.solution.size());
    for (size_t j = 0; j < a.solution.size(); ++j) {
        INFO("sol " << j);
        REQUIRE(a.solution[j] == Catch::Approx(b.solution[j]));
    }
    REQUIRE(a.activities_initialized == b.activities_initialized);
    REQUIRE(a.min_activity.size() == b.min_activity.size());
    REQUIRE(a.max_activity.size() == b.max_activity.size());
    for (size_t i = 0; i < a.min_activity.size(); ++i) {
        INFO("row " << i);
        REQUIRE(a.min_activity[i] == Catch::Approx(b.min_activity[i]));
        REQUIRE(a.max_activity[i] == Catch::Approx(b.max_activity[i]));
    }
    REQUIRE(a.effort == b.effort);
    REQUIRE(a.vs_mark == b.vs_mark);
    REQUIRE(a.sol_mark == b.sol_mark);
    REQUIRE(a.act_mark == b.act_mark);
    REQUIRE(a.pq_initialized == b.pq_initialized);
    REQUIRE(a.pq_top == b.pq_top);
}
}  // namespace

TEST_CASE("PropEngine: reset matches fresh construction (post-propagate)", "[prop-engine][reset]") {
    SmallModel m;

    // Baseline: a freshly constructed engine, nothing done yet.
    auto fresh = m.make_engine();
    auto fresh_snap = EngineSnapshot::of(fresh);

    // Second engine: exercise fix/propagate/backtrack, then reset.
    auto reused = m.make_engine();
    REQUIRE(reused.fix(0, 1.0));
    REQUIRE(reused.propagate(0) == PropResult::kFixpoint);
    REQUIRE(reused.fix(1, 4.0));
    REQUIRE(reused.propagate(1) == PropResult::kFixpoint);
    reused.add_effort(4242);
    reused.reset();

    auto reused_snap = EngineSnapshot::of(reused);
    require_snapshots_equal(fresh_snap, reused_snap);

    // Explicit check: effort must be zeroed (guards the Phase 1-2 DFS
    // gate `E.effort() < cfg.max_effort` in fpr_attempt).
    REQUIRE(reused.effort() == 0);
}

TEST_CASE("PropEngine: reset matches fresh construction (with activities + PQ)",
          "[prop-engine][reset]") {
    SmallModel m;

    auto fresh = m.make_engine();
    fresh.init_activities();
    fresh.init_domain_pq();
    auto fresh_snap = EngineSnapshot::of(fresh);

    auto reused = m.make_engine();
    reused.init_activities();
    reused.init_domain_pq();
    REQUIRE(reused.fix(0, 1.0));
    REQUIRE(reused.propagate(0) == PropResult::kFixpoint);
    REQUIRE(reused.fix(1, 3.0));
    REQUIRE(reused.propagate(1) == PropResult::kFixpoint);
    reused.reset();
    // Match the fresh-construction path: caller re-initialises the opt-in
    // activity/PQ machinery after reset.
    reused.init_activities();
    reused.init_domain_pq();

    auto reused_snap = EngineSnapshot::of(reused);
    require_snapshots_equal(fresh_snap, reused_snap);
}

TEST_CASE("PropEngine: reset matches fresh construction (post-infeasibility)",
          "[prop-engine][reset]") {
    SmallModel m;

    auto fresh = m.make_engine();
    auto fresh_snap = EngineSnapshot::of(fresh);

    auto reused = m.make_engine();
    // Drive to infeasibility: propagate marks prop_in_wl_ entries and
    // clears them on the infeasibility path; reset() must still leave
    // the engine in a pristine state.
    REQUIRE(reused.fix(0, 0.0));
    REQUIRE(reused.tighten_ub(1, 1.0));
    REQUIRE(reused.propagate(0) == PropResult::kInfeasible);
    reused.reset();

    auto reused_snap = EngineSnapshot::of(reused);
    require_snapshots_equal(fresh_snap, reused_snap);
}

TEST_CASE("PropEngine: reset allows fresh fix+propagate sequence", "[prop-engine][reset]") {
    SmallModel m;
    auto eng = m.make_engine();

    // Attempt 1: fix x0=1, propagate, then backtrack isn't needed — we test
    // that reset() itself fully restores the engine for a second attempt
    // that produces the *same* outcome as a fresh engine would.
    REQUIRE(eng.fix(0, 1.0));
    REQUIRE(eng.propagate(0) == PropResult::kFixpoint);
    // propagate should have touched x1 via row 0 (x0+x1 >= 2 with x0=1
    // forces x1 >= 1), so x1.lb should be tightened.
    REQUIRE(eng.var(1).lb >= 1.0 - 1e-6);

    // Capture the outcome for the "attempt 1" fix(0, 0) branch run on a
    // fresh engine, so we can compare the reset-then-attempt-2 path.
    SmallModel m2;
    auto fresh_run = m2.make_engine();
    REQUIRE(fresh_run.fix(0, 0.0));
    REQUIRE(fresh_run.propagate(0) == PropResult::kFixpoint);
    auto expected = EngineSnapshot::of(fresh_run);

    // Reset and run the alternative branch on the reused engine; it
    // must land on exactly the same state the fresh engine reached.
    eng.reset();
    REQUIRE(eng.fix(0, 0.0));
    REQUIRE(eng.propagate(0) == PropResult::kFixpoint);
    auto actual = EngineSnapshot::of(eng);

    // Full snapshot match: reset() zeroes prop_work_ and empties every
    // undo stack, so after the identical fix+propagate sequence the
    // reused engine must reach the same observable state as a fresh
    // engine — including effort, marks, and activity/PQ state.
    require_snapshots_equal(expected, actual);
    REQUIRE(actual.effort == expected.effort);
    REQUIRE(actual.vs_mark == expected.vs_mark);
    REQUIRE(actual.sol_mark == expected.sol_mark);
    REQUIRE(actual.act_mark == expected.act_mark);
}

// A-F2: direct assertion that reset() leaves prop_in_wl_ zeroed.
// The other reset tests only cover this transitively via the subsequent
// fix+propagate outcome.  If a future refactor left prop_worklist_
// non-empty on a propagate() early-exit path, this regression guard
// would fire on reset+reuse before any behaviour-visible miscompute.
TEST_CASE("PropEngine: reset leaves prop_worklist drained", "[prop-engine][reset]") {
    SmallModel m;
    auto eng = m.make_engine();

    // Drive propagate() on several rows so prop_worklist_ sees non-trivial
    // activity, then infeasibility to exercise the early-exit worklist
    // teardown path.
    REQUIRE(eng.fix(0, 0.0));
    REQUIRE(eng.tighten_ub(1, 1.0));
    REQUIRE(eng.propagate(0) == PropResult::kInfeasible);

    eng.reset();

    // Observable proxy for "prop_worklist_ empty + prop_in_wl_[*] == 0":
    // seed the worklist from a single var and propagate; if any stale row
    // flag survived reset, propagate would process it redundantly and the
    // effort counter would be non-zero even in the trivial no-deduction
    // case.  Fix x2 (continuous, not in any integer row) so propagate
    // does minimal real work; any effort above the single-var seed cost
    // indicates stale state.
    size_t baseline = eng.effort();
    REQUIRE(eng.fix(2, 5.0));
    REQUIRE(eng.propagate(2) == PropResult::kFixpoint);
    size_t delta = eng.effort() - baseline;
    // Fresh baseline: run the same sequence on a brand-new engine and
    // verify the reused engine didn't do extra work.
    auto fresh = m.make_engine();
    size_t fresh_baseline = fresh.effort();
    REQUIRE(fresh.fix(2, 5.0));
    REQUIRE(fresh.propagate(2) == PropResult::kFixpoint);
    size_t fresh_delta = fresh.effort() - fresh_baseline;
    REQUIRE(delta == fresh_delta);
}

// ===================================================================
// Budget exhaustion vs. infeasibility (issue #127).  A truncated AC-3
// fixpoint is sound but incomplete -- only a proven bound inconsistency
// (lb > ub on some row) is a verdict.  These tests drive `propagate()`
// to genuine budget exhaustion on a model that is actually feasible, and
// check the engine is left in exactly the state a caller relying on
// "not pruned" needs: a sound (non-infeasible) domain, and undo/reset
// consistency identical to every other early-exit path.
// ===================================================================

namespace {
// Two continuous variables, two rows: x - 2y >= 0, y - 2x >= 0.  Feasible
// at x = y = 0.  Processing row0 tightens y's ub to roughly half of x's
// current ub (Pass 2's `bound/a` derivation with row_lo=0), then
// `seed_worklist` re-adds row1 (which contains y); processing row1
// symmetrically halves x's ub and re-seeds row0.  Convergence to within
// feastol of 0 therefore takes on the order of log2(col_ub / feastol)
// row visits -- roughly 1000 here -- against an nnz of 4, so a single
// `propagate()` call is guaranteed to hit the `kPropagateBudgetPerNnz *
// nnz` = 400 budget (prop_engine.cpp) long before it would naturally
// reach a fixpoint. Neither bound ever tightens past the other's current
// value here (lb stays 0 throughout), so the model never comes close to
// lb > ub -- the run is genuinely budget-bound, not on the verge of
// infeasibility.
struct HalvingModel {
    static constexpr HighsInt kNcol = 2;
    static constexpr HighsInt kNrow = 2;
    std::vector<HighsInt> ar_start = {0, 2, 4};
    std::vector<HighsInt> ar_index = {0, 1, 1, 0};
    std::vector<double> ar_value = {1.0, -2.0, 1.0, -2.0};
    std::vector<double> col_lb = {0.0, 0.0};
    std::vector<double> col_ub = {1e300, 1e300};
    std::array<double, 2> row_lo = {0.0, 0.0};
    std::array<double, 2> row_hi = {kHighsInf, kHighsInf};
    std::vector<HighsVarType> integrality = {HighsVarType::kContinuous, HighsVarType::kContinuous};
    CscMatrix csc;

    HalvingModel() { csc = build_csc(kNcol, kNrow, ar_start, ar_index, ar_value); }

    PropEngine make_engine(double feastol = 1e-6) {
        return {kNcol,           kNrow,         ar_start.data(),    ar_index.data(),
                ar_value.data(), csc,           col_lb.data(),      col_ub.data(),
                row_lo.data(),   row_hi.data(), integrality.data(), feastol};
    }
};
}  // namespace

TEST_CASE("PropEngine: budget exhaustion is sound but incomplete, not infeasibility",
          "[prop-engine][budget]") {
    HalvingModel m;
    auto eng = m.make_engine();

    HighsInt vs_m = eng.vs_mark();
    HighsInt sol_m = eng.sol_mark();

    // Column 0 (x) is in both rows, so seeding it starts the cascade.
    eng.seed_worklist(0);
    PropResult result = eng.propagate(-1);

    REQUIRE(result == PropResult::kBudgetExhausted);
    // Genuinely exhausted (100 * nnz = 100 * 4 = 400), not a fluke early
    // return on the first row visited.
    REQUIRE(eng.effort() > 400);

    // Sound: both domains are still non-empty (lb <= ub). An infeasible
    // exit -- the other early-return path in propagate() -- is exactly
    // the case lb > ub on some row; this must not be that.
    REQUIRE(eng.var(0).lb <= eng.var(0).ub + eng.feastol());
    REQUIRE(eng.var(1).lb <= eng.var(1).ub + eng.feastol());
    // Neither variable was spuriously auto-fixed by the partial run.
    REQUIRE_FALSE(eng.var(0).fixed);
    REQUIRE_FALSE(eng.var(1).fixed);
    // Genuine partial progress happened (budget was actually spent doing
    // real deductions, not just counted and discarded).
    REQUIRE(eng.var(0).ub < 1e300);
    REQUIRE(eng.var(1).ub < 1e300);

    // Undo-stack consistency: a caller that continues past a
    // kBudgetExhausted node (rather than pruning it) must still be able
    // to backtrack cleanly through everything this call applied.
    eng.backtrack_to(vs_m, sol_m);
    REQUIRE(eng.var(0).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(0).ub == Catch::Approx(1e300));
    REQUIRE(eng.var(1).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(1).ub == Catch::Approx(1e300));
}

// ===================================================================
// Deadline expiry vs. budget exhaustion vs. infeasibility (issue #151).
//
// Before #151 the only way out of a slow fixpoint was the work cap, so
// the wall-clock deadline was only as tight as one whole `propagate()`
// call -- `kPropagateBudgetPerNnz * nnz` counted accesses, which grows
// with the model and grew tenfold when #127 raised that constant.  The
// fixpoint now polls the clock itself, on a cadence that is a constant
// in the same units.  The halving model above is the shape that made
// this reachable: it is the one construction here where a single call
// runs long enough for a clock to matter.
//
// No test in this file may depend on real elapsed time: an *already*
// expired deadline (a limit behind the timer's origin) is what makes
// these assertions exact rather than timing-dependent.
// ===================================================================

TEST_CASE("PropEngine: an expired deadline truncates the fixpoint, and is not infeasibility",
          "[prop-engine][deadline]") {
    HalvingModel m;
    auto eng = m.make_engine();

    // A fresh timer reads >= 0, so a limit of -1 s is unreachably past --
    // expired on the first poll, with no dependence on wall time.  Built
    // through `make_deadline`, the same constructor `deadline_of` uses.
    HighsTimer timer;
    eng.set_deadline(make_deadline(timer, -1.0));

    HighsInt vs_m = eng.vs_mark();
    HighsInt sol_m = eng.sol_mark();

    eng.seed_worklist(0);
    PropResult result = eng.propagate(-1);

    // The clock stopped it, and it is a truncation, not a verdict: this
    // model is feasible (x = y = 0) and reading the return as "prune"
    // would discard a feasible subtree, exactly as with kBudgetExhausted.
    REQUIRE(result == PropResult::kDeadlineExpired);
    REQUIRE(result != PropResult::kInfeasible);

    // Stopped by the clock rather than by the work cap: the poll cadence
    // (`kPropagateDeadlinePollWork` = 256 counted units) is below this
    // model's whole per-call budget (`kPropagateBudgetPerNnz * nnz` =
    // 100 * 4 = 400), which the identical un-armed call above exhausts.
    // This is the acceptance criterion in numbers -- the overrun is a
    // constant, and does not scale with `kPropagateBudgetPerNnz`.
    REQUIRE(eng.effort() > 0);
    REQUIRE(eng.effort() < 400);

    // Sound in exactly the sense kBudgetExhausted is: non-empty domains,
    // nothing spuriously fixed, real partial progress applied.
    REQUIRE(eng.var(0).lb <= eng.var(0).ub + eng.feastol());
    REQUIRE(eng.var(1).lb <= eng.var(1).ub + eng.feastol());
    REQUIRE_FALSE(eng.var(0).fixed);
    REQUIRE_FALSE(eng.var(1).fixed);
    REQUIRE(eng.var(0).ub < 1e300);

    // Undo-stack consistency: a caller that continues past this node
    // (rather than pruning it) must still backtrack cleanly.
    eng.backtrack_to(vs_m, sol_m);
    REQUIRE(eng.var(0).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(0).ub == Catch::Approx(1e300));
    REQUIRE(eng.var(1).lb == Catch::Approx(0.0));
    REQUIRE(eng.var(1).ub == Catch::Approx(1e300));
}

TEST_CASE("PropEngine: an unexpired deadline changes nothing", "[prop-engine][deadline]") {
    // The poll must not fire on a live limit -- otherwise every armed
    // fixpoint would truncate at the cadence and the work cap would
    // become unreachable.  kHighsInf collapses to a null timer inside
    // `make_deadline`; a large finite limit is the case that actually
    // exercises the clock read.
    HalvingModel m;
    auto eng = m.make_engine();
    HighsTimer timer;
    eng.set_deadline(make_deadline(timer, 1e30));

    eng.seed_worklist(0);
    REQUIRE(eng.propagate(-1) == PropResult::kBudgetExhausted);
    REQUIRE(eng.effort() > 400);
}

TEST_CASE("PropEngine: reset matches fresh construction (post-budget-exhaustion)",
          "[prop-engine][reset][budget]") {
    HalvingModel m;

    auto fresh = m.make_engine();
    auto fresh_snap = EngineSnapshot::of(fresh);

    auto reused = m.make_engine();
    reused.seed_worklist(0);
    REQUIRE(reused.propagate(-1) == PropResult::kBudgetExhausted);
    reused.reset();

    auto reused_snap = EngineSnapshot::of(reused);
    require_snapshots_equal(fresh_snap, reused_snap);
}

// Regression test for fpr_core.cpp's pointer-identity guard used when a
// persistent FprScratch is reused across two distinct HighsMipSolver
// instances.  A cached PropEngine holds observer pointers into the *first*
// problem's data; reusing it against the second problem would silently
// miscompute.  The guard must compare every problem-data pointer and
// re-emplace on mismatch.  This test replays the exact comparison logic
// against two different SmallModel instances and asserts mismatch is
// detected.
TEST_CASE("PropEngine: pointer-identity guard detects problem swap",
          "[prop-engine][reset][guard]") {
    SmallModel m1;
    SmallModel m2;  // independent storage — every .data() differs from m1

    auto eng1 = m1.make_engine();

    // Mirror the guard at src/fpr_core.cpp:123-130 and the parallel guard
    // in repair_search.cpp.  If any pointer comparison is accidentally
    // dropped in a future refactor, this assertion fails.
    auto matches = [](const PropEngine& eng, const SmallModel& m, double feastol) {
        return eng.ncol() == SmallModel::kNcol && eng.nrow() == SmallModel::kNrow &&
               eng.ar_start() == m.ar_start.data() && eng.ar_index() == m.ar_index.data() &&
               eng.ar_value() == m.ar_value.data() && eng.csc_start() == m.csc.col_start.data() &&
               eng.csc_row() == m.csc.col_row.data() && eng.csc_val() == m.csc.col_val.data() &&
               eng.col_lb() == m.col_lb.data() && eng.col_ub() == m.col_ub.data() &&
               eng.row_lo() == m.row_lo.data() && eng.row_hi() == m.row_hi.data() &&
               eng.integrality() == m.integrality.data() && eng.feastol() == feastol;
    };

    REQUIRE(matches(eng1, m1, 1e-6));
    REQUIRE_FALSE(matches(eng1, m2, 1e-6));

    // Each feastol component is covered too: a mismatch on feastol alone
    // must be detected even when all pointers still match the first model.
    REQUIRE_FALSE(matches(eng1, m1, 1e-9));
}

// #184: a row's cached activity is a finite sum plus a count of infinite
// contributions.  Before that, fixing a column with an infinite bound at a
// finite value computed `inf + (finite - inf)` and left the row NaN, which
// no `range_violated` comparison reports.
TEST_CASE("PropEngine: fixing a column with an infinite bound keeps row activity finite",
          "[prop-engine]") {
    // x0 integer [0, +inf), x1 continuous (-inf, +inf), x2 integer [0, 4].
    //   row 0: 2 x0 - x2 <= 10
    //   row 1: x0 + x1 >= 1
    const std::vector<HighsInt> ar_start = {0, 2, 4};
    const std::vector<HighsInt> ar_index = {0, 2, 0, 1};
    const std::vector<double> ar_value = {2.0, -1.0, 1.0, 1.0};
    const std::vector<double> col_lb = {0.0, -kHighsInf, 0.0};
    const std::vector<double> col_ub = {kHighsInf, kHighsInf, 4.0};
    const std::array<double, 2> row_lo = {-kHighsInf, 1.0};
    const std::array<double, 2> row_hi = {10.0, kHighsInf};
    const std::vector<HighsVarType> integrality = {
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger};
    const CscMatrix csc = build_csc(3, 2, ar_start, ar_index, ar_value);
    PropEngine eng(3, 2, ar_start.data(), ar_index.data(), ar_value.data(), csc, col_lb.data(),
                   col_ub.data(), row_lo.data(), row_hi.data(), integrality.data(), 1e-6);
    eng.init_activities();

    REQUIRE(eng.row_min_activity(0) == -4.0);
    REQUIRE(eng.row_max_activity(0) == kHighsInf);
    REQUIRE(eng.row_min_activity(1) == -kHighsInf);
    REQUIRE(eng.row_max_activity(1) == kHighsInf);

    const HighsInt vs_m = eng.vs_mark();
    const HighsInt sol_m = eng.sol_mark();
    const HighsInt act_m = eng.act_mark();

    // The bounding-box value #174 fixes a half-bounded integer at.
    REQUIRE(eng.fix(0, 1e5));
    REQUIRE(eng.row_min_activity(0) == 2e5 - 4.0);
    REQUIRE(eng.row_max_activity(0) == 2e5);
    // Row 1 keeps x1's two infinite contributions: still unbounded, not NaN.
    REQUIRE(eng.row_min_activity(1) == -kHighsInf);
    REQUIRE(eng.row_max_activity(1) == kHighsInf);
    // The repair's violation measure sees row 0 now.
    size_t effort = 0;
    REQUIRE(any_violated_row_in_column(eng, 0, effort));

    // Fixing x1 too leaves row 1 finite.
    REQUIRE(eng.fix(1, -3.0));
    REQUIRE(eng.row_min_activity(1) == 1e5 - 3.0);
    REQUIRE(eng.row_max_activity(1) == 1e5 - 3.0);

    // Backtracking restores every activity exactly, infinities included.
    eng.backtrack_to(vs_m, sol_m, act_m);
    REQUIRE(eng.row_min_activity(0) == -4.0);
    REQUIRE(eng.row_max_activity(0) == kHighsInf);
    REQUIRE(eng.row_min_activity(1) == -kHighsInf);
    REQUIRE(eng.row_max_activity(1) == kHighsInf);

    // And the restored counts are live: fixing in the other order lands on the
    // same values, through a row with only x0's upper bound left infinite.
    REQUIRE(eng.fix(1, -3.0));
    REQUIRE(eng.row_min_activity(1) == -3.0);
    REQUIRE(eng.row_max_activity(1) == kHighsInf);
    REQUIRE(eng.fix(0, 1e5));
    REQUIRE(eng.row_min_activity(1) == 1e5 - 3.0);
    REQUIRE(eng.row_max_activity(1) == 1e5 - 3.0);
    REQUIRE(eng.row_max_activity(0) == 2e5);

    // Propagation's path: a bound tightened from infinite to finite on a
    // column that stays unfixed, and back on backtrack.
    eng.backtrack_to(vs_m, sol_m, act_m);
    REQUIRE(eng.tighten_ub(0, 7.0));
    REQUIRE_FALSE(eng.var(0).fixed);
    REQUIRE(eng.row_max_activity(0) == 14.0);
    REQUIRE(eng.row_max_activity(1) == kHighsInf);
    REQUIRE(eng.tighten_lb(1, -2.0));
    REQUIRE(eng.tighten_ub(1, 5.0));
    REQUIRE(eng.row_min_activity(1) == -2.0);
    REQUIRE(eng.row_max_activity(1) == 12.0);
    eng.backtrack_to(vs_m, sol_m, act_m);
    REQUIRE(eng.row_max_activity(0) == kHighsInf);
    REQUIRE(eng.row_min_activity(1) == -kHighsInf);
    REQUIRE(eng.row_max_activity(1) == kHighsInf);
}

// A stored zero coefficient on a column with an infinite bound contributes
// nothing: `0 * inf` is NaN, and the core's `make_problem` keeps explicit zeros.
TEST_CASE("PropEngine: a zero coefficient on an unbounded column leaves activity finite",
          "[prop-engine]") {
    // x0 continuous (-inf, +inf) with a stored 0, x1 integer [0, 3].
    //   row 0: 0 x0 + x1 <= 2
    const std::vector<HighsInt> ar_start = {0, 2};
    const std::vector<HighsInt> ar_index = {0, 1};
    const std::vector<double> ar_value = {0.0, 1.0};
    const std::vector<double> col_lb = {-kHighsInf, 0.0};
    const std::vector<double> col_ub = {kHighsInf, 3.0};
    const std::array<double, 1> row_lo = {-kHighsInf};
    const std::array<double, 1> row_hi = {2.0};
    const std::vector<HighsVarType> integrality = {HighsVarType::kContinuous,
                                                   HighsVarType::kInteger};
    const CscMatrix csc = build_csc(2, 1, ar_start, ar_index, ar_value);
    PropEngine eng(2, 1, ar_start.data(), ar_index.data(), ar_value.data(), csc, col_lb.data(),
                   col_ub.data(), row_lo.data(), row_hi.data(), integrality.data(), 1e-6);
    eng.init_activities();
    REQUIRE(eng.row_min_activity(0) == 0.0);
    REQUIRE(eng.row_max_activity(0) == 3.0);
    REQUIRE(eng.fix(0, 4.0));
    REQUIRE(eng.fix(1, 3.0));
    REQUIRE(eng.row_min_activity(0) == 3.0);
    REQUIRE(eng.row_max_activity(0) == 3.0);
}

// ===================================================================
// The sorted row (#415): an upper-bounded row read as a prefix against its
// maintained activity.  The reference is an engine on the same rows that
// scans it in full.
// ===================================================================
namespace {
// Random integer data: row 0 the sorted row (a cost row, negative entries
// included), two more rows over a few columns each.  With `unbounded`, column
// 1 has an infinite upper bound and column 2 an infinite lower one; the last
// three are continuous.
struct SortedRowModel {
    static constexpr HighsInt kNcol = 9;
    static constexpr HighsInt kNrow = 3;
    std::vector<HighsInt> ar_start, ar_index;
    std::vector<double> ar_value, col_lb, col_ub, row_lo, row_hi;
    std::vector<HighsVarType> integrality;
    CscMatrix csc;

    SortedRowModel(Rng& rng, double cut, bool unbounded) {
        const auto draw = [&](int lo, int hi) {
            return static_cast<double>(std::uniform_int_distribution<int>(lo, hi)(rng));
        };
        std::vector<double> cost(kNcol);
        for (HighsInt j = 0; j < kNcol; ++j) {
            cost[j] = draw(1, 6) * (draw(0, 1) == 0 ? -1.0 : 1.0);
            col_lb.push_back(unbounded && j == 2 ? -kHighsInf : draw(-2, 0));
            col_ub.push_back(unbounded && j == 1 ? kHighsInf : draw(1, 4));
            integrality.push_back(j < kNcol - 3 ? HighsVarType::kInteger
                                                : HighsVarType::kContinuous);
        }
        std::vector<HighsInt> order(kNcol);
        std::ranges::iota(order, 0);
        std::ranges::stable_sort(order, std::greater<>{}, [&](HighsInt j) {
            return std::abs(cost[j]) * (col_ub[j] - col_lb[j]);
        });
        ar_start = {0};
        for (const HighsInt j : order) {
            ar_index.push_back(j);
            ar_value.push_back(cost[j]);
        }
        ar_start.push_back(static_cast<HighsInt>(ar_index.size()));
        for (HighsInt i = 1; i < kNrow; ++i) {
            for (HighsInt j = 0; j < kNcol; ++j) {
                if (draw(0, 2) == 0) {
                    ar_index.push_back(j);
                    ar_value.push_back(draw(0, 1) == 0 ? -1.0 : 2.0);
                }
            }
            ar_start.push_back(static_cast<HighsInt>(ar_index.size()));
        }
        row_lo = {-kHighsInf, -kHighsInf, -kHighsInf};
        row_hi = {cut, draw(2, 12), draw(2, 12)};
        csc = build_csc(kNcol, kNrow, ar_start, ar_index, ar_value);
    }

    PropEngine engine(bool sorted) {
        PropEngine e(kNcol, kNrow, ar_start.data(), ar_index.data(), ar_value.data(), csc,
                     col_lb.data(), col_ub.data(), row_lo.data(), row_hi.data(), integrality.data(),
                     1e-6);
        e.set_sorted_row(sorted ? 0 : -1);
        e.init_activities();
        return e;
    }

    // Row 0's minimum activity from the domains, as the full scan adds it up.
    [[nodiscard]] double min_activity(const PropEngine& e) const {
        double sum = 0.0;
        for (HighsInt k = ar_start[0]; k < ar_start[1]; ++k) {
            const VarState& v = e.var(ar_index[k]);
            const double a = ar_value[k];
            if (v.fixed) {
                sum += a * v.val;
            } else {
                sum += a > 0 ? a * v.lb : a * v.ub;
            }
        }
        return sum;
    }
};

struct Marks {
    HighsInt vs, sol, act;
};
Marks marks_of(const PropEngine& e) {
    return {e.vs_mark(), e.sol_mark(), e.act_mark()};
}
}  // namespace

TEST_CASE("PropEngine: a sorted row deduces what the full scan deduces", "[prop-engine][sorted]") {
    Rng rng(415);
    int fixpoints = 0;
    int refuted = 0;
    int only_sorted_refutes = 0;
    int tightened = 0;
    for (int round = 0; round < 400; ++round) {
        const auto draw = [&](int lo, int hi) {
            return std::uniform_int_distribution<int>(lo, hi)(rng);
        };
        // Odd rounds have infinite bounds, so the row's minimum is mostly
        // infinite there; even ones are where the prefix does its work.
        const bool unbounded = round % 2 == 1;
        SortedRowModel m(rng, /*cut=*/draw(-20, 30), unbounded);
        // A finite minimum puts the cut just above it, where it binds.
        const double root_min = m.min_activity(m.engine(false));
        if (std::isfinite(root_min)) {
            m.row_hi[0] = root_min + draw(0, 40);
        }
        PropEngine sorted = m.engine(true);
        PropEngine full = m.engine(false);
        INFO("round " << round);
        for (int step = 0; step < 12; ++step) {
            const Marks ms = marks_of(sorted);
            const Marks mf = marks_of(full);
            const HighsInt j = draw(0, SortedRowModel::kNcol - 1);
            const VarState v = sorted.var(j);
            bool applied = false;
            if (draw(0, 3) == 0) {
                const double delta = draw(0, 1) == 0 ? -1.0 : 1.0;
                applied = sorted.shift_domain(j, delta);
                REQUIRE(full.shift_domain(j, delta) == applied);
            } else if (!v.fixed) {
                const double lo = std::max(v.lb, -3.0);
                const double hi = std::min(v.ub, 5.0);
                if (lo > hi) {
                    continue;
                }
                const double value = std::floor(lo) + draw(0, static_cast<int>(hi - lo));
                applied = sorted.fix(j, value);
                REQUIRE(full.fix(j, value) == applied);
            }
            if (!applied) {
                continue;
            }
            const PropResult rs = sorted.propagate(j);
            const PropResult rf = full.propagate(j);
            REQUIRE(rs != PropResult::kBudgetExhausted);
            REQUIRE(rf != PropResult::kBudgetExhausted);
            if (rf == PropResult::kInfeasible) {
                REQUIRE(rs == PropResult::kInfeasible);
            }
            if (rs == PropResult::kInfeasible) {
                ++refuted;
                if (rf != PropResult::kInfeasible) {
                    ++only_sorted_refutes;
                    CHECK(m.min_activity(sorted) > m.row_hi[0] + sorted.feastol());
                }
                sorted.backtrack_to(ms.vs, ms.sol, ms.act);
                full.backtrack_to(mf.vs, mf.sol, mf.act);
            } else {
                ++fixpoints;
            }
            // The domains agree, fixpoint or restored, and the maintained
            // minimum is the domains' own.
            for (HighsInt k = 0; k < SortedRowModel::kNcol; ++k) {
                INFO("column " << k << " after step " << step);
                const VarState& a = sorted.var(k);
                const VarState& b = full.var(k);
                CHECK(a.fixed == b.fixed);
                CHECK((a.lb == b.lb || a.lb == Catch::Approx(b.lb).margin(1e-5)));
                CHECK((a.ub == b.ub || a.ub == Catch::Approx(b.ub).margin(1e-5)));
                if (a.fixed) {
                    CHECK(a.val == Catch::Approx(b.val).margin(1e-5));
                }
                tightened += a.lb > m.col_lb[k] || a.ub < m.col_ub[k] ? 1 : 0;
            }
            const double fresh = m.min_activity(sorted);
            if (std::isfinite(fresh)) {
                CHECK(sorted.row_min_activity(0) == Catch::Approx(fresh).margin(1e-5));
            }
        }
    }
    // The sequences reached every outcome, and tightened something.
    CHECK(fixpoints > 100);
    CHECK(refuted > 50);
    CHECK(tightened > 1000);
    CHECK(only_sorted_refutes < refuted);
}

TEST_CASE("PropEngine: a fixing on a long sorted row reads a short prefix",
          "[prop-engine][sorted]") {
    // 2000 binaries at cost 1, the first three at 50.  Slack 60 at the start.
    constexpr HighsInt kNcol = 2000;
    std::vector<HighsInt> ar_start = {0, kNcol};
    std::vector<HighsInt> ar_index(kNcol);
    std::ranges::iota(ar_index, 0);
    std::vector<double> ar_value(kNcol, 1.0);
    std::fill_n(ar_value.begin(), 3, 50.0);
    const std::vector<double> col_lb(kNcol, 0.0);
    const std::vector<double> col_ub(kNcol, 1.0);
    const std::vector<HighsVarType> integrality(kNcol, HighsVarType::kInteger);
    const std::array<double, 1> row_lo = {-kHighsInf};
    const std::array<double, 1> row_hi = {60.0};
    const CscMatrix csc = build_csc(kNcol, 1, ar_start, ar_index, ar_value);
    const auto run = [&](bool sorted) {
        PropEngine e(kNcol, 1, ar_start.data(), ar_index.data(), ar_value.data(), csc,
                     col_lb.data(), col_ub.data(), row_lo.data(), row_hi.data(), integrality.data(),
                     1e-6);
        e.set_sorted_row(sorted ? 0 : -1);
        e.init_activities();
        // Slack 59, so the first 50 ends the prefix: the pop and one entry.
        REQUIRE(e.fix(5, 1.0));
        REQUIRE(e.propagate(5) == PropResult::kFixpoint);
        return e.effort();
    };
    CHECK(run(false) >= static_cast<size_t>(kNcol));
    CHECK(run(true) == 2);

    // Slack 10 after a 50: the prefix is the three 50s and the entry that
    // ends it, and the two others are fixed at zero.
    const auto tight = [&] {
        PropEngine e(kNcol, 1, ar_start.data(), ar_index.data(), ar_value.data(), csc,
                     col_lb.data(), col_ub.data(), row_lo.data(), row_hi.data(), integrality.data(),
                     1e-6);
        e.set_sorted_row(0);
        e.init_activities();
        REQUIRE(e.fix(0, 1.0));
        REQUIRE(e.propagate(0) == PropResult::kFixpoint);
        CHECK(e.var(1).fixed);
        CHECK(e.var(2).fixed);
        CHECK(e.var(1).val == 0.0);
        CHECK_FALSE(e.var(3).fixed);
        return e.effort();
    };
    CHECK(tight() <= 20);
}

TEST_CASE("PropEngine: a sorted row refutes itself once all its columns are fixed",
          "[prop-engine][sorted]") {
    // Two binaries at cost 1, both fixed at one, under an upper bound of 1
    // and under one within `feastol` of their sum, which refutes nothing.
    const std::vector<HighsInt> ar_start = {0, 2};
    const std::vector<HighsInt> ar_index = {0, 1};
    const std::vector<double> ar_value = {1.0, 1.0};
    const std::vector<double> col_lb = {0.0, 0.0};
    const std::vector<double> col_ub = {1.0, 1.0};
    const std::vector<HighsVarType> integrality(2, HighsVarType::kInteger);
    const std::array<double, 1> row_lo = {-kHighsInf};
    const std::array<double, 1> row_hi_low = {1.0};
    const std::array<double, 1> row_hi_near = {2.0 - 5e-7};
    const CscMatrix csc = build_csc(2, 1, ar_start, ar_index, ar_value);
    for (const bool sorted : {false, true}) {
        for (const bool near : {false, true}) {
            INFO("sorted " << sorted << " near " << near);
            const double* hi = near ? row_hi_near.data() : row_hi_low.data();
            PropEngine e(2, 1, ar_start.data(), ar_index.data(), ar_value.data(), csc,
                         col_lb.data(), col_ub.data(), row_lo.data(), hi, integrality.data(), 1e-6);
            e.set_sorted_row(sorted ? 0 : -1);
            e.init_activities();
            REQUIRE(e.fix(0, 1.0));
            REQUIRE(e.fix(1, 1.0));
            CHECK(e.propagate(1) ==
                  (sorted && !near ? PropResult::kInfeasible : PropResult::kFixpoint));
        }
    }
}

// ===================================================================
// IndexedMinHeap unit tests — the vector-backed replacement for the
// prior std::set domain-PQ.  PropEngine's reset-equivalence tests
// exercise these transitively, but targeted invariants are easier to
// localize here if sift_up / sift_down / erase / update ever regress.
// ===================================================================

TEST_CASE("IndexedMinHeap: empty and single-element invariants", "[prop-engine][pq]") {
    IndexedMinHeap heap;
    heap.reserve(4);
    REQUIRE(heap.empty());
    // Both accessors are part of the API under test, so assert size()
    // directly rather than letting it collapse into a second empty().
    // NOLINTNEXTLINE(readability-container-size-empty)
    REQUIRE(heap.size() == 0);
    REQUIRE_FALSE(heap.contains(0));

    heap.insert(3.0, 1);
    REQUIRE_FALSE(heap.empty());
    REQUIRE(heap.size() == 1);
    REQUIRE(heap.contains(1));
    REQUIRE(heap.top_var() == 1);

    heap.erase(1);
    REQUIRE(heap.empty());
    REQUIRE_FALSE(heap.contains(1));
}

TEST_CASE("IndexedMinHeap: ordering and tiebreak by var index", "[prop-engine][pq]") {
    IndexedMinHeap heap;
    heap.reserve(8);
    // Insert in non-sorted order; top_var must reflect min(key, var).
    heap.insert(5.0, 2);
    heap.insert(3.0, 0);
    heap.insert(3.0, 1);  // same key as var 0; var 0 wins the tiebreak
    heap.insert(7.0, 3);
    REQUIRE(heap.top_var() == 0);

    heap.erase(0);
    REQUIRE(heap.top_var() == 1);  // tiebreak now selects next-smallest var

    heap.erase(1);
    REQUIRE(heap.top_var() == 2);

    heap.erase(2);
    REQUIRE(heap.top_var() == 3);

    heap.erase(3);
    REQUIRE(heap.empty());
}

TEST_CASE("IndexedMinHeap: update moves entry in both directions", "[prop-engine][pq]") {
    IndexedMinHeap heap;
    heap.reserve(4);
    heap.insert(10.0, 0);
    heap.insert(20.0, 1);
    heap.insert(30.0, 2);
    REQUIRE(heap.top_var() == 0);

    // Decrease-key: var 2 beats var 0 after update.
    heap.update(2, 5.0);
    REQUIRE(heap.top_var() == 2);
    REQUIRE(heap.contains(0));
    REQUIRE(heap.contains(1));

    // Increase-key: var 2 drops past both peers.
    heap.update(2, 100.0);
    REQUIRE(heap.top_var() == 0);

    // No-op update (same key) must be a true no-op.
    heap.update(0, 10.0);
    REQUIRE(heap.top_var() == 0);
}

TEST_CASE("IndexedMinHeap: erase of the root re-heapifies correctly", "[prop-engine][pq]") {
    IndexedMinHeap heap;
    heap.reserve(8);
    // Distinct vars with distinct keys (keys chosen to force non-sorted
    // insertion order so sift_up is exercised on the build-up).
    const auto entries = std::to_array<std::pair<double, HighsInt>>(
        {{7.0, 0}, {3.0, 1}, {5.0, 2}, {1.0, 3}, {6.0, 4}, {4.0, 5}, {8.0, 6}, {2.0, 7}});
    for (const auto& [key, var] : entries) {
        heap.insert(key, var);
    }
    // Pop in ascending-key order: 1.0/3, 2.0/7, 3.0/1, 4.0/5, 5.0/2, 6.0/4,
    // 7.0/0, 8.0/6.  Each pop forces erase-of-root followed by sift_down of
    // the moved-last entry.
    REQUIRE(heap.top_var() == 3);
    heap.erase(3);
    REQUIRE(heap.top_var() == 7);
    heap.erase(7);
    REQUIRE(heap.top_var() == 1);
    heap.erase(1);
    REQUIRE(heap.top_var() == 5);
    heap.erase(5);
    REQUIRE(heap.top_var() == 2);
}

TEST_CASE("IndexedMinHeap: clear retains capacity and resets contains()", "[prop-engine][pq]") {
    IndexedMinHeap heap;
    heap.reserve(4);
    heap.insert(1.0, 0);
    heap.insert(2.0, 1);
    heap.insert(3.0, 2);

    heap.clear();
    REQUIRE(heap.empty());
    REQUIRE_FALSE(heap.contains(0));
    REQUIRE_FALSE(heap.contains(1));
    REQUIRE_FALSE(heap.contains(2));

    // Re-populating after clear must behave like a fresh heap.
    heap.insert(10.0, 2);
    heap.insert(5.0, 0);
    REQUIRE(heap.top_var() == 0);
    REQUIRE(heap.contains(2));
}
