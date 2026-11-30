#include "contested_pdlp.h"
#include "core_test_support.h"
#include "fj_worker.h"
#include "fpr_core.h"
#include "fpr_var_order.h"
#include "HConfig.h"  // CUPDLP_GPU
#include "heuristic_context.h"
#include "Highs.h"
#include "highs_context.h"
#include "incumbent_sink.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "parallel/HighsParallel.h"
#include "pump_common.h"
#include "rng.h"
#include "scylla.h"
#include "scylla_worker.h"
#include "solution_sink.h"
#include "test_common.h"
#include "util/HighsInt.h"
#include "worker_base.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <regex>
#include <span>
#include <string>
#include <utility>
#include <vector>

// ── Scylla as the only enabled heuristic ──
// `suite=scylla` clears FJ too, so a solution here can only have come from
// the pump chains.  There used to be three sections here — "standalone",
// "parallel" and "only" — distinguished by `mip_heuristic_opportunistic`
// (deleted in #92) and then by the per-heuristic bool flags (#93).  With
// neither left they are the same configuration, so the duplicates were
// removed rather than kept as six extra full HiGHS solves per suite run
// under names claiming distinct coverage.

TEST_CASE("Scylla standalone: flugpl general integers", "[heuristic][scylla]") {
    REQUIRE(solve_suite("flugpl.mps", "scylla") == Catch::Approx(1201500.0).epsilon(1e-6));
}

TEST_CASE("Scylla standalone: gt2 pure binary instance", "[heuristic][scylla]") {
    REQUIRE(solve_suite("gt2.mps", "scylla") == Catch::Approx(21166.0).epsilon(1e-3));
}

TEST_CASE("Scylla standalone: egout mixed integers", "[heuristic][scylla]") {
    REQUIRE(solve_suite("egout.mps", "scylla") == Catch::Approx(568.1007).epsilon(1e-4));
}

// ── Sequential orchestrator: weighted effort allocation ──

TEST_CASE("Sequential orchestrator: flugpl weighted effort", "[heuristic][sequential]") {
    REQUIRE(solve_suite("flugpl.mps", "all") == Catch::Approx(1201500.0).epsilon(1e-6));
}

TEST_CASE("Sequential orchestrator: egout all arms", "[heuristic][sequential]") {
    REQUIRE(solve_suite("egout.mps", "all") == Catch::Approx(568.1007).epsilon(1e-4));
}

// ── Scylla stale-snapshot overlap (issue #76) ──
//
// Regression guard for the new `[ScyllaOverlap] fresh=<F> stale=<S>
// ratio=<R>` trace line emitted at the end of Scylla's parallel
// runners.  The line surfaces the #76 acceptance criterion — operators
// running with `log_dev_level=3` can read the overlap ratio from the
// log.  We assert the line is emitted at all and that `fresh >= 1`
// (Scylla ran at least one real solve).  Stale rounds are environment-
// dependent (contention between N workers fighting the PDLP mutex);
// on small instances the PDLP solve is fast enough that a single
// worker can finish before peers retry, so we don't require
// `stale > 0` as a hard assertion.  Coverage of the full stale
// branches is via the `ContestedPdlp` unit tests in
// `tests/test_contested_pdlp.cpp` plus MIPLIB bench runs.
TEST_CASE("Scylla overlap trace line: fresh count emitted (#76)", "[heuristic][scylla][overlap]") {
    const std::vector<std::string> lines = solve_capturing_log("flugpl.mps", [](Highs& h) {
        h.setOptionValue("log_dev_level", 3);
        select_heuristics(h, "scylla");
        enable_scylla(h);
    });

    // Parse out the fresh / stale counts from the [ScyllaOverlap] line
    // so we assert the plumbing, not just the presence of a substring.
    const std::regex re(R"(\[ScyllaOverlap\] fresh=(\d+) stale=(\d+) ratio=([0-9.]+))");
    std::uint64_t fresh = 0;
    std::uint64_t stale = 0;
    bool seen = false;
    for (const auto& line : lines) {
        std::smatch match;
        if (std::regex_search(line, match, re)) {
            fresh = std::stoull(match[1].str());
            stale = std::stoull(match[2].str());
            seen = true;
            break;
        }
    }
    REQUIRE(seen);        // Line was emitted — closes #76's "new trace lines" ask.
    REQUIRE(fresh >= 1);  // Scylla actually ran at least one solve.
    (void)stale;          // Best-effort — see comment above.
}

// ── One PDLP per worker (#410, `mip_heuristic_scylla_pdlp_per_worker`) ──
namespace {
struct ScyllaRun {
    double obj = 0.0;
    // The `[ScyllaOverlap]` line, whole.
    std::string overlap;
    // `heur=scylla effort=<N>` of each `[Sequential]` line, with the
    // wall-clock tail dropped (as `run_seeded` in test_execution_modes.cpp).
    std::string effort_trace;
};

ScyllaRun run_scylla(int threads, bool per_worker) {
    ScyllaRun res;
    const ScopedThreadPin pin;
    const auto lines = solve_capturing_log(
        "flugpl.mps",
        [&](Highs& h) {
            require_option(h, "threads", threads);
            require_option(h, "random_seed", 7);
            require_option(h, "log_dev_level", 3);
            select_heuristics(h, "scylla");
            enable_scylla(h);
            require_option(h, "mip_heuristic_scylla_pdlp_per_worker", per_worker);
        },
        [&](Highs& h) {
            REQUIRE(h.getInfoValue("objective_function_value", res.obj) == HighsStatus::kOk);
        });
    for (const auto& line : lines) {
        if (line.contains("[ScyllaOverlap] ")) {
            res.overlap = line;
        }
        const auto heur = line.find("heur=scylla ");
        if (line.contains("[Sequential] ") && heur != std::string::npos) {
            const auto wall = line.find(" wall_ms=", heur);
            res.effort_trace +=
                line.substr(heur, wall == std::string::npos ? std::string::npos : wall - heur);
            res.effort_trace += ";";
        }
    }
    return res;
}
}  // namespace

#ifndef CUPDLP_GPU
// With an instance of its own no worker's `try_lock` can lose, so no round
// is stale whatever the timing: the mechanism, not a race outcome.  The
// `pdlps` field shows the instances were built, which `stale=0` alone does
// not: a small model's shared run may see no contention either.
TEST_CASE("Scylla per-worker PDLP: every round is fresh (#410)", "[heuristic][scylla][overlap]") {
    const std::regex re(R"(\[ScyllaOverlap\] fresh=(\d+) stale=(\d+) ratio=[0-9.]+ pdlps=(\d+))");
    std::smatch match;

    const ScyllaRun own = run_scylla(4, /*per_worker=*/true);
    REQUIRE(std::regex_search(own.overlap, match, re));
    CHECK(std::stoull(match[1].str()) >= 1);
    CHECK(std::stoull(match[2].str()) == 0);
    CHECK(std::stoull(match[3].str()) >= 2);

    const ScyllaRun shared = run_scylla(4, /*per_worker=*/false);
    REQUIRE(std::regex_search(shared.overlap, match, re));
    CHECK(std::stoull(match[3].str()) == 1);
}
#endif

// At `threads=1` there is one worker either way, so the option builds the
// same one instance and charges the same effort: the run is the shared run.
TEST_CASE("Scylla per-worker PDLP: threads=1 matches the shared instance (#410)",
          "[heuristic][scylla][mode-matrix]") {
    const ScyllaRun shared = run_scylla(1, /*per_worker=*/false);
    const ScyllaRun own = run_scylla(1, /*per_worker=*/true);
    REQUIRE_FALSE(shared.effort_trace.empty());
    REQUIRE_FALSE(shared.overlap.empty());
    CHECK(own.obj == shared.obj);
    CHECK(own.overlap == shared.overlap);
    CHECK(own.effort_trace == shared.effort_trace);
}

// ── Cycle-history ring buffer (#126) ──
// `pump::record_cycle_entry` is the slot rule of Algorithm 1.1 line 13
// (Mexi, Besancon, Pokutta et al., *Scylla*).  It used to write
// `(K - 1) % kCycleWindow`, which overwrote the newest entry at the first
// wrap: the window at K4 was {K0, K1, K3} and at K5 {K1, K3, K4} instead
// of the last three iterates.  This drives six fresh rounds in the real
// order ScyllaWorker uses — record with the pre-increment counter, then
// increment — and pins the window contents after every one.  The old rule
// gets rounds 4 and 5 wrong; round 4 is where an execution dies, since
// `REQUIRE` aborts the case at the first failure.

TEST_CASE("Scylla cycle history keeps the last kCycleWindow iterates", "[heuristic][scylla]") {
    constexpr int kRounds = 6;
    std::vector<std::vector<double>> history;
    history.reserve(pump::kCycleWindow);
    int completed_rounds = 0;

    for (int round = 1; round <= kRounds; ++round) {
        // Distinguishable iterate: round 1 is {1.0}, round 2 is {2.0}, ...
        const std::vector<double> x{static_cast<double>(round)};
        pump::record_cycle_entry(history, completed_rounds, x);
        ++completed_rounds;

        const int expected_size = std::min(round, pump::kCycleWindow);
        REQUIRE(std::cmp_equal(history.size(), expected_size));

        // The window is the last `expected_size` iterates, as a set.
        std::vector<double> got;
        got.reserve(history.size());
        for (const auto& entry : history) {
            REQUIRE(entry.size() == 1);
            got.push_back(entry[0]);
        }
        std::ranges::sort(got);

        std::vector<double> want;
        want.reserve(static_cast<size_t>(expected_size));
        for (int r = round - expected_size + 1; r <= round; ++r) {
            want.push_back(static_cast<double>(r));
        }
        // `want` ends at `round`, so this pins the newest iterate's presence
        // too — the entry the old rule dropped at the wrap.
        REQUIRE(got == want);
    }
}

// ===================================================================
// Issue #121: the PDLP iterate reaches the rounding (Algorithm 1.1 line 12)
// ===================================================================
//
// `ScyllaWorker::run_attempt` builds its `FprConfig` with `cfg.lp_ref =
// x_bar.data()` and a `kFprConfigs` entry whose value strategy is
// `ValStrategy::kLp`. This drives that exact call shape (strategy +
// lp_ref + cont_fallback, all from `kFprConfigs`) at the `fpr_attempt`
// level directly, with two very different `x_bar` inputs, and — like the
// #120 test in test_fpr.cpp — via the begin/step lifecycle rather than
// the one-shot wrapper, since a single DFS attempt on these small bundled
// instances routinely does not complete within the `ncol+1` node budget.
namespace {

struct ScyllaProbe {
    std::vector<uint8_t> fixed;
    std::vector<double> sol;
};

ScyllaProbe round_once(HighsMipSolver& mipsolver, const ProblemView& problem,
                       const NamedConfig& named, const double* x_bar, HighsInt ncol) {
    FprScratch scratch;
    FprConfig cfg{};
    std::vector<HighsInt> var_order;
    cfg.max_effort = std::numeric_limits<size_t>::max() / 2;
    cfg.mode = named.mode;
    cfg.strategy = &named.strat;
    cfg.lp_ref = x_bar;
    cfg.cont_fallback = x_bar;
    cfg.scratch = &scratch;
    Rng rng(2024);
    FprAttemptState state;
    set_var_order(cfg, var_order, mipsolver, rng);
    fpr_attempt_begin(state, problem, deadline_of(mipsolver), cfg, rng, /*attempt_idx=*/0);
    while (state.phase == FprAttemptState::Phase::kDfs) {
        fpr_attempt_step(state, problem, deadline_of(mipsolver), cfg, rng, cfg.max_effort);
    }
    ScyllaProbe p;
    for (HighsInt j = 0; j < ncol; ++j) {
        p.fixed.push_back(require_engaged(scratch.prop_engine).var(j).fixed ? 1 : 0);
        p.sol.push_back(require_engaged(scratch.prop_engine).sol_data()[j]);
    }
    return p;
}

}  // namespace

TEST_CASE("Scylla: two different x_bar inputs round to different x_hat (#121)",
          "[heuristic][scylla][lp_ref]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "flugpl.mps");

    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    const HighsInt ncol = mipsolver->model_->num_col_;

    std::vector<double> x_bar_lo(mipsolver->model_->col_lower_);
    std::vector<double> x_bar_hi(mipsolver->model_->col_upper_);
    for (HighsInt j = 0; j < ncol; ++j) {
        if (x_bar_lo[j] <= -1e30) {
            x_bar_lo[j] = -1e5;
        }
        if (x_bar_hi[j] >= 1e30) {
            x_bar_hi[j] = 1e5;
        }
    }

    // Pool pre-seeded for narrative completeness, not as coverage: `fpr_attempt`
    // takes no `IncumbentSink&`, so nothing here can reach this call — the
    // restart fetch was removed from ScyllaWorker in #121, and the
    // `initial_solution` parameter it fed was removed in #122.
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);
    std::vector<double> adversarial(x_bar_lo.begin(), x_bar_lo.end());
    static_cast<void>(sink.offer(0.0, adversarial, WorkerTrace{0, 0}, 0));

    for (int i = 0; i < kNumFprConfigs; ++i) {
        INFO("kFprConfigs[" << i << "]");
        const ScyllaProbe with_lo =
            round_once(*mipsolver, problem, kFprConfigs[i], x_bar_lo.data(), ncol);
        const ScyllaProbe with_hi =
            round_once(*mipsolver, problem, kFprConfigs[i], x_bar_hi.data(), ncol);

        bool any_column_differs = false;
        for (HighsInt j = 0; j < ncol; ++j) {
            const auto idx = static_cast<size_t>(j);
            if (with_lo.fixed[idx] != with_hi.fixed[idx] ||
                (with_lo.fixed[idx] != 0 && with_lo.sol[idx] != with_hi.sol[idx])) {
                any_column_differs = true;
                break;
            }
        }
        REQUIRE(any_column_differs);
    }
}

// ===================================================================
// Issue #155: the pump advances on a failed FPR rounding
// ===================================================================
//
// Mexi et al., arXiv 2307.03466v2, Algorithm 1.1:
//
//     12  x_hat(K) = fix-and-propagate(x_bar(k))
//     13  if x_hat(K) MIP-feasible then return x_hat(K)
//     14  if cycling on x_hat(K) detected then x_hat(K) = perturb(x_hat(K))
//     15  c_hat = alpha^K sqrt(|I|)/||c|| c + (1 - alpha^K) Delta(x, x_hat(K))
//     16  K = K + 1
//
// No branch skips 14-16, and Sect. 2.3 is explicit that line 12 always
// produces an integer vector even when a domain went empty.  A feasibility
// pump is *defined* by being pulled toward the rounded point whether or
// not it is feasible.  `ScyllaWorker::run_attempt` used to `continue` past
// the whole block whenever the rounding returned no solution, so
// `modified_cost_` was never rewritten and the next round re-solved a
// byte-identical LP from a byte-identical warm start.
namespace {

// No attempt slice: `handle_cuopt_cycles`'s FJ escape bounded by the
// worker's budget alone.
constexpr size_t kNoCap = std::numeric_limits<size_t>::max();

// `2*x0 + 2*x1 = 1`, both binary: LP-feasible, integer-infeasible.  No
// rounding of it can succeed, so *every* round in this test is a failed
// one and the observable below is attributable to the failure path alone.
// A zero objective makes the assertion exact rather than approximate:
// `orig_cost` is the all-zero vector, and one pass of
// `pump::compute_pump_objective` writes `(1 - alpha_K) * (1 - 2*x_hat[j])`
// = +-0.1 into every binary column, so solve #2's cost differs from solve
// #1's in every entry the moment line 15 runs at all.  `rhs = 2` makes it
// feasible (one of the two at 1), for the cycle escape's test (#297).
// `cost` on both columns gives the objective cut's tests (#412) a model
// where every LP point, and so every feasible one, costs `rhs / 2 * cost`.
void build_parity_pump_mip(Highs& highs, double rhs, double cost) {
    highs.addCol(cost, 0.0, 1.0, 0, nullptr, nullptr);
    highs.addCol(cost, 0.0, 1.0, 0, nullptr, nullptr);
    highs.changeColIntegrality(0, HighsVarType::kInteger);
    highs.changeColIntegrality(1, HighsVarType::kInteger);
    const auto idx = std::to_array<HighsInt>({0, 1});
    const auto val = std::to_array<double>({2.0, 2.0});
    highs.addRow(rhs, rhs, 2, idx.data(), val.data());
}

// Mirrors `build_bare_mipsolver` (test_common.h) minus the `readModel`, for
// a model built in `highs`.
std::unique_ptr<HighsMipSolver> bare_mipsolver_of(Highs& highs, HighsCallback& cb) {
    // `Highs::addRow` leaves the matrix row-wise; round-trip through
    // `passModel`, whose master overload calls `ensureColwise()`.
    REQUIRE(highs.passModel(highs.getLp()) == HighsStatus::kOk);
    highs.setOptionValue("presolve", "off");
    require_option(highs, "time_limit", kHighsInf);
    auto mipsolver = std::make_unique<HighsMipSolver>(cb, highs.getOptions(), highs.getLp(),
                                                      highs.getSolution());
    mipsolver->timer_.start();
    mipsolver->improving_solution_file_ = nullptr;
    mipsolver->mipdata_ = std::make_unique<HighsMipSolverData>(*mipsolver);
    mipsolver->mipdata_->init();
    mipsolver->mipdata_->runMipPresolve(mipsolver->options_mip_->presolve_reduction_limit);
    mipsolver->mipdata_->runSetup();
    mipsolver->mipdata_->workers.emplace_back(
        *mipsolver, &mipsolver->mipdata_->getLp(), &mipsolver->mipdata_->getDomain(),
        &mipsolver->mipdata_->getCutPool(), &mipsolver->mipdata_->getConflictPool(),
        &mipsolver->mipdata_->getPseudoCost());
    return mipsolver;
}

// No bundled instance is guaranteed to be integer-infeasible, and this case
// needs one.
std::unique_ptr<HighsMipSolver> bare_mipsolver_on_parity(Highs& highs, HighsCallback& cb,
                                                         double rhs = 1.0, double cost = 0.0) {
    build_parity_pump_mip(highs, rhs, cost);
    return bare_mipsolver_of(highs, cb);
}

// Records what each PDLP solve was asked to solve, then delegates to the
// real thing.  `solve_locked` is protected virtual, so this needs no new
// seam; and it goes over the *real* constructor rather than the
// `ForTesting` one, because that one leaves `nnz_lp_ == 0` and
// `ScyllaWorker`'s constructor retires on it.
class RecordingPdlp : public ContestedPdlp {
public:
    RecordingPdlp(HighsMipSolver& mipsolver, HighsInt pdlp_iter_cap)
        : ContestedPdlp(mipsolver, pdlp_iter_cap) {}

    struct Call {
        std::vector<double> modified_cost;
        std::vector<double> warm_start_col_value;
        bool warm_start_valid = false;
    };

    // Written under `mu_` (the caller holds it across `solve_locked`), and
    // read only after `run_attempt` has returned on the single test thread.
    //
    // Note before copying this pattern into a threaded test: the two
    // vector copies below happen *inside* the PDLP mutex, so every other
    // worker's chain waits on them.  Harmless here -- this fixture is
    // single-threaded -- but the wrapper's whole contract is that the
    // mutex covers the solve and nothing avoidable beside it.
    std::vector<Call> calls;
    // Set, `*stop_on` is raised as solve number `stop_after` begins.
    std::atomic<bool>* stop_on = nullptr;
    size_t stop_after = 0;
    // Nonzero, the iterations every solve reports, and so is charged for.
    HighsInt report_iters = 0;

protected:
    SolveResult solve_locked(const std::vector<double>& modified_cost,
                             const std::vector<double>& warm_start_col_value,
                             const std::vector<double>& warm_start_row_dual, bool warm_start_valid,
                             double epsilon, double time_limit, const RowBounds& rows) override {
        calls.push_back({modified_cost, warm_start_col_value, warm_start_valid});
        if (stop_on != nullptr && calls.size() == stop_after) {
            stop_on->store(true);
        }
        SolveResult result =
            ContestedPdlp::solve_locked(modified_cost, warm_start_col_value, warm_start_row_dual,
                                        warm_start_valid, epsilon, time_limit, rows);
        if (report_iters > 0) {
            result.pdlp_iters = report_iters;
        }
        return result;
    }
};

}  // namespace

TEST_CASE("Scylla: the pump advances on a failed FPR rounding (#155)",
          "[heuristic][scylla][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb);

    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);

    RecordingPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000);
    REQUIRE(pdlp.initialized());

    // The dispatching-thread rule (#99): `compute_var_order` reads the live
    // root domain and the clique table, so it runs here and not inside the
    // worker.  This is what `scylla::precompute_config_var_orders` does for
    // production; that function is file-local to scylla.cpp.
    std::vector<std::vector<HighsInt>> var_orders;
    var_orders.reserve(kNumFprConfigs);
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        var_orders.push_back(
            compute_var_order(*mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }

    // One worker, so every round takes the mutex uncontended and is
    // `fresh` — the guard the pump-state block sits behind.
    constexpr size_t kBudget = size_t{1} << 20;
    ScyllaWorker worker(/*cuopt=*/false, problem, exec, pdlp, sink, var_orders,
                        /*total_budget=*/kBudget,
                        /*stale_budget=*/std::numeric_limits<size_t>::max(),
                        /*seed=*/7, /*worker_idx=*/0, /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    static_cast<void>(worker.run_attempt(kBudget));

    // Two fresh solves is the premise; without them there is nothing to
    // compare.  `absorb_fresh_solve` retires the chain on `kError`,
    // `kInfeasible`, an invalid primal, or `pump::kMaxPdlpStalls`
    // consecutive zero-iteration solves — the last of which still allows
    // three solves, so the first two are always observed.
    REQUIRE(worker.fresh_solves() >= 2);
    REQUIRE(pdlp.calls.size() >= 2);

    // No offer was ever made: the model is integer-infeasible, so every
    // rounding failed, and `found_feasible` still gates every `offer` call
    // site.  This is what makes the difference below attributable to the
    // fix rather than to a lucky feasible round.
    REQUIRE(sink.accepted() == 0);

    // Printed by Catch2 only when an assertion below fails, which is
    // exactly the pre-#155 case: the two cost vectors came back
    // byte-identical, and so did the warm start.
    CAPTURE(pdlp.calls[0].modified_cost, pdlp.calls[1].modified_cost,
            pdlp.calls[0].warm_start_col_value, pdlp.calls[1].warm_start_col_value);

    // Solve #1 gets the original objective (`modified_cost_` is
    // initialised to `orig_cost` in the constructor)...
    REQUIRE(pdlp.calls[0].modified_cost == mipsolver->model_->col_cost_);
    // ...and solve #2 must not.  Before #155 the failed rounding skipped
    // lines 14-16 wholesale, so this vector came back byte-identical and
    // the chain re-solved the same LP from the same warm start forever.
    REQUIRE(pdlp.calls[1].modified_cost != pdlp.calls[0].modified_cost);

    // The objective blend is only half of what a failed rounding must
    // reach.  Algorithm 1.1 line 13 (`if x_hat MIP-feasible then return`)
    // is the *only* branch between the rounding and lines 14-16, and it
    // exits the loop -- so a rounding that is not MIP-feasible falls
    // straight into line 14's cycling check, and Sect. 2.3's "always
    // produces an integer-feasible, but not necessarily LP-feasible,
    // solution" is exactly the statement that such an `x_hat` is a
    // legitimate cycling operand.  The assertion above cannot see this:
    // `compute_pump_objective` alone moves the cost.  So pin the operand
    // the blend does not move -- one recorded iterate per fresh round,
    // every one of them from a failed rounding.  Without it, two
    // identical failed roundings stay invisible to `detect_cycling` and
    // the perturbation that exists to break them never fires.
    // `fresh_solves() == K_` is a property of *this fixture*, not of the
    // class: `fresh_solves_` is bumped before both the MIP-feasible fast
    // path and the exhausted-budget break, neither of which reaches
    // `++K_`.  Here neither can fire -- the model is integer-infeasible so
    // the fast path is unreachable, and the budget is orders above what
    // three rounds spend -- so the identity holds and is the sharper
    // assertion.  The `>= 2` below is the part that survives if that ever
    // stops being true.
    CHECK(worker.cycle_history_size_for_test() ==
          std::min<size_t>(static_cast<size_t>(worker.fresh_solves()), pump::kCycleWindow));
    CHECK(worker.cycle_history_size_for_test() >= 2);
}

// ── `run_until_stopped` (#411) ──

namespace {

// `setup` with one recording LP copy of the parity MIP and the var orders,
// built as `scylla::build_setup` builds them.
RecordingPdlp& recording_parity_setup(HighsMipSolver& mipsolver, scylla::Setup& setup) {
    auto recording = std::make_unique<RecordingPdlp>(mipsolver, /*pdlp_iter_cap=*/1000);
    REQUIRE(recording->initialized());
    RecordingPdlp& pdlp = *recording;
    setup.pdlps.push_back(std::move(recording));
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        setup.var_orders.push_back(
            compute_var_order(mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }
    return pdlp;
}

// The solver's clock with `stop` on both polls, and no terminator: only the
// flag ends a run.
ExecutionContext stoppable_exec(HighsMipSolver& mipsolver, std::atomic<bool>& stop) {
    ExecutionContext exec = make_exec(mipsolver);
    exec.stop = &stop;
    exec.deadline.stop = &stop;
    exec.terminator = {};
    return exec;
}

}  // namespace

TEST_CASE("Scylla run_until_stopped: steps without the solver and stops on the flag (#411)",
          "[heuristic][scylla][until_stopped]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "egout.mps");

    // The view is over a copy of the model, through the core `make_problem`,
    // so its arrays are not the solver's: a step that read `model_` or
    // `mipdata` would find them gone below.
    const HighsLp model = *mipsolver->model_;
    const core_test::Setup s(model, highs.getOptions().log_options);
    REQUIRE(s.problem.col_cost != &mipsolver->model_->col_cost_);

    std::atomic<bool> stop{false};
    ExecutionContext exec = s.exec;
    exec.stop = &stop;
    exec.deadline.stop = &stop;
    int restart_calls = 0;
    exec.restart_now = [&] {
        if (++restart_calls == 3) {
            stop.store(true);
        }
        return false;
    };

    constexpr size_t kAttemptCap = size_t{1} << 18;
    const HighsInt cap = scylla::until_stopped_pdlp_iter_cap(kAttemptCap, s.problem.nnz);
    auto built = scylla::build_setup(*mipsolver, s.problem, exec, cap, /*num_pdlps=*/1);
    REQUIRE(built.has_value());
    // The option is off: no cut rows for the rounding (#415).
    CHECK(built->cut_rows == nullptr);

    // What a long-lived thread may not touch, taken away on purpose: the
    // test's mechanism for #411's "no step reads it".  The solver stays, for
    // the timer the PDLP copy's deadline reads; `model_` is put back before
    // it is destroyed.
    const HighsLp* solver_model = mipsolver->model_;
    mipsolver->model_ = nullptr;
    mipsolver->mipdata_.reset();

    core_test::BestSink sink(*s.problem.integrality, 0);
    const size_t effort = scylla::run_until_stopped(
        *built, s.problem, make_until_stopped_budget(kAttemptCap, /*patience=*/0), exec,
        /*worker=*/0, RestartSource{}, sink);
    mipsolver->model_ = solver_model;

    // `restart_now` runs before every attempt, and the flag it set on its
    // third call ends the run at the runner's next check, after that
    // attempt's first poll.
    CHECK(restart_calls == 3);
    CHECK(effort > 0);
    // Whatever was found is feasible for the model itself.
    if (sink.found) {
        CHECK(core_test::is_feasible(model, sink.solution));
    }
}

// The cut rows borrow the columns of the view the setup was built over
// (#415), so a run over another view, even one of the same model and size,
// returns at once rather than round on the other view's arrays.
TEST_CASE("Scylla run_until_stopped: cut rows over another view return 0",
          "[heuristic][scylla][until_stopped][cut]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    REQUIRE(highs.setOptionValue("mip_heuristic_scylla_objective_cut", true) == HighsStatus::kOk);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "egout.mps");
    const HighsLp model = *mipsolver->model_;
    const core_test::Setup s(model, highs.getOptions().log_options);
    const core_test::Setup other(model, highs.getOptions().log_options);
    REQUIRE(other.problem.ncol == s.problem.ncol);

    constexpr size_t kAttemptCap = size_t{1} << 18;
    const HighsInt cap = scylla::until_stopped_pdlp_iter_cap(kAttemptCap, s.problem.nnz);
    auto built = scylla::build_setup(*mipsolver, s.problem, s.exec, cap, /*num_pdlps=*/1);
    REQUIRE(built.has_value());
    REQUIRE(built->cut_rows != nullptr);
    CHECK(built->cut_rows->built_over(s.problem));
    CHECK_FALSE(built->cut_rows->built_over(other.problem));

    core_test::BestSink sink(*other.problem.integrality, 0);
    CHECK(scylla::run_until_stopped(*built, other.problem,
                                    make_until_stopped_budget(kAttemptCap, /*patience=*/0),
                                    other.exec, /*worker=*/0, RestartSource{}, sink) == 0);
    CHECK_FALSE(sink.found);
}

TEST_CASE("Scylla run_until_stopped: the source's point is the first projection's target (#411)",
          "[heuristic][scylla][until_stopped]") {
    // Two points that no single rounding could both be: each must reach the
    // second solve's cost on its own.
    const auto point = GENERATE(std::vector<double>{1.0, 0.0}, std::vector<double>{0.0, 1.0});
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb);

    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    scylla::Setup setup;
    const RecordingPdlp& pdlp = recording_parity_setup(*mipsolver, setup);
    std::atomic<bool> stop{false};
    ExecutionContext exec = stoppable_exec(*mipsolver, stop);
    // One whole attempt, then the stop.
    int restart_calls = 0;
    exec.restart_now = [&] {
        if (++restart_calls == 2) {
            stop.store(true);
        }
        return false;
    };
    int source_calls = 0;
    const RestartSource source = [&](Rng& /*rng*/, std::vector<double>& out) {
        ++source_calls;
        out = point;
        return true;
    };

    core_test::BestSink sink(*problem.integrality, 0);
    static_cast<void>(scylla::run_until_stopped(
        setup, problem, make_until_stopped_budget(size_t{1} << 14, /*patience=*/0), exec,
        /*worker=*/0, source, sink));

    // The first worker took the point; the zero objective makes the
    // expected cost independent of the LP point for these binaries.
    CHECK(source_calls >= 1);
    REQUIRE(pdlp.calls.size() >= 2);
    const std::vector<double> zero(2, 0.0);
    std::vector<double> expected(2, 0.0);
    pump::compute_pump_objective(zero, point, point, *problem.integrality, *problem.col_lower,
                                 *problem.col_upper, pump::kAlpha, /*cost_scale=*/1.0, 2, expected);
    CAPTURE(point, pdlp.calls[1].modified_cost);
    CHECK(pdlp.calls[1].modified_cost == expected);
}

// At the smallest budget, every solve at its cap and a source that always
// has a point, a worker still lives to round (#414): were its patience
// shorter, each would be rebuilt from the source before it rounds, and only
// the plain cost and the one pulled toward that point would ever be solved.
TEST_CASE("Scylla run_until_stopped: a worker rounds before its patience retires it (#414)",
          "[heuristic][scylla][until_stopped]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb);

    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    scylla::Setup setup;
    RecordingPdlp& pdlp = recording_parity_setup(*mipsolver, setup);
    pdlp.report_iters = kMinPdlpIterCap;
    std::atomic<bool> stop{false};
    pdlp.stop_on = &stop;
    pdlp.stop_after = 8;
    const ExecutionContext exec = stoppable_exec(*mipsolver, stop);
    const RestartSource source = [](Rng& /*rng*/, std::vector<double>& out) {
        out = {1.0, 0.0};
        return true;
    };

    core_test::BestSink sink(*problem.integrality, 0);
    const HeuristicBudget budget = scylla::until_stopped_rounding_budget(
        make_until_stopped_budget(/*attempt_cap=*/1, /*patience=*/1), pdlp.nnz_lp());
    static_cast<void>(
        scylla::run_until_stopped(setup, problem, budget, exec, /*worker=*/0, source, sink));

    REQUIRE(pdlp.calls.size() == 8);
    std::vector<std::vector<double>> costs;
    for (const RecordingPdlp::Call& call : pdlp.calls) {
        if (!std::ranges::contains(costs, call.modified_cost)) {
            costs.push_back(call.modified_cost);
        }
    }
    CHECK(costs.size() > 2);
}

TEST_CASE("Scylla run_until_stopped: a stop inside an attempt ends it at the next round (#411)",
          "[heuristic][scylla][until_stopped]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    // Integer-infeasible: every rounding fails, so only the stop ends a round
    // sequence that one attempt's budget would carry far past two solves.
    auto mipsolver = bare_mipsolver_on_parity(highs, cb);

    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    scylla::Setup setup;
    RecordingPdlp& pdlp = recording_parity_setup(*mipsolver, setup);
    std::atomic<bool> stop{false};
    pdlp.stop_on = &stop;
    pdlp.stop_after = 2;
    const ExecutionContext exec = stoppable_exec(*mipsolver, stop);

    core_test::BestSink sink(*problem.integrality, 0);
    const size_t effort = scylla::run_until_stopped(
        setup, problem, make_until_stopped_budget(size_t{1} << 30, /*patience=*/0), exec,
        /*worker=*/0, RestartSource{}, sink);

    // The solve that raised the flag is waited out; the poll before the
    // next round sees it, inside the same attempt.
    CHECK(pdlp.calls.size() == 2);
    CHECK(effort > 0);
}

// ── cuOpt projection (#290, `mip_heuristic_scylla_cuopt_pump`) ──

TEST_CASE("cuOpt projection: distance per column kind and the blend", "[scylla][cuopt]") {
    // Columns: binary rounded to 0, binary rounded to 1, general integer
    // [0, 10] rounded to 4 (interior, aux column 0), continuous.
    const std::vector<HighsVarType> integrality = {HighsVarType::kInteger, HighsVarType::kInteger,
                                                   HighsVarType::kInteger,
                                                   HighsVarType::kContinuous};
    const std::vector<double> lb = {0.0, 0.0, 0.0, 0.0};
    const std::vector<double> ub = {1.0, 1.0, 10.0, 5.0};
    const std::vector<HighsInt> aux_cols = {2};
    std::vector<double> cost;
    std::vector<double> rows;

    SECTION("pure distance: c = 0 drops the objective term") {
        const std::vector<double> c = {0.0, 0.0, 0.0, 0.0};
        pump::cuopt::build_projection(c, std::vector<double>{0.0, 1.0, 4.0, 2.5}, integrality, lb,
                                      ub, aux_cols, 0.5, 1e-6, cost, rows);
        const double w = 0.5 / std::numbers::sqrt3;
        REQUIRE(cost.size() == 5);
        CHECK(cost[0] == Catch::Approx(w));   // at lower bound: +1
        CHECK(cost[1] == Catch::Approx(-w));  // at upper bound: -1
        CHECK(cost[2] == 0.0);                // interior: through its aux column
        CHECK(cost[3] == 0.0);                // continuous
        CHECK(cost[4] == Catch::Approx(w));   // aux d_0, cost 1 before scaling
        REQUIRE(rows.size() == 2);
        CHECK(rows[0] == -4.0);  // d - x >= -x_hat
        CHECK(rows[1] == 4.0);   // d + x >= x_hat
    }
    SECTION("general integer at a bound: no aux cost, rows relaxed, objective blended") {
        const std::vector<double> c = {3.0, 0.0, 0.0, 4.0};
        pump::cuopt::build_projection(c, std::vector<double>{0.0, 1.0, 10.0, 2.5}, integrality, lb,
                                      ub, aux_cols, 0.5, 1e-6, cost, rows);
        const double w = 0.5 / std::numbers::sqrt3;
        CHECK(cost[0] == Catch::Approx(w + (0.5 * 3.0 / 5.0)));
        CHECK(cost[1] == Catch::Approx(-w));
        CHECK(cost[2] == Catch::Approx(-w));  // at its upper bound
        CHECK(cost[3] == Catch::Approx(0.5 * 4.0 / 5.0));
        CHECK(cost[4] == 0.0);
        CHECK(rows[0] == -kHighsInf);
        CHECK(rows[1] == -kHighsInf);
    }
}

TEST_CASE("cuOpt projection: tolerance schedule thresholds", "[scylla][cuopt]") {
    using namespace pump::cuopt;
    CHECK(lp_tolerance(0.0) == 0.1);
    CHECK(lp_tolerance(0.7999) == 0.1);
    CHECK(lp_tolerance(0.80) == 0.01);
    CHECK(lp_tolerance(0.9299) == 0.01);
    CHECK(lp_tolerance(0.93) == 1e-3);
    CHECK(lp_tolerance(0.9699) == 1e-3);
    CHECK(lp_tolerance(0.97) == pump::kEpsilonFloor);
    CHECK(lp_tolerance(1.0) == pump::kEpsilonFloor);
    const std::vector<HighsVarType> integrality = {HighsVarType::kInteger, HighsVarType::kInteger,
                                                   HighsVarType::kContinuous};
    CHECK(integral_fraction(std::vector<double>{1.0, 0.5, 0.3}, integrality, 1e-6) == 0.5);
}

namespace {

// Keeps every solve's full LP-space primal: the aux values `ContestedPdlp`
// cuts off before a caller sees the point.
class AuxPdlp : public ContestedPdlp {
public:
    AuxPdlp(HighsMipSolver& mipsolver, HighsInt pdlp_iter_cap)
        : ContestedPdlp(mipsolver, pdlp_iter_cap, /*aux_distance=*/true) {}
    std::vector<double> last_full_primal;

protected:
    SolveResult solve_locked(const std::vector<double>& modified_cost,
                             const std::vector<double>& warm_start_col_value,
                             const std::vector<double>& warm_start_row_dual, bool warm_start_valid,
                             double epsilon, double time_limit, const RowBounds& rows) override {
        auto result =
            ContestedPdlp::solve_locked(modified_cost, warm_start_col_value, warm_start_row_dual,
                                        warm_start_valid, epsilon, time_limit, rows);
        last_full_primal = result.col_value;
        return result;
    }
};

}  // namespace

TEST_CASE("cuOpt cycles: the distance detector needs a full window", "[scylla][cuopt]") {
    using namespace pump::cuopt;
    // One short of the window: never a cycle, however flat.
    std::vector<double> prev(kDistanceWindow - 1, 10.0);
    CHECK_FALSE(distance_cycle(prev, 10.0));
    prev.push_back(10.0);
    // Full: avg 10, a cycle once cur is above avg - 0.1 * avg = 9.
    CHECK(distance_cycle(prev, 10.0));
    CHECK(distance_cycle(prev, 9.5));
    CHECK_FALSE(distance_cycle(prev, 8.5));
    // All zero: avg - cur < 0 never holds.
    CHECK_FALSE(distance_cycle(std::vector<double>(kDistanceWindow, 0.0), 0.0));
    // The ring keeps the last `kDistanceWindow` and drops the oldest.
    std::vector<double> ring;
    ring.reserve(kDistanceWindow);
    size_t next = 0;
    for (int i = 0; i < kDistanceWindow + 5; ++i) {
        ring_push(ring, next, kDistanceWindow, static_cast<double>(i));
    }
    CHECK(ring.size() == static_cast<size_t>(kDistanceWindow));
    CHECK(std::ranges::find(ring, 4.0) == ring.end());
    CHECK(std::ranges::find(ring, 5.0) != ring.end());
}

TEST_CASE("cuOpt cycles: the assignment ring and its alpha gate", "[scylla][cuopt]") {
    using namespace pump::cuopt;
    const std::vector<HighsVarType> integrality = {
        HighsVarType::kInteger, HighsVarType::kContinuous, HighsVarType::kInteger};
    // Equal on the integer columns, whatever the continuous one holds.
    CHECK(assignment_hash(std::vector<double>{1.0, 0.25, -0.0}, integrality) ==
          assignment_hash(std::vector<double>{1.0, 7.0, 0.0}, integrality));
    CHECK(assignment_hash(std::vector<double>{1.0, 0.0, 2.0}, integrality) !=
          assignment_hash(std::vector<double>{2.0, 0.0, 1.0}, integrality));

    // A rounding `kAssignmentRing` rounds back is still found; one more back
    // is not.
    std::vector<uint64_t> ring;
    ring.reserve(kAssignmentRing);
    size_t next = 0;
    const auto h = [&](int i) {
        return assignment_hash(std::vector<double>{static_cast<double>(i), 0.0, 0.0}, integrality);
    };
    for (int i = 0; i < kAssignmentRing; ++i) {
        ring_push(ring, next, kAssignmentRing, h(i));
    }
    CHECK(in_ring(ring, h(0)));
    ring_push(ring, next, kAssignmentRing, h(kAssignmentRing));
    CHECK_FALSE(in_ring(ring, h(0)));
    CHECK(in_ring(ring, h(1)));

    // The gate: a/0.9 - a = a/9 < 0.005, i.e. a < 0.045.
    CHECK_FALSE(assignment_check_due(kAlphaInit));
    CHECK_FALSE(assignment_check_due(0.05));
    CHECK(assignment_check_due(0.04));
}

TEST_CASE("cuOpt cycles: the perturbation stays in bounds and on integers", "[scylla][cuopt]") {
    const std::vector<HighsVarType> integrality = {HighsVarType::kInteger, HighsVarType::kInteger,
                                                   HighsVarType::kContinuous,
                                                   HighsVarType::kInteger, HighsVarType::kInteger};
    const std::vector<double> lb = {0.0, -3.0, 0.0, -kHighsInf, 5.0};
    const std::vector<double> ub = {1.0, 4.0, 10.0, kHighsInf, 5.0};
    const std::vector<double> x0 = {1.0, 2.0, 3.7, 100.0, 5.0};
    Rng rng(3);
    int changed = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        std::vector<double> x = x0;
        pump::cuopt::perturb(x, integrality, lb, ub, rng);
        CHECK(x[2] == x0[2]);
        CHECK(x[4] == 5.0);
        for (const int j : {0, 1, 3}) {
            CHECK(x[j] == std::round(x[j]));
            CHECK(x[j] >= lb[j]);
            CHECK(x[j] <= ub[j]);
        }
        // The free column draws from the window around its value.
        CHECK(std::abs(x[3] - x0[3]) <= kInfBoundShiftWindow);
        changed += static_cast<int>(x != x0);
    }
    // The mechanism, not a rate: some trial redraws a column to a new value.
    CHECK(changed > 0);
}

TEST_CASE("cuOpt projection: the aux LP's distance is the L1 distance at an optimum",
          "[scylla][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "flugpl.mps");
    AuxPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/100000);
    REQUIRE(pdlp.initialized());
    const auto& aux = pdlp.aux_cols();
    REQUIRE_FALSE(aux.empty());  // flugpl has general integers
    const auto* model = mipsolver->model_;
    const HighsInt ncol = model->num_col_;

    // Round the relaxation's point; aux columns rounded strictly inside
    // their bounds get live rows.
    std::vector<double> c0 = model->col_cost_;
    c0.resize(ncol + aux.size(), 0.0);
    auto relax = pdlp.solve(c0, {}, {}, false, 1e-8);
    REQUIRE(relax.value_valid);
    std::vector<double> x_hat = relax.col_value;
    for (HighsInt j = 0; j < ncol; ++j) {
        if (is_integer(model->integrality_, j)) {
            x_hat[j] = std::round(x_hat[j]);
        }
    }
    std::vector<double> cost;
    std::vector<double> rows;
    pump::cuopt::build_projection(model->col_cost_, x_hat, model->integrality_, model->col_lower_,
                                  model->col_upper_, aux, /*alpha=*/0.0, 1e-6, cost, rows);
    auto proj = pdlp.solve(cost, {}, {}, false, 1e-8, {rows});
    REQUIRE(proj.value_valid);
    REQUIRE(proj.col_value.size() == static_cast<size_t>(ncol));  // aux cut off
    REQUIRE(pdlp.last_full_primal.size() == ncol + aux.size());
    int live = 0;
    for (size_t k = 0; k < aux.size(); ++k) {
        if (rows[2 * k] == -kHighsInf) {
            continue;
        }
        ++live;
        const HighsInt j = aux[k];
        CHECK(pdlp.last_full_primal[ncol + k] ==
              Catch::Approx(std::abs(proj.col_value[j] - x_hat[j])).margin(1e-5));
    }
    CHECK(live > 0);
}

namespace {

// Drives one cuOpt-variant chain attempt by attempt and checks alpha after
// each one.  An attempt of `n` rounds with no improvement leaves alpha `n`
// decays below where it started.  One with an improvement resets it to
// `kAlphaInit` before that round's decay, so it ends within `n` decays of
// `kAlphaInit`, exactly one when `n == 1`.  Returns how many `n == 1`
// improving attempts came after the first projection: those are the ones
// where a missing reset would show (alpha two or more decays down).
int drive_cuopt_alpha_chain(const char* inst, int worker_idx) {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("mip_heuristic_scylla_cuopt_pump", true);
    HighsCallback cb(&highs);
    auto mipsolver = inst == nullptr ? bare_mipsolver_on_parity(highs, cb)
                                     : build_bare_mipsolver(highs, cb, inst);
    REQUIRE(mipsolver->options_mip_->mip_heuristic_scylla_cuopt_pump);

    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);
    ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/true);
    REQUIRE(pdlp.initialized());
    std::vector<std::vector<HighsInt>> var_orders;
    var_orders.reserve(kNumFprConfigs);
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        var_orders.push_back(
            compute_var_order(*mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }
    constexpr size_t kBudget = size_t{1} << 20;
    ScyllaWorker worker(/*cuopt=*/true, problem, exec, pdlp, sink, var_orders, kBudget,
                        std::numeric_limits<size_t>::max(), /*seed=*/7, worker_idx,
                        /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    CHECK(worker.cuopt_alpha_for_test() == pump::cuopt::kAlphaInit);
    const double a1 = pump::cuopt::kAlphaInit * pump::cuopt::kAlphaDecay;
    int resets_after_first = 0;
    for (int i = 0; i < 40 && !worker.finished(); ++i) {
        const double alpha_before = worker.cuopt_alpha_for_test();
        const int rounds_before = worker.pump_rounds_for_test();
        const AttemptResult res = worker.run_attempt(1000);
        const int n = worker.pump_rounds_for_test() - rounds_before;
        if (!worker.finished()) {
            // From the first solve on (one worker: every attempt solves
            // fresh), the warm primal spans model and aux columns, also
            // before any projection, so `solve_locked` never drops it and
            // the row duals with it.
            CHECK(worker.cuopt_warm_primal_size_for_test() ==
                  static_cast<size_t>(mipsolver->model_->num_col_) + pdlp.aux_cols().size());
        }
        if (n == 0) {
            continue;
        }
        const double alpha = worker.cuopt_alpha_for_test();
        if (!res.found_improvement) {
            CHECK(alpha == Catch::Approx(alpha_before * std::pow(pump::cuopt::kAlphaDecay, n)));
        } else if (n == 1) {
            CHECK(alpha == Catch::Approx(a1));
            if (rounds_before >= 1) {
                ++resets_after_first;
            }
        } else {
            CHECK(alpha >= a1 * std::pow(pump::cuopt::kAlphaDecay, n - 1) * (1.0 - 1e-12));
        }
    }
    // The variant's cycle state (#295) replaces Mexi's window and stays
    // within its rings' capacities.
    CHECK(worker.cycle_history_size_for_test() == 0);
    CHECK(worker.cuopt_assignments_size_for_test() <=
          static_cast<size_t>(pump::cuopt::kAssignmentRing));
    CHECK(worker.cuopt_distances_size_for_test() <=
          static_cast<size_t>(pump::cuopt::kDistanceWindow));
    if (inst == nullptr) {
        CHECK(worker.pump_rounds_for_test() >= 2);
        // Integer-infeasible: every rounding is infeasible, so each fresh
        // round enters the ring.
        CHECK(worker.cuopt_assignments_size_for_test() >= 1);
    }
    return resets_after_first;
}

}  // namespace

TEST_CASE("cuOpt projection: alpha decays per projection and resets on improvement",
          "[scylla][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    // Integer-infeasible: nothing improves, so alpha only decays.
    CHECK(drive_cuopt_alpha_chain(nullptr, 0) == 0);
    // Feasible instances, every chain: each attempt's alpha must match the
    // relation above.  None of these chains improves after its first
    // projection, so the reset's discriminating case is not reached here
    // (#290 notes the gap); an improving attempt is still checked exactly.
    for (const char* inst : {"bell5.mps", "p0548.mps"}) {
        for (int w = 0; w < kNumFprConfigs; ++w) {
            static_cast<void>(drive_cuopt_alpha_chain(inst, w));
        }
    }
}

// Drives `handle_cuopt_cycles` with constructed points on the two-binary
// parity model: the order of checks and pushes, and what each cycle clears.
TEST_CASE("cuOpt cycles: the worker's detectors, perturbation and restarts",
          "[scylla][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("mip_heuristic_scylla_cuopt_pump", true);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb);
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);
    ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/true);
    REQUIRE(pdlp.initialized());
    std::vector<std::vector<HighsInt>> var_orders;
    var_orders.reserve(kNumFprConfigs);
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        var_orders.push_back(
            compute_var_order(*mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }
    ScyllaWorker worker(/*cuopt=*/true, problem, exec, pdlp, sink, var_orders, size_t{1} << 20,
                        std::numeric_limits<size_t>::max(), /*seed=*/7, 0,
                        /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    const std::vector<double> x_bar = {0.5, 0.5};  // L1 distance 1 to any 0/1 point
    const auto round = [&](std::vector<double> x_hat, bool improved = false) {
        worker.handle_cuopt_cycles(x_hat, x_bar, improved, kNoCap);
        return x_hat;
    };

    SECTION("an assignment cycle needs a settled alpha and a repeat") {
        // The first rounding has no rounding before it: no distance.
        round({0.0, 0.0});
        CHECK(worker.cuopt_assignments_size_for_test() == 1);
        CHECK(worker.cuopt_distances_size_for_test() == 0);
        // A repeat while alpha still moves: recorded, not a cycle.
        round({0.0, 0.0});
        CHECK(worker.cuopt_assignments_size_for_test() == 2);
        CHECK(worker.cuopt_distances_size_for_test() == 1);
        worker.set_cuopt_alpha_for_test(0.01);
        // Settled, but new: checked before it is pushed, so not a cycle.
        round({1.0, 0.0});
        CHECK(worker.cuopt_assignments_size_for_test() == 3);
        CHECK(worker.cuopt_distances_size_for_test() == 2);
        // Settled and a repeat: a cycle.  The FJ escape runs and, on this
        // integer-infeasible model, finds nothing, so the cycle persists:
        // the rounding and its perturbation both enter the ring, and the
        // distances are cleared.
        std::vector<double> out = {0.0, 0.0};
        const AttemptResult escape = worker.handle_cuopt_cycles(out, x_bar, false, kNoCap);
        CHECK(escape.effort > 0);
        CHECK_FALSE(escape.found_improvement);
        CHECK(worker.cuopt_assignments_size_for_test() == 5);
        CHECK(worker.cuopt_distances_size_for_test() == 0);
        for (const double v : out) {
            CHECK((v == 0.0 || v == 1.0));
        }
        // The distance window restarts from empty.
        round({1.0, 1.0});
        CHECK(worker.cuopt_distances_size_for_test() == 1);
    }

    SECTION("a distance cycle fires on a full window, not one short") {
        round({0.0, 0.0});
        for (int i = 0; i < pump::cuopt::kDistanceWindow; ++i) {
            round({0.0, 0.0});
        }
        // Every check so far saw fewer than `kDistanceWindow` distances.
        CHECK(worker.cuopt_distances_size_for_test() ==
              static_cast<size_t>(pump::cuopt::kDistanceWindow));
        const size_t ring_before = worker.cuopt_assignments_size_for_test();
        // Full and flat: a cycle.  The rounding is in the ring, so it is
        // perturbed and its result pushed once; the window is cleared.
        round({0.0, 0.0});
        CHECK(worker.cuopt_distances_size_for_test() == 0);
        CHECK(worker.cuopt_assignments_size_for_test() ==
              std::min(ring_before + 1, static_cast<size_t>(pump::cuopt::kAssignmentRing)));
    }

    SECTION("a spent attempt slice skips the escape, not the perturbation") {
        round({0.0, 0.0});
        round({0.0, 0.0});
        worker.set_cuopt_alpha_for_test(0.01);
        std::vector<double> out = {0.0, 0.0};
        CHECK(worker.handle_cuopt_cycles(out, x_bar, false, /*cap=*/0).effort == 0);
        // The cycle still restarts: rounding and perturbation enter the ring.
        CHECK(worker.cuopt_assignments_size_for_test() == 4);
        CHECK(worker.cuopt_distances_size_for_test() == 0);
    }

    SECTION("an improving round skips the detectors") {
        round({0.0, 0.0});
        round({0.0, 0.0});
        worker.set_cuopt_alpha_for_test(0.01);
        round({0.0, 0.0}, /*improved=*/true);
        CHECK(worker.cuopt_assignments_size_for_test() == 2);
        CHECK(worker.cuopt_distances_size_for_test() == 1);
    }
}

// The FJ escape (#297) on the feasible parity model `2*x0 + 2*x1 = 2`: an
// assignment cycle at the infeasible rounding (0, 0) reaches FJ before any
// perturbation, and FJ's feasible point replaces the rounding, improves the
// incumbent and restarts the descent.  No perturbation follows: FJ's point
// is not in the ring.
TEST_CASE("cuOpt cycles: a cycle reaches the FJ escape before perturbing",
          "[scylla][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("mip_heuristic_scylla_cuopt_pump", true);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0);
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);
    ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/true);
    REQUIRE(pdlp.initialized());
    std::vector<std::vector<HighsInt>> var_orders;
    var_orders.reserve(kNumFprConfigs);
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        var_orders.push_back(
            compute_var_order(*mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }
    ScyllaWorker worker(/*cuopt=*/true, problem, exec, pdlp, sink, var_orders, size_t{1} << 20,
                        std::numeric_limits<size_t>::max(), /*seed=*/7, 0,
                        /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    const std::vector<double> x_bar = {0.5, 0.5};
    std::vector<double> x_hat = {0.0, 0.0};
    CHECK(worker.handle_cuopt_cycles(x_hat, x_bar, false, kNoCap).effort == 0);
    x_hat = {0.0, 0.0};
    CHECK(worker.handle_cuopt_cycles(x_hat, x_bar, false, kNoCap).effort == 0);
    worker.set_cuopt_alpha_for_test(0.01);
    x_hat = {0.0, 0.0};
    const AttemptResult escape = worker.handle_cuopt_cycles(x_hat, x_bar, false, kNoCap);
    CHECK(escape.effort > 0);
    CHECK(escape.found_improvement);
    CHECK(x_hat[0] + x_hat[1] == 1.0);
    // The cycle's rounding and FJ's point, not a perturbation of either.
    CHECK(worker.cuopt_assignments_size_for_test() == 4);
    CHECK(worker.cuopt_distances_size_for_test() == 0);
    CHECK(worker.cuopt_alpha_for_test() == pump::cuopt::kAlphaInit);
}

// FJ on a failed rounding (#298), on the feasible parity model: a failed
// round's share accrues as credit until it reaches FJ's minimum attempt,
// and then FJ runs from the rounding and its feasible point replaces it.
TEST_CASE("cuOpt pump: a failed rounding reaches FJ once its credit is due",
          "[scylla][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("mip_heuristic_scylla_cuopt_pump", true);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0);
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);
    ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/true);
    REQUIRE(pdlp.initialized());
    std::vector<std::vector<HighsInt>> var_orders;
    var_orders.reserve(kNumFprConfigs);
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        var_orders.push_back(
            compute_var_order(*mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }
    ScyllaWorker worker(/*cuopt=*/true, problem, exec, pdlp, sink, var_orders, size_t{1} << 24,
                        std::numeric_limits<size_t>::max(), /*seed=*/7, 0,
                        /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    // A round worth just under one FJ period at the ratio: credit only.
    const auto share = [](size_t e) {
        return static_cast<size_t>(pump::cuopt::kFailedRoundingFjRatio * static_cast<double>(e));
    };
    const size_t small = kFjCallbackEffort * 4;
    REQUIRE(share(small) < kFjCallbackEffort);
    std::vector<double> x_hat = {0.0, 0.0};
    CHECK(worker.run_cuopt_failed_rounding_fj(x_hat, small, kNoCap).effort == 0);
    CHECK(worker.cuopt_fj_credit_for_test() == share(small));
    CHECK(x_hat == std::vector<double>{0.0, 0.0});
    // A spent slice skips FJ too and keeps the credit.
    CHECK(worker.run_cuopt_failed_rounding_fj(x_hat, small, /*cap=*/0).effort == 0);
    const size_t credit = 2 * share(small);
    REQUIRE(credit >= kFjCallbackEffort);
    CHECK(worker.cuopt_fj_credit_for_test() == credit);
    // Due: FJ runs from the failed rounding and finds a feasible point.
    const AttemptResult fj = worker.run_cuopt_failed_rounding_fj(x_hat, 0, kNoCap);
    CHECK(fj.effort > 0);
    CHECK(fj.found_improvement);
    CHECK(x_hat[0] + x_hat[1] == 1.0);
    CHECK(worker.cuopt_fj_credit_for_test() == credit - std::min(credit, fj.effort));
    CHECK(worker.cuopt_alpha_for_test() == pump::cuopt::kAlphaInit);
}

// The objective cut in the pump's FJ (#413), driven through the failed-rounding
// FJ, which shares `run_cuopt_fj` and its FJ with the cycle escape.  On the
// parity model at cost 1 every feasible point has `c.x = 1`, and an offset of
// 2 checks that FJ's cutoff carries it.
TEST_CASE("cuOpt pump: the pump's FJ meets the objective cut", "[scylla][cuopt][pump][cut]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0, /*cost=*/1.0);
    CscMatrix csc;
    ProblemView problem = make_problem(*mipsolver, csc);
    problem.offset = 2.0;
    ExecutionContext exec = make_exec(*mipsolver);
    std::vector<std::vector<HighsInt>> var_orders;
    var_orders.reserve(kNumFprConfigs);
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        var_orders.push_back(
            compute_var_order(*mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }
    ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/true,
                       /*objective_cut=*/true);
    REQUIRE(pdlp.initialized());
    // A round worth ten FJ periods at the ratio, so each call below runs FJ.
    const auto due = static_cast<size_t>(10.0 * static_cast<double>(kFjCallbackEffort) /
                                         pump::cuopt::kFailedRoundingFjRatio);
    // A total worth every call's due slice, so no call below runs short of
    // budget rather than of feasible points.
    const auto make_worker = [&](SolutionSink& sink) {
        return std::make_unique<ScyllaWorker>(
            /*cuopt=*/true, problem, exec, pdlp, sink, var_orders, 4 * due,
            std::numeric_limits<size_t>::max(), /*seed=*/7, 0, /*pdlp_sharers=*/1,
            WorkerTrace{0, 0});
    };
    const std::vector<double> infeasible = {0.0, 0.0};

    SECTION("built under a finite cut, then moved in place") {
        SolutionSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
        auto worker = make_worker(sink);
        // Below every feasible point: FJ reports and offers none.
        worker->set_cut_level_for_test(0.5);
        std::vector<double> x_hat = infeasible;
        const size_t built = FjWorker::models_built();
        const AttemptResult below = worker->run_cuopt_failed_rounding_fj(x_hat, due, kNoCap);
        CHECK(FjWorker::models_built() == built + 1);
        CHECK(below.effort > 0);
        CHECK_FALSE(below.found_improvement);
        CHECK(x_hat == infeasible);
        CHECK(sink.accepted() == 0);
        // Just below the feasible value, by less than FJ's `feastol`: FJ
        // would take `c.x = 1` as meeting the row were it at the level.
        worker->set_cut_level_for_test(1.0 - pump::cuopt::kCutAbsoluteMargin);
        REQUIRE(pump::cuopt::kCutAbsoluteMargin < problem.feastol);
        static_cast<void>(worker->run_cuopt_failed_rounding_fj(x_hat, due, kNoCap));
        CHECK(x_hat == infeasible);
        CHECK(sink.accepted() == 0);
        // Above it: the same FJ, its row moved in place, finds and offers one.
        worker->set_cut_level_for_test(1.5);
        const AttemptResult above = worker->run_cuopt_failed_rounding_fj(x_hat, due, kNoCap);
        CHECK(FjWorker::models_built() == built + 1);
        CHECK(above.found_improvement);
        CHECK(x_hat[0] + x_hat[1] == 1.0);
        CHECK(sink.accepted() == 1);
        CHECK(sink.best_objective() == Catch::Approx(3.0));
    }
    SECTION("built before an incumbent, then under a finite cut") {
        SolutionSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
        auto worker = make_worker(sink);
        // No cut: FJ finds a point, as it does with the option off.
        std::vector<double> x_hat = infeasible;
        REQUIRE(worker->cut_level_for_test() == kHighsInf);
        CHECK(worker->run_cuopt_failed_rounding_fj(x_hat, due, kNoCap).found_improvement);
        CHECK(x_hat[0] + x_hat[1] == 1.0);
        // Under a cut no point meets, FJ from the same start finds none: the
        // cut reached a worker whose FJ was built without a cutoff row.
        // FJ's model is built once more, now with the row.
        worker->set_cut_level_for_test(0.5);
        x_hat = infeasible;
        const size_t built = FjWorker::models_built();
        const AttemptResult under = worker->run_cuopt_failed_rounding_fj(x_hat, due, kNoCap);
        CHECK(FjWorker::models_built() == built + 1);
        CHECK(under.effort > 0);
        CHECK(x_hat == infeasible);
        CHECK(sink.accepted() == 1);
    }
}

namespace {

// Every offer the sink accepted: objective, point and reported effort.
class PumpOfferLog : public SolutionSink {
public:
    using SolutionSink::SolutionSink;
    struct Offer {
        double objective;
        std::vector<double> x;
        size_t effort_at;
        bool operator==(const Offer&) const = default;
    };
    std::mutex mtx;
    std::vector<Offer> offers;

private:
    void on_accept(double obj, const std::vector<double>& x, int /*source*/,
                   const WorkerTrace& /*trace*/, size_t effort_at) override {
        std::scoped_lock guard(mtx);
        offers.push_back({obj, x, effort_at});
    }
};

// One escape or failed-rounding FJ run's results.
struct PumpFjRun {
    size_t effort;
    bool improved;
    std::vector<double> x_hat;
    bool operator==(const PumpFjRun&) const = default;
};

}  // namespace

// The pump keeps one FJ for its escape and its failed-rounding FJ (#323):
// a worker that resets it searches as one that builds a fresh FJ for every
// run, run for run and offer for offer, with the escape held to its budget
// and the failed-rounding FJ not, on the same model.
TEST_CASE("cuOpt pump: one reset FJ escapes as fresh ones do", "[scylla][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    for (const char* inst : {"gt2.mps", "p01.mps"}) {
        INFO(inst);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        highs.setOptionValue("mip_heuristic_scylla_cuopt_pump", true);
        HighsCallback cb(&highs);
        auto mipsolver = build_bare_mipsolver(highs, cb, inst);
        CscMatrix csc;
        const ProblemView problem = make_problem(*mipsolver, csc);
        ExecutionContext exec = make_exec(*mipsolver);
        ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/true);
        REQUIRE(pdlp.initialized());
        std::vector<std::vector<HighsInt>> var_orders;
        var_orders.reserve(kNumFprConfigs);
        Rng order_rng(11);
        for (int i = 0; i < kNumFprConfigs; ++i) {
            var_orders.push_back(compute_var_order(*mipsolver, kFprConfigs[i].strat.var_strategy,
                                                   order_rng, nullptr));
        }
        PumpOfferLog kept_sink(*problem.integrality, 0);
        PumpOfferLog fresh_sink(*problem.integrality, 0);
        const auto make_worker = [&](SolutionSink& sink) {
            return std::make_unique<ScyllaWorker>(
                /*cuopt=*/true, problem, exec, pdlp, sink, var_orders, size_t{1} << 26,
                std::numeric_limits<size_t>::max(),
                /*seed=*/7, 0, /*pdlp_sharers=*/1, WorkerTrace{0, 0});
        };
        auto kept = make_worker(kept_sink);
        auto fresh = make_worker(fresh_sink);
        // The rounding every run starts from: 0 clamped into each column's
        // bounds.  The first call records it in the ring; with alpha settled,
        // every later one is an assignment cycle, so it runs the escape.
        std::vector<double> x0(static_cast<size_t>(problem.ncol));
        for (HighsInt j = 0; j < problem.ncol; ++j) {
            x0[j] = std::clamp(0.0, (*problem.col_lower)[j], (*problem.col_upper)[j]);
        }
        constexpr size_t kSlice = size_t{1} << 21;
        // A round worth twice FJ's period at the ratio, so each failed
        // rounding's FJ is due.
        const auto due = static_cast<size_t>(2.0 * static_cast<double>(kFjCallbackEffort) /
                                             pump::cuopt::kFailedRoundingFjRatio);
        const auto run = [&](ScyllaWorker& w, bool escape, bool drop) {
            if (drop) {
                w.drop_fj_for_test();
            }
            w.set_cuopt_alpha_for_test(0.01);
            std::vector<double> x = x0;
            const AttemptResult r = escape ? w.handle_cuopt_cycles(x, x0, false, kSlice)
                                           : w.run_cuopt_failed_rounding_fj(x, due, kSlice);
            return PumpFjRun{r.effort, r.found_improvement, x};
        };
        int escapes = 0;
        int failed_rounding_runs = 0;
        size_t kept_models = 0;
        for (int i = 0; i < 10; ++i) {
            const bool escape = i % 2 == 0;
            INFO("run " << i << (escape ? " escape" : " failed rounding"));
            if (i == 5) {
                // The slot rebuilds its worker, as `scylla::run` does: the
                // kept FJ passes to the new worker, the fresh side starts over.
                auto rebuilt = make_worker(kept_sink);
                rebuilt->take_fj(*kept);
                kept = std::move(rebuilt);
                fresh = make_worker(fresh_sink);
            }
            const size_t before = FjWorker::models_built();
            const PumpFjRun a = run(*kept, escape, /*drop=*/false);
            kept_models += FjWorker::models_built() - before;
            const PumpFjRun b = run(*fresh, escape, /*drop=*/true);
            CHECK(a == b);
            if (a.effort > 0) {
                ++(escape ? escapes : failed_rounding_runs);
            }
        }
        REQUIRE(kept_sink.offers == fresh_sink.offers);
        // Not vacuous: both kinds ran FJ several times on the kept worker,
        // and FJ found something.
        CHECK_FALSE(kept_sink.offers.empty());
        CHECK(escapes >= 3);
        CHECK(failed_rounding_runs >= 3);
        // One model for the slot, across its rebuild.
        CHECK(kept_models == 1);
        CHECK(kept->total_effort() == fresh->total_effort());
    }
}

// bell5 has general integers, so the dispatch's LP carries aux columns.
TEST_CASE("cuOpt projection: a dispatch finds a feasible point", "[scylla][cuopt][pump]") {
    // `HighsMipSolverData::init` reads `parallel::num_threads()`.
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("mip_heuristic_scylla_cuopt_pump", true);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "bell5.mps");
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    // One worker and no patience short of the budget: a single attempt costs
    // about 2^20 here, so a tighter gate with several workers let whichever
    // attempt returned first without a point end the dispatch.
    exec.num_workers = 1;
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);
    constexpr size_t kBudget = size_t{1} << 22;
    const DispatchOutcome out =
        scylla::run(*mipsolver, problem, make_budget(kBudget, 1, kBudget), exec, sink);
    CHECK(out.effort > 0);
    // Only Scylla offered into this sink, and the bare solver has no
    // incumbent of its own.
    CHECK(sink.best_objective() < kHighsInf);
}

// Peers contend for the shared LP and swap its aux row bounds between solves.
// Which of them finds a point is the schedule's call, so only the spend is
// asserted.
TEST_CASE("cuOpt projection: workers sharing the LP finish a dispatch", "[scylla][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("mip_heuristic_scylla_cuopt_pump", true);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "bell5.mps");
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    IncumbentSink sink(*mipsolver, kSolutionSourceHeuristic);
    constexpr size_t kBudget = size_t{1} << 22;
    const DispatchOutcome out = scylla::run(
        *mipsolver, problem, make_budget(kBudget, exec.num_workers, kBudget), exec, sink);
    CHECK(out.effort > 0);
}

// The objective cut (#412): cuOpt's `obj <= best - max(|0.001 best|, 1e-7)`
// as one row of the projection LP, built relaxed and moved by each solve.
namespace {

// Records the cut level each solve ran under.  `infeasible_below` stands in
// for PDLP's infeasibility detection on the parity model, where every LP
// point costs the same: a cut below it is answered `kInfeasible` without a
// solve, so the chain's stop does not hang on whether cuPDLP-C detects it
// within the cap.
class CutPdlp : public ContestedPdlp {
public:
    CutPdlp(HighsMipSolver& mipsolver, bool aux_distance = false)
        : ContestedPdlp(mipsolver, /*pdlp_iter_cap=*/100000, aux_distance,
                        /*objective_cut=*/true) {}
    std::vector<double> cut_levels;
    double infeasible_below = -kHighsInf;
    // Stands in for an unbounded projection: a solve with any nonzero cost
    // ends `kUnboundedOrInfeasible` after `kUnboundedIters`, as cuPDLP-C
    // reports either; a zero-cost one goes to the real solver.
    bool unbounded_costed = false;
    static constexpr HighsInt kUnboundedIters = 17;

protected:
    SolveResult solve_locked(const std::vector<double>& modified_cost,
                             const std::vector<double>& warm_start_col_value,
                             const std::vector<double>& warm_start_row_dual, bool warm_start_valid,
                             double epsilon, double time_limit, const RowBounds& rows) override {
        cut_levels.push_back(rows.cut_upper);
        if (rows.cut_upper < infeasible_below) {
            SolveResult r;
            r.status = HighsStatus::kOk;
            r.model_status = HighsModelStatus::kInfeasible;
            return r;
        }
        if (unbounded_costed &&
            std::ranges::any_of(modified_cost, [](double c) { return c != 0.0; })) {
            SolveResult r;
            r.status = HighsStatus::kOk;
            r.model_status = HighsModelStatus::kUnboundedOrInfeasible;
            r.pdlp_iters = kUnboundedIters;
            r.value_valid = true;
            r.col_value.assign(modified_cost.size(), 0.0);
            return r;
        }
        return ContestedPdlp::solve_locked(modified_cost, warm_start_col_value, warm_start_row_dual,
                                           warm_start_valid, epsilon, time_limit, rows);
    }
};

std::vector<std::vector<HighsInt>> dispatch_var_orders(HighsMipSolver& mipsolver) {
    std::vector<std::vector<HighsInt>> var_orders;
    var_orders.reserve(kNumFprConfigs);
    Rng order_rng(11);
    for (int i = 0; i < kNumFprConfigs; ++i) {
        var_orders.push_back(
            compute_var_order(mipsolver, kFprConfigs[i].strat.var_strategy, order_rng, nullptr));
    }
    return var_orders;
}

}  // namespace

TEST_CASE("Objective cut: one row, relaxed until a level, moved down only", "[scylla][cut]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    // x0 + x1 = 1 at cost 1 each: every LP point costs 1.
    auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0, /*cost=*/1.0);
    CutPdlp pdlp(*mipsolver);
    REQUIRE(pdlp.initialized());
    REQUIRE(pdlp.has_objective_cut());
    const std::vector<double>& cost = mipsolver->model_->col_cost_;
    const size_t lp_rows = static_cast<size_t>(mipsolver->model_->num_row_) + 1;

    // No level: the row is there (its dual included) and relaxed.
    auto relaxed = pdlp.solve(cost, {}, {}, false, 1e-8);
    REQUIRE(relaxed.value_valid);
    CHECK(relaxed.row_dual.size() == lp_rows);
    CHECK(pdlp.cut_levels.back() == kHighsInf);
    CHECK(pdlp.cut_moves().empty());

    // A level above the optimum: warm-started from the relaxed solve, whose
    // `row_dual` still fits, and the LP keeps its shape.
    auto cut = pdlp.solve(cost, relaxed.col_value, relaxed.row_dual, true, 1e-8, {{}, 1.5});
    REQUIRE(cut.value_valid);
    CHECK(cut.model_status == HighsModelStatus::kOptimal);
    CHECK(cut.row_dual.size() == lp_rows);
    CHECK(pdlp.cut_levels.back() == 1.5);

    // A caller with an older, higher level runs under the lower one; a lower
    // level replaces it.
    static_cast<void>(pdlp.solve(cost, cut.col_value, cut.row_dual, true, 1e-8, {{}, 3.0}));
    CHECK(pdlp.cut_levels.back() == 1.5);
    auto lower = pdlp.solve(cost, cut.col_value, cut.row_dual, true, 1e-8, {{}, 1.2});
    CHECK(lower.model_status == HighsModelStatus::kOptimal);
    CHECK(lower.row_dual.size() == lp_rows);
    CHECK(pdlp.cut_moves() == std::vector<double>{1.5, 1.2});
    CHECK(pdlp.cut_infeasible_at() == -kHighsInf);

    // An unbounded projection under a finite cut stops only its caller: the
    // zero-cost re-solve under the same cut finds the LP feasible, so no
    // level is recorded, and the re-solve's iterations are reported too.
    pdlp.unbounded_costed = true;
    const size_t solves = pdlp.cut_levels.size();
    auto unbounded = pdlp.solve(cost, {}, {}, false, 1e-8, {{}, 1.1});
    CHECK(pdlp.cut_levels.size() == solves + 2);
    CHECK(pdlp.cut_levels.back() == 1.1);
    CHECK_FALSE(unbounded.value_valid);
    CHECK(unbounded.model_status == HighsModelStatus::kUnboundedOrInfeasible);
    CHECK(unbounded.pdlp_iters >= CutPdlp::kUnboundedIters);
    CHECK(pdlp.cut_infeasible_at() == -kHighsInf);
    pdlp.unbounded_costed = false;

    // An infeasible solve under a finite cut records its level.
    pdlp.infeasible_below = 1.0;
    auto infeasible = pdlp.solve(cost, {}, {}, false, 1e-8, {{}, 0.5});
    CHECK(infeasible.model_status == HighsModelStatus::kInfeasible);
    CHECK(pdlp.cut_infeasible_at() == 0.5);
}

TEST_CASE("Objective cut: no row without a cost, and beside the aux rows", "[scylla][cut]") {
    highs::parallel::initialize_scheduler();
    {
        Highs highs;
        highs.setOptionValue("output_flag", false);
        HighsCallback cb(&highs);
        auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0, /*cost=*/0.0);
        CutPdlp pdlp(*mipsolver);
        REQUIRE(pdlp.initialized());
        CHECK_FALSE(pdlp.has_objective_cut());
    }
    // The cuOpt variant: the cut row follows the `2 naux` aux rows.
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "flugpl.mps");
    CutPdlp pdlp(*mipsolver, /*aux_distance=*/true);
    REQUIRE(pdlp.initialized());
    REQUIRE(pdlp.has_objective_cut());
    const auto naux = pdlp.aux_cols().size();
    REQUIRE(naux > 0);
    std::vector<double> c0 = mipsolver->model_->col_cost_;
    c0.resize(c0.size() + naux, 0.0);
    auto relaxed = pdlp.solve(c0, {}, {}, false, 1e-8);
    REQUIRE(relaxed.value_valid);
    CHECK(relaxed.row_dual.size() ==
          static_cast<size_t>(mipsolver->model_->num_row_) + (2 * naux) + 1);
    CHECK(relaxed.col_value.size() == static_cast<size_t>(mipsolver->model_->num_col_));
}

TEST_CASE(
    "Objective cut: the pump sets it from the sink, moves it, and stops under an "
    "infeasible one",
    "[scylla][cut][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0, /*cost=*/1.0);
    CscMatrix csc;
    // An offset of 2: the pool's objectives carry it, the cut row's `c.x`
    // does not, and the margin is taken on `c.x`, as cuOpt's is.
    ProblemView problem = make_problem(*mipsolver, csc);
    REQUIRE(problem.offset == 0.0);
    problem.offset = 2.0;
    ExecutionContext exec = make_exec(*mipsolver);
    const auto var_orders = dispatch_var_orders(*mipsolver);
    CutPdlp pdlp(*mipsolver);
    REQUIRE(pdlp.has_objective_cut());
    // Every LP point has `c.x = 1`, so any cut below 1 is infeasible.
    pdlp.infeasible_below = 1.0;

    // A plain sink seeded with a worse incumbent than the pump will find: the
    // pool takes the point as given, at `c.x = 5`.
    SolutionSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
    REQUIRE(sink.offer(7.0, {1.0, 1.0}, WorkerTrace{0, 0}, 0).improved_incumbent);

    constexpr size_t kBudget = size_t{1} << 20;
    const auto make_worker = [&](uint32_t seed) {
        return std::make_unique<ScyllaWorker>(
            /*cuopt=*/false, problem, exec, pdlp, sink, var_orders, kBudget,
            /*stale_budget=*/std::numeric_limits<size_t>::max(), seed, /*worker_idx=*/0,
            /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    };
    auto worker = make_worker(7);
    for (int i = 0; i < 8 && !worker->finished(); ++i) {
        static_cast<void>(worker->run_attempt(kBudget));
    }

    // The first solve runs under the seeded best's cut, the pump finds the
    // `c.x = 1` point under it, and the next solve's cut is cuOpt's level
    // below that, which this LP cannot meet: the chain stops there.  A margin
    // taken on the offset-carrying best would put the first cut at
    // 7 - 0.007 - 2 = 4.993 and the second at 3 - 0.003 - 2 = 0.997.
    REQUIRE(pdlp.cut_levels.size() >= 2);
    CHECK(pdlp.cut_levels.front() == Catch::Approx(5.0 - 0.005).epsilon(0.0).margin(1e-9));
    CHECK(pdlp.cut_levels.back() == Catch::Approx(1.0 - 0.001).epsilon(0.0).margin(1e-9));
    CHECK(pdlp.cut_moves().size() == 2);
    CHECK(pdlp.cut_infeasible_at() == Catch::Approx(1.0 - 0.001).epsilon(0.0).margin(1e-9));
    CHECK(sink.best_objective() == Catch::Approx(3.0));
    CHECK(worker->cut_improvements() == 1);
    CHECK(worker->finished());

    // A rebuilt worker on the same LP reads the same best, whose cut is
    // already proven infeasible: it stops at no effort and without a solve,
    // which is what retires the slot.
    const size_t solves = pdlp.cut_levels.size();
    auto rebuilt = make_worker(8);
    const AttemptResult again = rebuilt->run_attempt(kBudget);
    CHECK(again.effort == 0);
    CHECK(rebuilt->finished());
    CHECK(pdlp.cut_levels.size() == solves);
}

// The same stop on the real solver: cuPDLP-C ends an infeasible LP on
// `INFEASIBLE_OR_UNBOUNDED`, which under a finite cut is the proof, and the
// solve that proved it is charged.
TEST_CASE("Objective cut: a real PDLP solve under an infeasible cut stops the chain",
          "[scylla][cut][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0, /*cost=*/1.0);
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    const auto var_orders = dispatch_var_orders(*mipsolver);
    ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/100000, /*aux_distance=*/false,
                       /*objective_cut=*/true);
    REQUIRE(pdlp.has_objective_cut());
    // A best seeded well below the LP bound of 1, so the first cut is
    // infeasible by far more than the pump's loose PDLP tolerance (its
    // epsilon starts at `kEpsilonInit`), which would accept a cut 0.1% below
    // the bound as met.
    SolutionSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
    REQUIRE(sink.offer(0.5, {1.0, 0.0}, WorkerTrace{0, 0}, 0).improved_incumbent);
    constexpr size_t kBudget = size_t{1} << 20;
    ScyllaWorker worker(/*cuopt=*/false, problem, exec, pdlp, sink, var_orders, kBudget,
                        /*stale_budget=*/std::numeric_limits<size_t>::max(), /*seed=*/7,
                        /*worker_idx=*/0, /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    const AttemptResult attempt = worker.run_attempt(kBudget);
    CHECK(worker.finished());
    CHECK(pdlp.cut_infeasible_at() == Catch::Approx(0.5 - 0.0005));
    CHECK(attempt.effort > 0);
    CHECK(worker.fresh_solves() == 0);
    CHECK(sink.accepted() == 1);
}

TEST_CASE("Objective cut: before an incumbent the row stays relaxed", "[scylla][cut][pump]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    // Integer-infeasible, so no incumbent ever arrives.
    auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/1.0, /*cost=*/1.0);
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    ExecutionContext exec = make_exec(*mipsolver);
    const auto var_orders = dispatch_var_orders(*mipsolver);
    CutPdlp pdlp(*mipsolver);
    REQUIRE(pdlp.has_objective_cut());
    SolutionSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
    constexpr size_t kBudget = size_t{1} << 20;
    ScyllaWorker worker(/*cuopt=*/false, problem, exec, pdlp, sink, var_orders, kBudget,
                        /*stale_budget=*/std::numeric_limits<size_t>::max(), /*seed=*/7,
                        /*worker_idx=*/0, /*pdlp_sharers=*/1, WorkerTrace{0, 0});
    static_cast<void>(worker.run_attempt(kBudget));
    REQUIRE(pdlp.cut_levels.size() >= 2);
    CHECK(std::ranges::all_of(pdlp.cut_levels, [](double l) { return l == kHighsInf; }));
    CHECK(pdlp.cut_moves().empty());
    CHECK(worker.cut_level_for_test() == kHighsInf);
}

// The rounding's rows (#415): the model's, then the cut over the costed
// columns at their costs, free until a worker moves it, in both matrix forms,
// with its locks counted as an upper-bounded row's.
TEST_CASE("Objective cut: the rounding's view carries the cut row", "[scylla][cut]") {
    highs::parallel::initialize_scheduler();
    for (const double cost : {1.0, -1.0}) {
        INFO("cost " << cost);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        HighsCallback cb(&highs);
        auto mipsolver = bare_mipsolver_on_parity(highs, cb, /*rhs=*/2.0, cost);
        CscMatrix csc;
        const ProblemView problem = make_problem(*mipsolver, csc);
        const ObjectiveCutRows rows(problem);
        const ProblemView& view = rows.view;
        const HighsInt cut = problem.nrow;
        REQUIRE(view.nrow == problem.nrow + 1);
        CHECK(view.ncol == problem.ncol);
        CHECK(view.nnz == problem.nnz + 2);
        CHECK(view.incumbent.empty());
        for (HighsInt i = 0; i < problem.nrow; ++i) {
            CHECK((*view.row_lower)[i] == (*problem.row_lower)[i]);
            CHECK((*view.row_upper)[i] == (*problem.row_upper)[i]);
        }
        CHECK((*view.row_lower)[cut] == -kHighsInf);
        CHECK((*view.row_upper)[cut] == kHighsInf);
        const HighsInt start = (*view.ar_start)[cut];
        REQUIRE((*view.ar_start)[cut + 1] - start == 2);
        for (HighsInt j = 0; j < problem.ncol; ++j) {
            CHECK((*view.ar_index)[start + j] == j);
            CHECK((*view.ar_value)[start + j] == cost);
            // Column-wise, the cut is each column's last entry.
            const HighsInt end = view.csc->col_start[j + 1];
            CHECK(end - view.csc->col_start[j] ==
                  problem.csc->col_start[j + 1] - problem.csc->col_start[j] + 1);
            CHECK(view.csc->col_row[end - 1] == cut);
            CHECK(view.csc->col_val[end - 1] == cost);
            CHECK((*view.uplocks)[j] == (*problem.uplocks)[j] + (cost > 0 ? 1 : 0));
            CHECK((*view.downlocks)[j] == (*problem.downlocks)[j] + (cost < 0 ? 1 : 0));
        }
    }
}

// The order `PropEngine::set_sorted_row` asks for, on unequal costs of both
// signs: descending `|cost| * range`, each entry with its own column's cost.
TEST_CASE("Objective cut: the cut row's entries are sorted by weight", "[scylla][cut]") {
    highs::parallel::initialize_scheduler();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    auto mipsolver = build_bare_mipsolver(highs, cb, "flugpl.mps");
    CscMatrix csc;
    ProblemView problem = make_problem(*mipsolver, csc);
    // Costs that rise with the column, so column order is not the sorted one.
    std::vector<double> cost(static_cast<size_t>(problem.ncol));
    for (HighsInt j = 0; j < problem.ncol; ++j) {
        cost[j] = (j % 2 == 0 ? 1.0 : -1.0) * (1.0 + j);
    }
    cost[0] = 0.0;
    problem.col_cost = &cost;
    const ObjectiveCutRows rows(problem);
    const HighsInt begin = (*rows.view.ar_start)[problem.nrow];
    const HighsInt end = (*rows.view.ar_start)[problem.nrow + 1];
    REQUIRE(end - begin == problem.ncol - 1);
    const auto weight = [&](HighsInt k) {
        const HighsInt j = (*rows.view.ar_index)[k];
        return std::abs(cost[j]) * ((*problem.col_upper)[j] - (*problem.col_lower)[j]);
    };
    bool in_column_order = true;
    for (HighsInt k = begin; k < end; ++k) {
        CHECK((*rows.view.ar_value)[k] == cost[(*rows.view.ar_index)[k]]);
        if (k > begin) {
            CHECK(weight(k) <= weight(k - 1));
            in_column_order =
                in_column_order && (*rows.view.ar_index)[k] > (*rows.view.ar_index)[k - 1];
        }
    }
    CHECK_FALSE(in_column_order);
}

// A rounding under a slack cut reads the cut row as a prefix.  Equality rows
// lock every column on both sides, so Phase 1 batch-fixes none and each pair
// is fixed by a propagation that pops the cut row; a full scan of it at each
// costs its length times the pairs, twice the bound.
TEST_CASE("Objective cut: a rounding reads the cut row as a prefix", "[scylla][cut]") {
    highs::parallel::initialize_scheduler();
    constexpr HighsInt kNcol = 600;
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsCallback cb(&highs);
    for (HighsInt j = 0; j < kNcol; ++j) {
        highs.addCol(1.0, 0.0, 1.0, 0, nullptr, nullptr);
        highs.changeColIntegrality(j, HighsVarType::kInteger);
    }
    for (HighsInt j = 0; j < kNcol; j += 2) {
        const auto idx = std::to_array<HighsInt>({j, j + 1});
        const auto val = std::to_array<double>({1.0, 1.0});
        highs.addRow(1.0, 1.0, 2, idx.data(), val.data());
    }
    auto mipsolver = bare_mipsolver_of(highs, cb);
    CscMatrix csc;
    const ProblemView problem = make_problem(*mipsolver, csc);
    REQUIRE(problem.ncol == kNcol);
    ExecutionContext exec = make_exec(*mipsolver);
    const auto var_orders = dispatch_var_orders(*mipsolver);
    ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/false,
                       /*objective_cut=*/true);
    const ObjectiveCutRows rows(problem);
    SolutionSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
    constexpr size_t kBudget = size_t{1} << 24;
    ScyllaWorker worker(/*cuopt=*/false, problem, exec, pdlp, sink, var_orders, kBudget,
                        std::numeric_limits<size_t>::max(), /*seed=*/7, /*worker_idx=*/0,
                        /*pdlp_sharers=*/1, WorkerTrace{0, 0}, /*improvement_gen=*/nullptr, &rows);
    worker.set_cut_level_for_test(kNcol + 1.0);
    const HeuristicResult r = worker.round_for_test(std::vector<double>(kNcol, 0.0), kBudget);
    REQUIRE(r.found_feasible);
    CHECK(r.effort < static_cast<size_t>(kNcol) * kNcol / 4);
}

// The rounding under the cut (#415), on each FPR config: at `+inf` a worker
// with the cut rows rounds as one without, draw for draw; at a level just
// below a feasible point, a rounding it calls feasible never violates the
// cut, where the rounding without the cut can come back above it.
TEST_CASE("Objective cut: a rounding under the cut never violates it", "[scylla][cut][pump]") {
    highs::parallel::initialize_scheduler();
    int rounded_from_feasible = 0;
    int excluded_without_cut = 0;
    for (const char* inst : {"flugpl.mps", "egout.mps", "gt2.mps", "p01.mps"}) {
        INFO(inst);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        HighsCallback cb(&highs);
        auto mipsolver = build_bare_mipsolver(highs, cb, inst);
        CscMatrix csc;
        const ProblemView problem = make_problem(*mipsolver, csc);
        ExecutionContext exec = make_exec(*mipsolver);
        const auto var_orders = dispatch_var_orders(*mipsolver);
        ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/false,
                           /*objective_cut=*/true);
        REQUIRE(pdlp.has_objective_cut());
        const ObjectiveCutRows rows(problem);
        SolutionSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
        constexpr size_t kBudget = size_t{1} << 24;
        // Each column at the bound nearest zero: a start, not a feasible point.
        std::vector<double> start(static_cast<size_t>(problem.ncol));
        for (HighsInt j = 0; j < problem.ncol; ++j) {
            start[j] = std::clamp(0.0, (*problem.col_lower)[j], (*problem.col_upper)[j]);
        }
        const auto cut_activity = [&](const std::vector<double>& x) {
            return problem.objective(x) - problem.offset;
        };
        for (int w = 0; w < kNumFprConfigs; ++w) {
            INFO("config " << w);
            const auto make = [&](const ObjectiveCutRows* cut_rows) {
                return std::make_unique<ScyllaWorker>(
                    /*cuopt=*/false, problem, exec, pdlp, sink, var_orders, kBudget,
                    std::numeric_limits<size_t>::max(), /*seed=*/7, w, /*pdlp_sharers=*/1,
                    WorkerTrace{w, 0}, /*improvement_gen=*/nullptr, cut_rows);
            };
            auto plain = make(nullptr);
            auto with_cut = make(&rows);
            const HeuristicResult a = plain->round_for_test(start, kBudget);
            const HeuristicResult b = with_cut->round_for_test(start, kBudget);
            CHECK(a.found_feasible == b.found_feasible);
            CHECK(a.solution == b.solution);
            if (!a.found_feasible) {
                continue;
            }
            ++rounded_from_feasible;
            const double obj = cut_activity(a.solution);
            const double level = obj - std::max(std::abs(pump::cuopt::kCutRelativeMargin * obj),
                                                pump::cuopt::kCutAbsoluteMargin);
            plain->set_cut_level_for_test(level);
            with_cut->set_cut_level_for_test(level);
            const HeuristicResult p = plain->round_for_test(a.solution, kBudget);
            const HeuristicResult q = with_cut->round_for_test(a.solution, kBudget);
            if (p.found_feasible && cut_activity(p.solution) > level) {
                ++excluded_without_cut;
            }
            if (q.found_feasible) {
                // The row sits `feastol` below the level, so FPR's own
                // tolerance never lets the level itself through.
                CHECK(cut_activity(q.solution) <= level);
                CHECK(q.objective == Catch::Approx(problem.objective(q.solution)));
            }
        }
    }
    // The mechanism ran: roundings started from feasible points, and some
    // that the cut excludes came back feasible without it.
    CHECK(rounded_from_feasible > 0);
    CHECK(excluded_without_cut > 0);
}

// The option end to end, on the cuOpt variant: a solve reads it into the
// setup, whose `[ScyllaCut]` summary is logged only when the cut is on, and
// only then.
TEST_CASE("Objective cut: the option reaches the dispatch and its log", "[scylla][cut][cuopt]") {
    const std::regex re(R"(\[ScyllaCut\] moves=(\d+) improvements=(\d+) infeasible_at=)");
    const auto summaries = [&](bool on) {
        const std::vector<std::string> lines = solve_capturing_log("flugpl.mps", [&](Highs& h) {
            h.setOptionValue("log_dev_level", 3);
            select_heuristics(h, "scylla");
            enable_scylla(h);
            require_option(h, "mip_heuristic_scylla_cuopt_pump", true);
            require_option(h, "mip_heuristic_scylla_objective_cut", on);
        });
        return std::ranges::count_if(
            lines, [&](const std::string& line) { return std::regex_search(line, re); });
    };
    CHECK(summaries(true) >= 1);
    CHECK(summaries(false) == 0);
}

// The pump end to end on the cuOpt variant (#415, #413's first criterion):
// with the LP's and FJ's cut on in both runs, a worker whose rounding also
// carries the cut offers a point better than any the worker without it
// offered, on the same seed and effort.  Effort-bounded and on one thread, so
// both runs are deterministic.
TEST_CASE("Objective cut: the rounding's cut lets the pump improve further",
          "[scylla][cut][cuopt][pump]") {
    highs::parallel::initialize_scheduler();
    for (const char* inst : {"egout.mps", "gt2.mps"}) {
        INFO(inst);
        const auto best = [&](bool rounding_cut) {
            Highs highs;
            highs.setOptionValue("output_flag", false);
            HighsCallback cb(&highs);
            auto mipsolver = build_bare_mipsolver(highs, cb, inst);
            CscMatrix csc;
            const ProblemView problem = make_problem(*mipsolver, csc);
            ExecutionContext exec = make_exec(*mipsolver);
            const auto var_orders = dispatch_var_orders(*mipsolver);
            ContestedPdlp pdlp(*mipsolver, /*pdlp_iter_cap=*/1000, /*aux_distance=*/true,
                               /*objective_cut=*/true);
            REQUIRE(pdlp.has_objective_cut());
            std::unique_ptr<ObjectiveCutRows> rows;
            if (rounding_cut) {
                rows = std::make_unique<ObjectiveCutRows>(problem);
            }
            core_test::BestSink sink(mipsolver->model_->integrality_, kSolutionSourceHeuristic);
            constexpr size_t kBudget = size_t{1} << 22;
            ScyllaWorker worker(/*cuopt=*/true, problem, exec, pdlp, sink, var_orders, kBudget,
                                std::numeric_limits<size_t>::max(), /*seed=*/7, /*worker_idx=*/0,
                                /*pdlp_sharers=*/1, WorkerTrace{0, 0},
                                /*improvement_gen=*/nullptr, rows.get());
            static_cast<void>(worker.run_attempt(kBudget));
            REQUIRE(sink.found);
            return sink.objective;
        };
        CHECK(best(true) < best(false));
    }
}
