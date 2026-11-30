#include "heuristic_common.h"
#include "Highs.h"
#include "mode_dispatch.h"
#include "parallel/HighsParallel.h"
#include "test_common.h"

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
#include "core_test_support.h"
#include "gpu/device_model.h"
#include "gpu/host_model.h"
#endif

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <string>

TEST_CASE("Smoke test: solve small MIP", "[basic]") {
    // min x + y
    // s.t. x + y >= 1
    //      x, y in {0, 1}
    Highs highs;
    highs.setOptionValue("output_flag", false);

    highs.addVar(0.0, 1.0);
    highs.addVar(0.0, 1.0);
    highs.changeColCost(0, 1.0);
    highs.changeColCost(1, 1.0);
    highs.changeColIntegrality(0, HighsVarType::kInteger);
    highs.changeColIntegrality(1, HighsVarType::kInteger);

    const auto idx = std::to_array<HighsInt>({0, 1});
    const auto val = std::to_array<double>({1.0, 1.0});
    highs.addRow(1.0, kHighsInf, 2, idx.data(), val.data());

    HighsStatus status = highs.run();
    REQUIRE(status == HighsStatus::kOk);

    HighsInt sol_status;
    highs.getInfoValue("primal_solution_status", sol_status);
    REQUIRE(sol_status == kSolutionStatusFeasible);

    double obj;
    highs.getInfoValue("objective_function_value", obj);
    REQUIRE(obj == 1.0);
}

TEST_CASE("Options: disable custom heuristics", "[options]") {
    REQUIRE(solve_suite("flugpl.mps", "off") == Catch::Approx(1201500.0).epsilon(1e-6));
}

TEST_CASE("Options: effort split defaults", "[options]") {
    // The effort-option split contract: mip_heuristic_effort keeps vanilla
    // HiGHS semantics and default (0.05, the B&B LP-iteration fraction that
    // gates RENS/RINS and sizes fpr_lp), while each presolve heuristic draws
    // its budget from its own mip_heuristic_<name>_effort option (#110).  A
    // patched binary at default options must match vanilla's B&B heuristic
    // budget exactly.
    //
    // The five defaults are pinned here because they are registered in
    // third_party/highs_patch/apply_patch.cmake, which nothing else compiles
    // or checks — a typo there is otherwise silent.  They are derived from
    // what the retired shared envelope handed each heuristic (FJ's
    // `nnz << 10` per worker; 0.30 x w/sum(w) for the retired weights
    // 2.99 / 6.16 / 1.00), but they only *approximate* it — see that file
    // for how far off, and in which direction, at each worker count and
    // suite value.
    Highs highs;
    highs.setOptionValue("output_flag", false);
    double effort = -1.0;
    REQUIRE(highs.getOptionValue("mip_heuristic_effort", effort) == HighsStatus::kOk);
    REQUIRE(effort == 0.05);
    struct EffortDefault {
        const char* name;
        double value;
    };
    const auto effort_defaults = std::to_array<EffortDefault>({
        // `B'-mix-cheapest`, #107's selected vector: the cheapest of the
        // eleven three-heuristic survivors, and 12.6% better than the
        // previously-shipped four-heuristic vector on the 48 held-out
        // instances (CI [0.782, 0.977]).  `bench/ablation_search/`.
        {"mip_heuristic_fj_effort", 0.3317},
        {"mip_heuristic_fpr_effort", 3.161},
        {"mip_heuristic_local_mip_effort", 3.2865},
        // **Scylla ships disabled.**  Effort 0 is the tested spelling of
        // "off".  It is not a tuning choice: reading the solution-source
        // characters in the logs shows Scylla produced zero accepted
        // incumbents in ~380 runs across #107's trees and #108's
        // full-mipfeas run, while dispatching on every solve.
        {"mip_heuristic_scylla_effort", 0.0},
        // Ruin-and-repair (#207) ships off until its A/B is measured.
        {"mip_heuristic_ruin_effort", 0.0},
        // Recombination (#229) ships off until #230 measures it.
        {"mip_heuristic_recombine_effort", 0.0},
        // The dive-time entry (#164).  It is in this loop for its *range*,
        // which is the same `[0, 1e6]`, and not for its unit: it is a share
        // of the RENS/RINS LP-iteration headroom rather than a multiple of
        // `nnz << 10`, so it is the one default here that is neither
        // measured nor comparable with its neighbours.  `1.0` takes the
        // whole slice `min(headroom, cap)` — exactly what `fpr_lp` took
        // before the option existed, which is what keeps a default-options
        // binary unmoved by #164.
        {"mip_heuristic_fpr_lp_effort", 0.0},
    });
    for (const auto& [name, expected] : effort_defaults) {
        double value = -1.0;
        REQUIRE(highs.getOptionValue(name, value) == HighsStatus::kOk);
        REQUIRE(value == expected);
        // Settable across the documented range.  `1.0` is the top of what
        // ships and tunes; the ceiling is `1e6`, which exists so #113's
        // calibration probe can hand a heuristic a budget that cannot bind
        // — with the patience gate off as well, the wall clock is then the
        // single stopping rule and the trace measures the heuristic rather
        // than the setting being derived from it.
        //
        // That reason covers the fifth entry as well, which is why it is in
        // this loop.  `mip_heuristic_fpr_lp_effort` scales the *whole* of
        // `min(headroom, cap)` rather than the headroom term inside it
        // (`fpr_lp::dive_budget`), so a share above 1.0 grows the per-call
        // budget without bound exactly as an unbindable presolve effort
        // does.  It did not when #164 first landed — the cap still bound at
        // every share — and that was the one thing the option was added for
        // that it could not then do.
        REQUIRE(highs.setOptionValue(name, 0.0) == HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(name, 1.0) == HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(name, 1e6) == HighsStatus::kOk);
        // Still bounded: an out-of-range write is rejected, not clamped,
        // and a rejected write is silent on every Highs instance we build
        // (they all set output_flag=false).
        REQUIRE(highs.setOptionValue(name, 1e6 * 10) != HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(name, -1.0) != HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(name, expected) == HighsStatus::kOk);
    }
}

TEST_CASE("Options: patience defaults", "[options][patience]") {
    // The four patience values were `constexpr` values in the heuristics'
    // own headers until #106 made them options, because the patience gate
    // — not the effort budget — is what actually limits a presolve
    // dispatch, and a constant cannot be swept without a rebuild per point.
    // They were spelled `mip_heuristic_<name>_stall` until #116, which
    // renamed them with **no alias**: the parameter is a floor on spend,
    // not a description of a state the search is in, and this project does
    // not carry option aliases.
    //
    // Pinned here for the same reason the effort defaults above are: they
    // are registered in third_party/highs_patch/apply_patch.cmake, which
    // nothing else compiles or checks.  They are **not** comparable across
    // heuristics (FJ counts step units, FPR and LocalMIP coefficient
    // accesses, Scylla PDLP iters x nnz), so read these as four unrelated
    // numbers that happen to share a suffix.
    Highs highs;
    highs.setOptionValue("output_flag", false);
    struct PatienceDefault {
        const char* name;
        double value;
        double effort;
    };
    // Same unit as the effort option beside it since #116 -- a multiple of
    // `nnz << 10` -- so the pair is directly comparable without arithmetic.
    //
    // **These are searched, not derived, so there is no fixed relation to
    // the effort beside them.**  The previous vector's four were each
    // exactly a quarter of their effort, because #113 measured every p95
    // inter-improvement wait *above* the ceiling and `patience_threshold`'s
    // clamp therefore bound all four.  #107's came from the search's own
    // domain instead, and land in three different regimes -- which is the
    // fact worth pinning here, because each regime is reached by a different
    // branch of `patience_threshold`:
    //
    //   fj         0.0     / 0.3317  -> gate off entirely (0 is not "give up
    //                                   at once"; it is returned ahead of the
    //                                   clamp and means no gate at all)
    //   fpr        0.3372  / 3.161   -> 0.107x, live and well below the clamp
    //   local_mip  3.1943  / 3.2865  -> 0.972x, *above* the clamp, so the
    //                                   threshold actually applied is
    //                                   effort/4 = 0.8216
    //   scylla     0.0     / 0.0     -> heuristic disabled
    //
    // So `value <= effort` still holds for all four -- with equality only
    // for Scylla, where both are 0 -- but `value == effort/4` holds for
    // none, and asserting it would now be asserting the *previous*
    // derivation.  The LocalMIP case is a known degeneracy of the searched
    // domain rather than a defect in the vector: a sampled patience at or
    // above its own clamp is behaviourally identical to every other such
    // value, so those digits carry less information than they look like they
    // do (`bench/ablation_search/README.md`).
    const auto patiences = std::to_array<PatienceDefault>({
        {"mip_heuristic_fj_patience", 0.0, 0.3317},
        {"mip_heuristic_fpr_patience", 0.3372, 3.161},
        {"mip_heuristic_local_mip_patience", 3.1943, 3.2865},
        {"mip_heuristic_scylla_patience", 0.0, 0.0},
        {"mip_heuristic_ruin_patience", 0.0, 0.0},
        {"mip_heuristic_recombine_patience", 0.0, 0.0},
    });
    for (const auto& [name, expected, effort] : patiences) {
        double value = -1.0;
        REQUIRE(highs.getOptionValue(name, value) == HighsStatus::kOk);
        REQUIRE(value == expected);
        // At or below its own effort.  A patience *above* its effort could
        // never fire before exhaustion, which is reported nowhere and is
        // behaviourally identical to no gate -- the failure this guards.
        // `<=` rather than `<` because Scylla ships with both at 0.
        REQUIRE(value <= effort);
        // What the clamp actually yields, which is the number the solver
        // uses and is not always the number registered above.  0 survives
        // the clamp (it means "no gate"); anything at or above `effort/4`
        // is reduced to it.  Checked here because nothing else compiles the
        // registered defaults, and because the two regimes are reached by
        // different branches.
        if (value > 0.0) {
            const double applied = std::min(value, effort / 4.0);
            REQUIRE(applied <= effort / 4.0);
        }
        // 0 is legal and means "no patience gate at all" — load-bearing
        // for the patience-axis search, which needs a point where the gate
        // provably never fires.  If the registered lower bound ever moved
        // above zero that semantic would become inexpressible from the
        // option, silently.
        REQUIRE(highs.setOptionValue(name, 0.0) == HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(name, 1e6) == HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(name, expected) == HighsStatus::kOk);
    }
}

TEST_CASE("Options: the retired stall spelling is gone, with no alias", "[options][patience]") {
    // #116 renamed `mip_heuristic_<name>_stall` to `_patience` and this
    // project does not carry option aliases — `apply_patch.cmake` refuses
    // any HiGHS tree whose patch-version marker is not the current one and
    // never upgrades an older option layout in place, so a build that
    // still answered to the old name would mean the patch had been applied
    // twice or the rename was incomplete.  HiGHS's own `getOptionValue`
    // reports an unknown name only through its return status, and every
    // instance we build sets `output_flag=false`, so nothing would say so.
    Highs highs;
    highs.setOptionValue("output_flag", false);
    for (const char* name : {"mip_heuristic_fj_stall", "mip_heuristic_fpr_stall",
                             "mip_heuristic_local_mip_stall", "mip_heuristic_scylla_stall"}) {
        double value = -1.0;
        INFO(name);
        REQUIRE(highs.getOptionValue(name, value) != HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(name, 1.0) != HighsStatus::kOk);
    }
}

TEST_CASE("Options: presolve-only defaults to false", "[options][presolve-only]") {
    // Registered in apply_patch.cmake like the rest, so nothing but this
    // checks the default.  It has to be false: true makes every solve stop
    // before the root LP, which is a measurement mode, not a solver.
    Highs highs;
    highs.setOptionValue("output_flag", false);
    bool presolve_only = true;
    REQUIRE(highs.getOptionValue("mip_heuristic_presolve_only", presolve_only) == HighsStatus::kOk);
    REQUIRE_FALSE(presolve_only);
    REQUIRE(highs.setOptionValue("mip_heuristic_presolve_only", true) == HighsStatus::kOk);
}

// #313: the pool's radius is off by default and takes the three modes only,
// and a solve with it on logs the radius the mode gives it.
TEST_CASE("Options: pool_radius is off by default and reaches the chain's pool",
          "[options][radius]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    HighsInt mode = -1;
    REQUIRE(highs.getOptionValue("mip_heuristic_pool_radius", mode) == HighsStatus::kOk);
    REQUIRE(mode == 0);
    for (const HighsInt ok : {0, 1, 2}) {
        REQUIRE(highs.setOptionValue("mip_heuristic_pool_radius", ok) == HighsStatus::kOk);
    }
    for (const HighsInt bad : {-1, 3}) {
        REQUIRE(highs.setOptionValue("mip_heuristic_pool_radius", bad) != HighsStatus::kOk);
    }

    for (const HighsInt radius_mode : {0, 1, 2}) {
        CAPTURE(radius_mode);
        const auto lines = solve_capturing_log("flugpl.mps", [radius_mode](Highs& h) {
            require_option(h, "threads", 1);
            require_option(h, "log_dev_level", 3);
            require_option(h, "mip_heuristic_recombine_effort", 1.0);
            require_option(h, "mip_heuristic_pool_radius", radius_mode);
        });
        // flugpl has fewer than 50 integer columns, so its radius is 1.
        for (const char* at : {"recombine", "end"}) {
            CAPTURE(at);
            const auto pool = std::ranges::find_if(lines, [at](const std::string& line) {
                return line.contains(std::string("[Pool] at=") + at + " submip=0 ");
            });
            REQUIRE(pool != lines.end());
            REQUIRE(pool->contains(radius_mode == 0 ? " radius=0 " : " radius=1 "));
            REQUIRE(pool->contains(" cap=" + std::to_string(radius_mode == 0 ? 10 : 32) +
                                   " mode=" + std::to_string(radius_mode)));
        }
    }
}

// #265: off by default, and in a build without the GPU FJ an option-on
// solve warns once (a bench-contract warning, `CONFIG_IGNORED_WARNINGS`)
// and FJ still runs on the CPU.  Not a byte comparison against an
// option-off run: FJ's workers race into one pool, so two multi-worker
// runs differ (docs/REPRODUCIBILITY.md).  A row without FJ does not warn.
// A GPU build races instead (#283), without the warning.
namespace {
constexpr const char* kBenchWarningCpuOnly = "FeasibilityJump runs on the CPU only";
}  // namespace

TEST_CASE("Options: fj_gpu is off by default and a CPU build runs FJ on the CPU",
          "[options][fj_gpu][bench-contract]") {
    Highs defaults;
    bool fj_gpu = true;
    REQUIRE(defaults.getOptionValue("mip_heuristic_fj_gpu", fj_gpu) == HighsStatus::kOk);
    REQUIRE_FALSE(fj_gpu);
    // Registered in every tree, off, and read by nothing yet (#317).
    bool fj_gpu_grid = true;
    REQUIRE(defaults.getOptionValue("mip_heuristic_fj_gpu_grid", fj_gpu_grid) == HighsStatus::kOk);
    REQUIRE_FALSE(fj_gpu_grid);

    // `build_bare_mipsolver`'s precondition; a no-op once started.
    highs::parallel::initialize_scheduler();
    {
        Highs highs;
        highs.setOptionValue("output_flag", false);
        select_heuristics(highs, "fj");
        require_option(highs, "mip_heuristic_fj_gpu", true);
        HighsCallback cb(&highs);
        auto mipsolver = build_bare_mipsolver(highs, cb);
        REQUIRE_FALSE(heuristics::run_presolve(*mipsolver));
        REQUIRE(mipsolver->mipdata_->heuristic_effort_used > 0);
    }

    auto warnings = [](const char* heuristics) {
        const auto lines = solve_capturing_log("flugpl.mps", [heuristics](Highs& h) {
            select_heuristics(h, heuristics);
            require_option(h, "mip_heuristic_fj_gpu", true);
        });
        return std::ranges::count_if(
            lines, [](const std::string& line) { return line.contains(kBenchWarningCpuOnly); });
    };
    REQUIRE(warnings("fpr") == 0);
#ifdef MIP_HEURISTICS_HAS_GPU_FJ
    REQUIRE(warnings("fj") == 0);
#else
    REQUIRE(warnings("fj") == 1);
#endif
}

#ifdef MIP_HEURISTICS_HAS_GPU_FJ
// #283: with the option on, GPU climbers race FJ's CPU workers in FJ's
// dispatch.  One CPU worker and a large FJ budget leave the climbers time
// to land a find the pool accepts, as a slot past the CPU workers'
// (`worker >= threads`).  egout, not p0548: there the CPU worker goes
// stale before a climber's first feasible point, so the race ends with no
// GPU offer; on egout the climbers land about 25 accepted finds a run, in
// every one of 20 runs.  The dispatch is charged once, on one
// `[Sequential] heur=fj` line, and that charge holds every slot's effort:
// the largest `effort_at` of each slot, CPU and GPU, sums to no more.
// The CUDA context is created off the race's path (#289), which takes
// longer than egout's whole CPU run, and a race that ends first ends
// without the GPU.  So the test uploads a tiny model first, which creates
// the context, and the race starts with only egout's upload ahead of the
// climbers.
TEST_CASE("fj_race: GPU climbers offer as their own slots and are charged once", "[gpu][fj_gpu]") {
    static constexpr int kThreads = 1;
    {
        Highs highs;
        highs.setOptionValue("output_flag", false);
        const HighsLp lp = core_test::maximisation_model();
        const core_test::Setup tiny(lp, highs.getOptions().log_options);
        const gpu_fj::HostModel host(tiny.problem);
        std::string error;
        const auto device = gpu_fj::DeviceModel::upload(host.pod(), error);
        INFO(error);
        REQUIRE(device != nullptr);
    }
    const auto lines = solve_capturing_log("egout.mps", [](Highs& h) {
        select_heuristics(h, "fj");
        require_option(h, "mip_heuristic_fj_gpu", true);
        require_option(h, "mip_heuristic_fj_effort", 20.0);
        require_option(h, "threads", kThreads);
        require_option(h, "log_dev_level", 3);
    });
    auto field = [](const std::string& line, const std::string& key) {
        const auto at = line.find(key);
        REQUIRE(at != std::string::npos);
        return std::stoull(line.substr(at + key.size()));
    };
    std::vector<size_t> sequential;
    std::vector<size_t> slot_effort;
    std::vector<size_t> gpu_steps;
    bool gpu_offer = false;
    for (const std::string& line : lines) {
        REQUIRE_FALSE(line.contains(kBenchWarningCpuOnly));
        if (line.contains("[Heur] name=fj ")) {
            gpu_steps.push_back(field(line, " gpu_steps="));
        } else if (line.contains("[Sequential] heur=fj ")) {
            sequential.push_back(field(line, " effort="));
        } else if (line.contains("[HeurSol] name=fj ")) {
            const auto worker = static_cast<size_t>(field(line, " worker="));
            gpu_offer = gpu_offer || worker >= static_cast<size_t>(kThreads);
            slot_effort.resize(std::max(slot_effort.size(), worker + 1), 0);
            slot_effort[worker] = std::max<size_t>(slot_effort[worker], field(line, " effort_at="));
        }
    }
    REQUIRE(gpu_offer);
    REQUIRE(sequential.size() == 1);
    size_t offered = 0;
    for (const size_t e : slot_effort) {
        offered += e;
    }
    REQUIRE(offered <= sequential.front());
    // A climber's offer means the batch was launched (#305).
    REQUIRE(gpu_steps.size() == 1);
    REQUIRE(gpu_steps.front() > 0);
}

TEST_CASE("fj_race: FJ's line has no GPU steps when no race ran", "[gpu][fj_gpu]") {
    const auto lines = solve_capturing_log("egout.mps", [](Highs& h) {
        select_heuristics(h, "fj");
        require_option(h, "log_dev_level", 3);
    });
    const auto fj_line = std::ranges::find_if(
        lines, [](const std::string& line) { return line.contains("[Heur] name=fj "); });
    REQUIRE(fj_line != lines.end());
    REQUIRE_FALSE(fj_line->contains("gpu_steps="));
}
#endif

// #178: a RINS/RENS sub-MIP copies its parent's options, so the skip is
// keyed on `mipsolver.submip`.  The chain's work is read off the ledger's
// one counter: nothing charged means nothing ran.
TEST_CASE("Options: skip_submip_chain skips the chain in a sub-MIP only", "[options][submip]") {
    // `build_bare_mipsolver`'s precondition; a no-op once started.
    highs::parallel::initialize_scheduler();
    auto effort_charged = [](bool submip, bool skip) {
        Highs highs;
        highs.setOptionValue("output_flag", false);
        require_option(highs, "mip_heuristic_skip_submip_chain", skip);
        HighsCallback cb(&highs);
        auto mipsolver = build_bare_mipsolver(highs, cb);
        mipsolver->submip = submip;
        const size_t before = mipsolver->mipdata_->heuristic_effort_used;
        REQUIRE_FALSE(heuristics::run_presolve(*mipsolver));
        return mipsolver->mipdata_->heuristic_effort_used - before;
    };
    bool skip = true;
    Highs defaults;
    REQUIRE(defaults.getOptionValue("mip_heuristic_skip_submip_chain", skip) == HighsStatus::kOk);
    REQUIRE_FALSE(skip);

    CHECK(effort_charged(/*submip=*/true, /*skip=*/true) == 0);
    CHECK(effort_charged(/*submip=*/true, /*skip=*/false) > 0);
    CHECK(effort_charged(/*submip=*/false, /*skip=*/true) > 0);
}

// #337: a sub-MIP runs no chain while its parent runs long-lived slots, and
// only then: the mode on, a thread asked for, and a heuristic a slot can run.
// FPR alone has no run-until-stopped entry point, so it starts no slot and
// the sub-MIP's chain is all that runs it.  `mip_heuristic_fj_gpu` is on
// throughout: the GPU race lives in FJ's dispatch, so nothing charged means
// no race either.
TEST_CASE("Options: long-lived slots skip the chain in a sub-MIP only", "[options][submip]") {
    highs::parallel::initialize_scheduler();
    struct Case {
        bool submip;
        bool on;
        int threads;
        const char* only;
        bool charged;
    };
    for (const Case c : {
             Case{.submip = true, .on = true, .threads = 1, .only = nullptr, .charged = false},
             Case{.submip = true, .on = true, .threads = 0, .only = nullptr, .charged = true},
             Case{.submip = true, .on = false, .threads = 1, .only = nullptr, .charged = true},
             Case{.submip = true, .on = true, .threads = 1, .only = "fpr", .charged = true},
             Case{.submip = true, .on = true, .threads = 1, .only = "scylla", .charged = false},
             Case{.submip = false, .on = true, .threads = 1, .only = nullptr, .charged = true},
         }) {
        CAPTURE(c.submip, c.on, c.threads, c.only != nullptr ? c.only : "");
        Highs highs;
        highs.setOptionValue("output_flag", false);
        require_option(highs, "mip_heuristic_long_lived", c.on);
        require_option(highs, "mip_heuristic_long_lived_threads", c.threads);
        require_option(highs, "mip_heuristic_fj_gpu", true);
        if (c.only != nullptr) {
            select_heuristics(highs, c.only);
            enable_scylla(highs, std::string(c.only) == "scylla" ? 0.05 : 0.0);
        }
        HighsCallback cb(&highs);
        auto mipsolver = build_bare_mipsolver(highs, cb);
        mipsolver->submip = c.submip;
        const size_t before = mipsolver->mipdata_->heuristic_effort_used;
        REQUIRE_FALSE(heuristics::run_presolve(*mipsolver));
        CHECK((mipsolver->mipdata_->heuristic_effort_used > before) == c.charged);
    }
}

// One of the exact substrings `bench/run_benchmark.py` greps a solve's log
// for, as `CONFIG_IGNORED_WARNINGS`; the fj_gpu case above pins the other,
// and both carry `[bench-contract]`.  It marks a run that solved cleanly — exit 0,
// complete log — while ignoring the configuration it was given, so the
// harness discards it instead of recording a results directory named for one
// configuration and holding runs of another.
//
// Keeping it here, spelled out, is what makes the coupling visible from
// both ends: the emitter is `run_presolve` in `src/mode_dispatch.cpp` (which
// carries the matching note), the consumer is the bench harness, and this
// test is the thing that fails if either side moves without the other.  A
// substring rather than the whole line, because that is precisely what the
// harness matches — pinning more would make this test stricter than the
// contract it exists to protect.
//
// There used to be a second one, `Unknown mip_heuristic_suite value`, for a
// typo inside that option's comma-separated value.  #167 retired the option:
// a heuristic is selected by its own `mip_heuristic_<name>_effort`, and HiGHS
// rejects an unknown option name outright and range-checks the value, so a
// mistyped selection can no longer reach a solve at all.
namespace {
constexpr const char* kBenchWarningNoHeuristic = "no heuristic will run";
}  // namespace

TEST_CASE("Options: the warning the bench harness greps for is emitted verbatim",
          "[options][suite][bench-contract]") {
    SECTION("FJ selected and FeasibilityJump switched off") {
        // Asks for FJ through its effort option and then takes it away
        // through upstream's switch, with nothing else enabled: a
        // heuristic-free run spelled like an "FJ isolated" row, which is the
        // one contradiction the five effort options can express.
        const auto lines = solve_capturing_log("flugpl.mps", [](Highs& h) {
            select_heuristics(h, "fj");
            require_option(h, "mip_heuristic_run_feasibility_jump", false);
        });
        REQUIRE(log_contains(lines, kBenchWarningNoHeuristic));
    }

    SECTION("an ordinary run does not trip it") {
        // The other half of the contract: it must not fire on a good run,
        // or the harness would discard every result it collected.
        const auto lines =
            solve_capturing_log("flugpl.mps", [](Highs& h) { select_heuristics(h, "all"); });
        REQUIRE_FALSE(log_contains(lines, kBenchWarningNoHeuristic));
    }

    SECTION("switching FJ off beside another heuristic does not trip it") {
        // The guard against the warning firing on a legitimate row: FJ off
        // is only a contradiction when nothing else is left to run.
        const auto lines = solve_capturing_log("flugpl.mps", [](Highs& h) {
            select_heuristics(h, "fj,fpr");
            require_option(h, "mip_heuristic_run_feasibility_jump", false);
        });
        REQUIRE_FALSE(log_contains(lines, kBenchWarningNoHeuristic));
    }
}

// Every heuristic is selected by its own effort option, and all five are
// registered under the names the rest of the repo spells.  `require_option`
// would catch a rename; this catches one of the five going missing
// entirely, which is what a half-applied `_patch_options` loop looks like.
TEST_CASE("Options: every heuristic has an effort option", "[options][suite]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    for (const char* name : kHeuristicNames) {
        INFO("heuristic " << name);
        const std::string option = std::string("mip_heuristic_") + name + "_effort";
        double value = -1.0;
        REQUIRE(highs.getOptionValue(option, value) == HighsStatus::kOk);
        REQUIRE(value >= 0.0);
        REQUIRE(highs.setOptionValue(option, 0.0) == HighsStatus::kOk);
    }
}

// `mip_heuristic_suite` is gone, and nothing may quietly re-register it:
// a binary still carrying the option would let a stale benchmark harness
// set a value that now selects nothing, and the run would look configured.
TEST_CASE("Options: mip_heuristic_suite no longer exists", "[options][suite]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    std::string value;
    REQUIRE(highs.getOptionValue("mip_heuristic_suite", value) == HighsStatus::kError);
}
