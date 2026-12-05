#include "early_heuristics.h"
#include "Highs.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "test_common.h"
#include "test_models.h"
#include "util/HighsCDouble.h"

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// ===================================================================
// FeasibilityJump on the original model while presolve runs (#205).
//
// In a solve the worker stops when presolve returns, so what it finds
// depends on timing.  These cases take that race out: they drive
// `HighsMipSolver::run`'s own sequence by hand (init, `EarlyFj`,
// `runMipPresolve`, `finish`, `runSetup`) and let the worker run to its own
// budget with `finish(true)`, then assert the mechanism — what `finish`
// hands to `solution_` and what `runSetup` makes of it.  The full-solve
// cases at the end assert only what holds whatever the race does.
// ===================================================================

namespace {

// lseu: all binary, so FJ finds a point on the original model within its
// first few callbacks.  Not egout or flugpl: on egout's original model
// (equality rows over continuous columns presolve mostly removes) FJ found
// nothing in 3e7 units, on flugpl nothing at all.
constexpr const char* kInstance = "lseu.mps";
constexpr double kOptimum = 1120.0;
// Ten budgets (~3e6 units): at 1.0 the budget (`nnz << 10`, ~3e5 units) is
// under FJ's first callback (5e5 units, #194), a single short window.
constexpr double kEffort = 10.0;
constexpr const char* kFoundLine = "Early FeasibilityJump on the original model: objective ";
// Only how long a failing case takes to fail: a passing one leaves the wait as
// soon as the line is there.
constexpr auto kFoundLineWait = std::chrono::seconds(60);

// The objective a `found at` line carries.
double found_objective(const std::string& line) {
    return std::stod(line.substr(std::string_view(kFoundLine).size()));
}

// `HighsMipSolver::run` up to the point the early worker is started, with
// presolve on (unlike `build_bare_mipsolver`): the solution `finish` hands
// over is in original columns and `runSetup` has a real postsolve stack to
// crush it with.
struct Harness {
    // Declared before `highs` so the log callback cannot outlive it.
    struct LogCapture {
        std::mutex mtx;
        std::vector<std::string> lines;
        // The thread each line was delivered on.
        std::vector<std::thread::id> threads;
    };
    LogCapture log;
    Highs highs;
    HighsCallback cb{&highs};
    // `Highs` hands the MIP solver its profiling clocks, and presolve's
    // probing and enumeration start them unconditionally; declared before
    // `mipsolver` so they outlive it.
    HighsTimer profiling_timer;
    HighsProfiling profiling;
    std::unique_ptr<HighsMipSolver> mipsolver;

    // `edit` changes the model after it is read, before the MIP solver is
    // built from it.  `threads` other than 1 needs a `ScopedThreadPin`
    // around the harness.
    explicit Harness(bool maximise = false, bool capture_log = false,
                     const std::function<void(Highs&)>& edit = {}, int threads = 1) {
        // `HighsMipSolverData::init` reads `parallel::num_threads()`, as at
        // every `build_bare_mipsolver` call site.  At `threads`, the
        // `threads` option below: a solve later in the same process refuses
        // a scheduler of another width.
        highs::parallel::initialize_scheduler(threads);
        highs.setOptionValue("output_flag", capture_log);
        highs.setOptionValue("log_to_console", false);
        if (capture_log) {
            auto log_cb = [](int callback_type, const std::string& message,
                             const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/,
                             void* user_data) {
                if (callback_type != kCallbackLogging) {
                    return;
                }
                auto* cap = static_cast<LogCapture*>(user_data);
                std::scoped_lock lock(cap->mtx);
                cap->lines.emplace_back(message);
                cap->threads.push_back(std::this_thread::get_id());
            };
            REQUIRE(highs.setCallback(HighsCallbackFunctionType(log_cb), &log) == HighsStatus::kOk);
            REQUIRE(highs.startCallback(kCallbackLogging) == HighsStatus::kOk);
        }
        require_option(highs, "threads", threads);
        require_option(highs, "random_seed", 0);
        require_option(highs, "mip_heuristic_early_fj_effort", kEffort);
        cpu_long_lived_defaults(highs);
        REQUIRE(highs.readModel(instances_dir() + "/" + kInstance) == HighsStatus::kOk);
        if (maximise) {
            // The same problem stated as a maximisation of the negated
            // objective, so its optimum is `-kOptimum`.
            std::vector<double> cost = highs.getLp().col_cost_;
            for (double& c : cost) {
                c = -c;
            }
            const auto ncol = static_cast<HighsInt>(cost.size());
            REQUIRE(highs.changeColsCost(0, ncol - 1, cost.data()) == HighsStatus::kOk);
            REQUIRE(highs.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk);
        }
        if (edit) {
            edit(highs);
        }
        mipsolver = std::make_unique<HighsMipSolver>(cb, highs.getOptions(), highs.getLp(),
                                                     highs.getSolution());
        profiling.multi_threaded = false;
        profiling.initialize(profiling_timer, /*subsolver_profiling=*/false);
        mipsolver->setProfiling(&profiling);
        mipsolver->timer_.start();
        mipsolver->improving_solution_file_ = nullptr;
        mipsolver->mipdata_ = std::make_unique<HighsMipSolverData>(*mipsolver);
        mipsolver->mipdata_->init();
        mipsolver->modelstatus_ = HighsModelStatus::kNotset;
    }

    void presolve() const {
        mipsolver->mipdata_->runMipPresolve(mipsolver->options_mip_->presolve_reduction_limit);
    }

    // The worker's `found at` lines, in the order they were logged.
    [[nodiscard]] std::vector<std::string> found_lines() {
        return lines_with(kFoundLine, " found at ");
    }

    // The log lines that start with `prefix` and contain `text`.
    [[nodiscard]] std::vector<std::string> lines_with(std::string_view prefix,
                                                      std::string_view text) {
        std::scoped_lock lock(log.mtx);
        std::vector<std::string> found;
        std::ranges::copy_if(log.lines, std::back_inserter(found), [&](const std::string& line) {
            return line.starts_with(prefix) && line.contains(text);
        });
        return found;
    }

    // The threads the `found at` lines were delivered to the callback on.
    [[nodiscard]] std::vector<std::thread::id> found_line_threads() {
        std::scoped_lock lock(log.mtx);
        std::vector<std::thread::id> threads;
        for (size_t i = 0; i < log.lines.size(); ++i) {
            if (log.lines[i].starts_with(kFoundLine) && log.lines[i].contains(" found at ")) {
                threads.push_back(log.threads[i]);
            }
        }
        return threads;
    }

    // Whether `solution_` is feasible by the test `cleanupSolve` applies.
    [[nodiscard]] bool solution_feasible() const {
        const double tol = mipsolver->options_mip_->mip_feasibility_tolerance;
        return mipsolver->solution_objective_ < kHighsInf && mipsolver->bound_violation_ <= tol &&
               mipsolver->row_violation_ <= tol && mipsolver->integrality_violation_ <= tol;
    }
};

}  // namespace

TEST_CASE("early FJ: the option exists and is off by default", "[early-fj]") {
    Highs h;
    h.setOptionValue("output_flag", false);
    double effort = -1.0;
    REQUIRE(h.getOptionValue("mip_heuristic_early_fj_effort", effort) == HighsStatus::kOk);
    REQUIRE(effort == 0.0);
}

TEST_CASE("early FJ: its solution becomes the MIP start presolve crushes", "[early-fj]") {
    Harness harness;
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    REQUIRE(ms.modelstatus_ == HighsModelStatus::kNotset);
    early.finish(true);

    // Handed over in original space: original columns, feasible there by
    // HiGHS's own test, and no better than the optimum.
    REQUIRE(harness.solution_feasible());
    REQUIRE(ms.solution_.size() == static_cast<size_t>(ms.orig_model_->num_col_));
    REQUIRE(ms.solution_objective_ >= kOptimum - 1e-3);
    const std::vector<double> handed_over = ms.solution_;
    const double objective = ms.solution_objective_;

    // `runSetup` takes it as a MIP start: crushed into the presolved
    // columns as the incumbent, and its objective as the upper bound in the
    // presolved space.
    ms.mipdata_->runSetup();
    REQUIRE(ms.mipdata_->incumbent.size() == static_cast<size_t>(ms.model_->num_col_));
    REQUIRE(ms.mipdata_->upper_bound == Catch::Approx(objective - ms.model_->offset_));
    // And the original-space copy is untouched: it is the answer
    // `cleanupSolve` reports unless the search finds better.
    REQUIRE(ms.solution_ == handed_over);
    REQUIRE(ms.solution_objective_ == objective);
}

// #306: `runSetup` takes the cutoff from the start's own objective even when
// its crushed image is infeasible on the presolved model, so a point feasible
// on the original model whose crushed image is not feasible on the presolved
// one must not be handed over.  No reduction in HiGHS is known
// to produce such a point on demand, so the presolved model is made to reject
// every point: one of its rows is pinned to an activity no point reaches.
TEST_CASE("early FJ: a point infeasible once crushed sets no cutoff", "[early-fj]") {
    Harness harness(/*maximise=*/false, /*capture_log=*/true);
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    REQUIRE(ms.modelstatus_ == HighsModelStatus::kNotset);
    HighsLp& presolved = ms.mipdata_->presolvedModel;
    REQUIRE(ms.model_ == &presolved);
    REQUIRE(presolved.num_row_ > 0);
    presolved.row_lower_[0] = 1e9;
    presolved.row_upper_[0] = 1e9;
    early.finish(true);

    // The worker found a point feasible on the original model ...
    REQUIRE_FALSE(harness.found_lines().empty());
    // ... and it was dropped rather than handed over.
    REQUIRE(harness.lines_with(kFoundLine, "dropped: infeasible in the presolved model").size() ==
            1);
    REQUIRE(ms.solution_.empty());
    REQUIRE(ms.solution_objective_ == kHighsInf);

    // So `runSetup` has no start: no incumbent to seed the chain's pool and
    // no upper bound to prune on.
    ms.mipdata_->runSetup();
    REQUIRE(ms.mipdata_->incumbent.empty());
    REQUIRE(ms.mipdata_->upper_bound == kHighsInf);
}

// #343: `runSetup` searches from the crushed point but takes the bound from
// `solution_objective_` and keeps `solution_`.  An empty binary column of negative cost, which
// presolve fixes at 1, at 0 in the point handed over: crushing drops it, so the crushed objective
// is `kBonus` below the point's own.  The point handed over must be the crushed point's postsolved
// image, which takes the bonus.
TEST_CASE("early FJ: a point presolve gives another objective is handed over postsolved",
          "[early-fj]") {
    constexpr double kBonus = 5.0;
    // A feasible lseu point to hand over: its optimum, solved on its own.
    std::vector<double> point;
    {
        Highs solver;
        solver.setOptionValue("output_flag", false);
        require_option(solver, "threads", 1);
        cpu_long_lived_defaults(solver);
        REQUIRE(solver.readModel(instances_dir() + "/" + kInstance) == HighsStatus::kOk);
        REQUIRE(solver.run() == HighsStatus::kOk);
        REQUIRE(solver.getModelStatus() == HighsModelStatus::kOptimal);
        point = solver.getSolution().col_value;
    }
    point.push_back(0.0);

    Harness harness(/*maximise=*/false, /*capture_log=*/true, [](Highs& highs) {
        REQUIRE(highs.addCol(-kBonus, 0.0, 1.0, 0, nullptr, nullptr) == HighsStatus::kOk);
        const auto bonus_col = static_cast<HighsInt>(highs.getLp().num_col_ - 1);
        REQUIRE(highs.changeColIntegrality(bonus_col, HighsVarType::kInteger) == HighsStatus::kOk);
    });
    HighsMipSolver& ms = *harness.mipsolver;
    harness.presolve();
    REQUIRE(ms.modelstatus_ == HighsModelStatus::kNotset);

    REQUIRE(heuristics::install_early_start(ms, point));
    REQUIRE(harness.lines_with(kFoundLine, "postsolved from its presolved image").size() == 1);
    REQUIRE(harness.solution_feasible());
    REQUIRE(ms.solution_.back() == Catch::Approx(1.0));
    REQUIRE(ms.solution_objective_ == Catch::Approx(kOptimum - kBonus));
    const std::vector<double> handed_over = ms.solution_;

    // `runSetup` leaves the pair agreeing: the bound it takes from
    // `solution_objective_` is what `solution_` and its crushed point attain.
    ms.mipdata_->runSetup();
    REQUIRE(ms.solution_ == handed_over);
    REQUIRE(ms.solution_objective_ == Catch::Approx(kOptimum - kBonus));
    REQUIRE(ms.mipdata_->upper_bound == Catch::Approx(kOptimum - kBonus - ms.model_->offset_));
    MipViolation violation{};
    HighsCDouble attained = 0.0;
    REQUIRE(ms.solutionFeasible(ms.orig_model_, ms.solution_, nullptr, violation, attained));
    REQUIRE(static_cast<double>(attained) == Catch::Approx(ms.solution_objective_));
}

// #343, when no point attains the crushed objective: the presolved model's
// offset is moved, so every crushed point's objective is off by it and its
// postsolved image, judged on the unchanged original model, cannot make it up.
TEST_CASE("early FJ: a point whose crushed objective nothing attains sets no cutoff",
          "[early-fj]") {
    Harness harness(/*maximise=*/false, /*capture_log=*/true);
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    REQUIRE(ms.modelstatus_ == HighsModelStatus::kNotset);
    ms.mipdata_->presolvedModel.offset_ += 1000.0;
    early.finish(true);

    REQUIRE_FALSE(harness.found_lines().empty());
    REQUIRE(
        harness.lines_with(kFoundLine, "dropped: the presolved model gives it another objective")
            .size() == 1);
    REQUIRE(ms.solution_.empty());
    REQUIRE(ms.solution_objective_ == kHighsInf);
    ms.mipdata_->runSetup();
    REQUIRE(ms.mipdata_->incumbent.empty());
    REQUIRE(ms.mipdata_->upper_bound == kHighsInf);
}

namespace {

// The `found at` lines in the log file at `path`, so far.
std::vector<std::string> found_lines_in(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::vector<std::string> found;
    std::string line;
    while (std::getline(file, line)) {
        if (line.starts_with(kFoundLine) && line.contains(" found at ")) {
            found.push_back(line + "\n");
        }
    }
    return found;
}

}  // namespace

TEST_CASE("early FJ: a point is logged to the file when found, to a callback on the solving thread",
          "[early-fj]") {
    // One file per process: ctest runs each case in its own.
    const std::filesystem::path log_file =
        std::filesystem::temp_directory_path() /
        ("mip_heuristics_early_fj_" + std::to_string(std::random_device{}()) + ".log");
    std::vector<std::string> from_file;
    {
        Harness harness(/*maximise=*/false, /*capture_log=*/true, [&](Highs& highs) {
            REQUIRE(highs.setOptionValue("log_file", log_file.string()) == HighsStatus::kOk);
        });
        HighsMipSolver& ms = *harness.mipsolver;
        // Neither presolve nor `finish` has run while this waits, so the line
        // can only have come from the worker.
        heuristics::EarlyFj early(ms);
        const auto give_up = std::chrono::steady_clock::now() + kFoundLineWait;
        while (found_lines_in(log_file).empty() && std::chrono::steady_clock::now() < give_up) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE_FALSE(found_lines_in(log_file).empty());
        // A log callback need not be thread-safe, so the worker leaves it
        // the line (#309).
        REQUIRE(harness.found_lines().empty());

        early.finish(true);
        // The same lines, on this thread, which `finish` runs on.
        from_file = found_lines_in(log_file);
        REQUIRE(harness.found_lines() == from_file);
        for (const std::thread::id thread : harness.found_line_threads()) {
            REQUIRE(thread == std::this_thread::get_id());
        }
        // Non-increasing (the lines round to 12 digits), and the last is what
        // was handed over.
        std::vector<double> objectives;
        objectives.reserve(from_file.size());
        for (const std::string& line : from_file) {
            objectives.push_back(found_objective(line));
        }
        REQUIRE(std::ranges::is_sorted(objectives, std::ranges::greater{}));
        REQUIRE(harness.solution_feasible());
        REQUIRE(objectives.back() == Catch::Approx(ms.solution_objective_));
    }
    std::filesystem::remove(log_file);
}

namespace {

// The `[FjPersonas] slot=6 ` lines early FJ logs on the unit-commitment
// model, run to its budget, with `personas` and at `threads`.
std::vector<std::string> lane_slot_lines(bool personas, int threads) {
    const std::filesystem::path log_file =
        std::filesystem::temp_directory_path() /
        ("mip_heuristics_early_fj_uc_" + std::to_string(std::random_device{}()) + ".log");
    std::vector<std::string> found;
    {
        const ScopedThreadPin pin;
        Harness harness(
            /*maximise=*/false, /*capture_log=*/false,
            [&](Highs& highs) {
                REQUIRE(highs.passModel(test_models::unit_commitment()) == HighsStatus::kOk);
                require_option(highs, "output_flag", true);
                REQUIRE(highs.setOptionValue("log_file", log_file.string()) == HighsStatus::kOk);
                require_option(highs, "log_dev_level", 3);
                require_option(highs, "mip_heuristic_fj_personas", personas);
            },
            threads);
        heuristics::EarlyFj early(*harness.mipsolver);
        early.finish(true);
        std::ifstream file(log_file);
        std::string line;
        while (std::getline(file, line)) {
            if (line.starts_with("[FjPersonas] slot=6 ")) {
                found.push_back(line);
            }
        }
    }
    std::filesystem::remove(log_file);
    return found;
}

}  // namespace

// #406: HiGHS's presolve scales the rows the unit-commitment start reads, so
// early FJ runs lane 6 on the original model, where it recognises the family.
TEST_CASE("early FJ: with personas at 7 threads, slot 6 keeps the unit-commitment start",
          "[early-fj]") {
    const std::vector<std::string> lines = lane_slot_lines(/*personas=*/true, /*threads=*/7);
    REQUIRE(std::ranges::any_of(
        lines, [](const std::string& line) { return line.contains(" unit_commitment=kept "); }));
    // No lane slot with the option off, nor without a chain slot 6.
    CHECK(lane_slot_lines(/*personas=*/false, /*threads=*/7).empty());
    CHECK(lane_slot_lines(/*personas=*/true, /*threads=*/6).empty());
}

TEST_CASE("early FJ: a found point is logged in the model's own sense", "[early-fj]") {
    Harness harness(/*maximise=*/true, /*capture_log=*/true);
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    early.finish(true);
    const auto lines = harness.found_lines();
    REQUIRE_FALSE(lines.empty());
    // Negated costs: every feasible point is at or below the optimum's value.
    REQUIRE(found_objective(lines.back()) <= -kOptimum + 1e-3);
    REQUIRE(found_objective(lines.back()) == Catch::Approx(ms.solution_objective_));
}

TEST_CASE("early FJ: a maximisation hands over the objective in its own sense", "[early-fj]") {
    Harness harness(/*maximise=*/true);
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    early.finish(true);

    REQUIRE(harness.solution_feasible());
    // `solution_objective_` is in the model's own sense, so a maximisation
    // whose optimum is `-kOptimum` reports at most that.
    REQUIRE(ms.solution_objective_ <= -kOptimum + 1e-3);
    const double objective = ms.solution_objective_;
    ms.mipdata_->runSetup();
    // The presolved model is a minimisation: the bound is the negation.
    REQUIRE(ms.mipdata_->upper_bound == Catch::Approx(-objective - ms.model_->offset_));
}

TEST_CASE("early FJ: a better feasible solution already held is kept", "[early-fj]") {
    Harness harness;
    HighsMipSolver& ms = *harness.mipsolver;
    // A stand-in for a user's MIP start, better than any feasible point.
    const std::vector<double> marker(static_cast<size_t>(ms.orig_model_->num_col_), 7.0);
    ms.solution_ = marker;
    ms.solution_objective_ = kOptimum - 1.0;
    ms.bound_violation_ = 0.0;
    ms.row_violation_ = 0.0;
    ms.integrality_violation_ = 0.0;

    heuristics::EarlyFj early(ms);
    harness.presolve();
    early.finish(true);

    REQUIRE(ms.solution_ == marker);
    REQUIRE(ms.solution_objective_ == kOptimum - 1.0);
}

TEST_CASE("early FJ: an infeasible solution already held is replaced", "[early-fj]") {
    Harness harness;
    HighsMipSolver& ms = *harness.mipsolver;
    // An infeasible MIP start with an objective no feasible point reaches:
    // the objective alone must not keep it.
    ms.solution_.assign(static_cast<size_t>(ms.orig_model_->num_col_), 7.0);
    ms.solution_objective_ = kOptimum - 1.0;
    ms.bound_violation_ = 1.0;
    ms.row_violation_ = 0.0;
    ms.integrality_violation_ = 0.0;

    heuristics::EarlyFj early(ms);
    harness.presolve();
    early.finish(true);

    REQUIRE(harness.solution_feasible());
    REQUIRE(ms.solution_objective_ >= kOptimum - 1e-3);
}

TEST_CASE("early FJ: presolve's own verdict keeps what presolve concluded", "[early-fj]") {
    Harness harness;
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    // As if presolve had decided the model: nothing is handed over.
    ms.modelstatus_ = HighsModelStatus::kInfeasible;
    early.finish(true);

    REQUIRE(ms.solution_.empty());
    REQUIRE(ms.solution_objective_ == kHighsInf);
}

TEST_CASE("early FJ: a presolve that ran out of time still reports the solution", "[early-fj]") {
    Harness harness;
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    // As if the time limit had expired in presolve: `runSetup` never runs,
    // so `finish` sets the bound `cleanupSolve` reports (`upper_bound` plus
    // the presolved model's offset) itself.
    ms.modelstatus_ = HighsModelStatus::kTimeLimit;
    early.finish(true);

    REQUIRE(harness.solution_feasible());
    REQUIRE(ms.mipdata_->upper_bound + ms.model_->offset_ == Catch::Approx(ms.solution_objective_));
}

// The fallback: when the search finds nothing better, `cleanupSolve`
// reports the handed-over point.  The node queue stays empty here, so this
// is the run's end with B&B having found nothing.
TEST_CASE("early FJ: with nothing better found, cleanupSolve reports it", "[early-fj]") {
    Harness harness;
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    REQUIRE(ms.modelstatus_ == HighsModelStatus::kNotset);
    early.finish(true);
    REQUIRE(harness.solution_feasible());
    const std::vector<double> handed_over = ms.solution_;
    const double objective = ms.solution_objective_;

    ms.mipdata_->runSetup();
    ms.cleanupSolve();
    REQUIRE(ms.solution_ == handed_over);
    REQUIRE(ms.solution_objective_ == objective);
    REQUIRE(ms.primal_bound_ == Catch::Approx(objective));
    REQUIRE(ms.modelstatus_ == HighsModelStatus::kOptimal);
}

TEST_CASE("early FJ: after a presolve time-out, cleanupSolve reports it in its own sense",
          "[early-fj]") {
    Harness harness(/*maximise=*/true);
    // `options_mip_` is `highs`'s own options, so this reaches the solver.
    require_option(harness.highs, "mip_improving_solution_save", true);
    HighsMipSolver& ms = *harness.mipsolver;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    // As at the patch's call site: presolve's time-limit check, then
    // `finish`, then straight to `cleanupSolve` without `runSetup`.
    ms.modelstatus_ = HighsModelStatus::kTimeLimit;
    early.finish(true);
    REQUIRE(harness.solution_feasible());
    const double objective = ms.solution_objective_;
    REQUIRE(objective <= -kOptimum + 1e-3);
    // Reported as an improving solution, as `runSetup` would a MIP start.
    REQUIRE(ms.saved_objective_and_solution_.size() == 1);
    REQUIRE(ms.saved_objective_and_solution_[0].objective == objective);

    ms.cleanupSolve();
    REQUIRE(ms.modelstatus_ == HighsModelStatus::kTimeLimit);
    REQUIRE(ms.solution_objective_ == objective);
    REQUIRE(ms.primal_bound_ == Catch::Approx(objective));
}

TEST_CASE("early FJ: never in a sub-MIP", "[early-fj]") {
    Harness harness;
    HighsMipSolver& ms = *harness.mipsolver;
    ms.submip = true;
    heuristics::EarlyFj early(ms);
    harness.presolve();
    early.finish(true);

    REQUIRE(ms.solution_.empty());
    REQUIRE(ms.solution_objective_ == kHighsInf);
}

TEST_CASE("early FJ: a solve books it only when the option is on", "[early-fj]") {
    // Whatever the race with presolve does, the worker is started and
    // joined, so the `[Heur]` line is there — with effort 0 if presolve
    // won outright.
    auto run = [](double effort) {
        return solve_capturing_log(kInstance, [effort](Highs& h) {
            require_option(h, "threads", 1);
            require_option(h, "random_seed", 0);
            require_option(h, "log_dev_level", 3);
            require_option(h, "mip_heuristic_early_fj_effort", effort);
        });
    };
    Highs original;
    original.setOptionValue("output_flag", false);
    REQUIRE(original.readModel(instances_dir() + "/" + kInstance) == HighsStatus::kOk);
    const HighsInt original_nnz = original.getLp().a_matrix_.numNz();
    const auto lines = run(1.0);
    REQUIRE(log_contains(lines, "[Heur] name=early_fj "));
    // The original model's nnz, the unit its budget is in, not the
    // presolved matrix the chain's lines carry.
    const std::string nnz_field = " nnz=" + std::to_string(original_nnz) + " ";
    REQUIRE(std::ranges::any_of(lines, [&](const std::string& line) {
        return line.contains("[Heur] name=early_fj ") && line.contains(nnz_field);
    }));
    REQUIRE_FALSE(log_contains(run(0.0), "[Heur] name=early_fj "));
}

TEST_CASE("early FJ: a solve with it on still reaches the optimum", "[early-fj]") {
    double objective = 0.0;
    solve_capturing_log(
        kInstance,
        [](Highs& h) {
            require_option(h, "threads", 1);
            require_option(h, "random_seed", 0);
            require_option(h, "mip_rel_gap", 0.0);
            require_option(h, "mip_heuristic_early_fj_effort", 1.0);
        },
        [&](Highs& h) {
            REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
            REQUIRE(h.getInfoValue("objective_function_value", objective) == HighsStatus::kOk);
        });
    REQUIRE(objective == Catch::Approx(kOptimum).epsilon(1e-4));
}
