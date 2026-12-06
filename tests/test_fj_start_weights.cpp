// CPU FJ lanes raced against the GPU climber start from its weights (#376):
// `FjWorker` maps each model row's left and right weight onto FJ's
// constraints by side (a whole equality row's one at the larger), takes
// the GPU's objective weight in place of its lane's initial one, and does
// so at its model's build and every `reset`; `fj::run_until_stopped` hands
// every worker it builds the published snapshot.  The GPU side is
// `test_gpu_fj.cpp`'s.

#include "core_test_support.h"
#include "fj.h"
#include "fj_personas.h"
#include "fj_start_weights.h"
#include "fj_worker.h"
#include "heuristic_context.h"
#include "Highs.h"
#include "test_paths.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using namespace core_test;

namespace {

// What the observer saw, one entry per time FJ's weights were set.
struct Applied {
    std::vector<std::int32_t> constraint_side;
    std::vector<double> weights;
    double objective_weight = 0.0;
};

// Records every application while alive; clears the hook even on a throw,
// so no later case runs with it.
class Observer {
public:
    Observer() {
        FjWorker::set_weights_observer_for_test([this](const FjAppliedWeightsForTest& a) {
            std::scoped_lock lock(mtx_);
            seen_.push_back(
                {.constraint_side = {a.constraint_side.begin(), a.constraint_side.end()},
                 .weights = a.weights,
                 .objective_weight = a.objective_weight});
        });
    }
    Observer(const Observer&) = delete;
    Observer& operator=(const Observer&) = delete;
    ~Observer() { FjWorker::set_weights_observer_for_test({}); }

    std::vector<Applied> take() {
        std::scoped_lock lock(mtx_);
        return std::exchange(seen_, {});
    }

private:
    std::mutex mtx_;
    std::vector<Applied> seen_;
};

// minimise x0 + x1 over integers in [0, 5], with a ranged row (two FJ
// constraints), a row with no coefficients (none), a lower-only row, an
// upper-only row and an equality row (one, whole, by default):
//   r0: 1 <= x0 + x1 <= 4;  r1: (empty) <= 1;  r2: x0 - x1 >= -2;  r3: x0 <= 3;
//   r4: x0 - x1 = 0.
HighsLp sided_model() {
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 5;
    lp.col_cost_ = {1.0, 1.0};
    lp.col_lower_ = {0.0, 0.0};
    lp.col_upper_ = {5.0, 5.0};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
    lp.row_lower_ = {1.0, -kHighsInf, -2.0, -kHighsInf, 0.0};
    lp.row_upper_ = {4.0, 1.0, kHighsInf, 3.0, 0.0};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = {0, 4, 7};
    lp.a_matrix_.index_ = {0, 2, 3, 4, 0, 2, 4};
    lp.a_matrix_.value_ = {1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0};
    return lp;
}

// FJ's constraints on `sided_model`: r0's lower and upper side, r2's lower,
// r3's upper, r4 whole; r1 adds none.
const std::vector<std::int32_t> kSidedConstraints = {0, 1, 4, 7, 8};
// The same with r4 split into its lower and upper side.
const std::vector<std::int32_t> kSplitSidedConstraints = {0, 1, 4, 7, 8, 9};

FjWorker make_worker(const Setup& s, SolutionSink& sink) {
    return {s.problem, s.exec, sink, kBudget, kBudget, /*seed=*/7, {}, WorkerTrace{}};
}

}  // namespace

TEST_CASE("fj_start_weights: a worker starts from each row's weight on each side",
          "[fj][fj_start_weights]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const HighsLp lp = sided_model();
    Setup s(lp, highs.getOptions().log_options);
    for (const bool native : {true, false}) {
        CAPTURE(native);
        s.exec.fj_native_equal = native;
        BestSink sink(*s.problem.integrality, 0);
        SharedFjWeights shared;
        shared.publish(std::vector<std::int32_t>{3, 10, 5, 20, 9},
                       std::vector<std::int32_t>{4, 11, 6, 7, 8}, 3);
        Observer observer;
        FjWorker fj = make_worker(s, sink);
        // A lane's own initial objective weight, which the GPU's replaces.
        fj.set_weight_policy(FjWeightPolicy{.initial_objective_weight = 2.0});
        fj.set_start_weights(&shared);
        static_cast<void>(fj.run_attempt(kAttemptBudget));
        const std::vector<Applied> seen = observer.take();
        REQUIRE(seen.size() == 1);
        if (native) {
            // r4 whole, at the larger of its two weights.
            CHECK(seen[0].constraint_side == kSidedConstraints);
            CHECK(seen[0].weights == std::vector<double>{3.0, 4.0, 5.0, 7.0, 9.0});
        } else {
            CHECK(seen[0].constraint_side == kSplitSidedConstraints);
            CHECK(seen[0].weights == std::vector<double>{3.0, 4.0, 5.0, 7.0, 9.0, 8.0});
        }
        // The objective's mean |cost| is 1, so FJ's weight is the GPU's 3.
        CHECK(seen[0].objective_weight == 3.0);
        CHECK(shared.applied() == 1);
    }
}

TEST_CASE("fj_start_weights: without start weights, or with another row count, FJ's own",
          "[fj][fj_start_weights]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const HighsLp lp = sided_model();
    const Setup s(lp, highs.getOptions().log_options);
    SharedFjWeights empty;
    SharedFjWeights short_rows;
    short_rows.publish(std::vector<std::int32_t>{9, 9, 9}, std::vector<std::int32_t>{9, 9, 9}, 5);
    for (const SharedFjWeights* shared :
         {static_cast<const SharedFjWeights*>(nullptr), static_cast<const SharedFjWeights*>(&empty),
          static_cast<const SharedFjWeights*>(&short_rows)}) {
        BestSink sink(*s.problem.integrality, 0);
        Observer observer;
        FjWorker fj = make_worker(s, sink);
        fj.set_weight_policy(FjWeightPolicy{.initial_objective_weight = 2.0});
        fj.set_start_weights(shared);
        static_cast<void>(fj.run_attempt(kAttemptBudget));
        const std::vector<Applied> seen = observer.take();
        REQUIRE(seen.size() == 1);
        CHECK(seen[0].constraint_side == kSidedConstraints);
        CHECK(seen[0].weights == std::vector<double>(kSidedConstraints.size(), 1.0));
        CHECK(seen[0].objective_weight == 2.0);
    }
    // Copied but not applied: the row count is not the model's.
    CHECK(short_rows.applied() == 0);
}

TEST_CASE("fj_start_weights: a reset takes the weights set before it", "[fj][fj_start_weights]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const HighsLp lp = sided_model();
    const Setup s(lp, highs.getOptions().log_options);
    BestSink sink(*s.problem.integrality, 0);
    SharedFjWeights shared;
    Observer observer;
    FjWorker fj = make_worker(s, sink);
    static_cast<void>(fj.run_attempt(kAttemptBudget));
    REQUIRE(observer.take().size() == 1);

    shared.publish(std::vector<std::int32_t>{2, 3, 4, 5, 1},
                   std::vector<std::int32_t>{6, 7, 8, 9, 10}, 0);
    fj.set_start_weights(&shared);
    fj.reset({}, 8, kBudget, kBudget, WorkerTrace{});
    std::vector<Applied> seen = observer.take();
    REQUIRE(seen.size() == 1);
    // r4 whole at the larger of 1 and 10.
    CHECK(seen[0].weights == std::vector<double>{2.0, 6.0, 4.0, 9.0, 10.0});
    CHECK(seen[0].objective_weight == 0.0);
    CHECK(shared.applied() == 1);

    // Weights the last search learned, or the last start's, go back to 1.
    static_cast<void>(fj.run_attempt(kAttemptBudget));
    fj.set_start_weights(nullptr);
    fj.reset({}, 9, kBudget, kBudget, WorkerTrace{});
    seen = observer.take();
    REQUIRE(seen.size() == 1);
    CHECK(seen[0].weights == std::vector<double>(kSidedConstraints.size(), 1.0));
    // The search applied nothing, and neither did the reset without them.
    CHECK(shared.applied() == 1);
}

TEST_CASE("fj_start_weights: every worker of a run_until_stopped slot starts from the snapshot",
          "[fj][fj_start_weights][until_stopped]") {
    // lseu has no equality rows; egout's flow rows are equalities, each one
    // whole constraint at the larger of its two weights.
    for (const char* instance : {"lseu.mps", "egout.mps"}) {
        CAPTURE(instance);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        REQUIRE(highs.readModel(instances_dir() + "/" + instance) == HighsStatus::kOk);
        const Setup s(highs.getLp(), highs.getOptions().log_options);
        const auto nrow = static_cast<size_t>(s.problem.nrow);
        std::vector<std::int32_t> left(nrow);
        std::vector<std::int32_t> right(nrow);
        for (size_t i = 0; i < nrow; ++i) {
            // The larger side alternates, so neither side alone is the max.
            left[i] = static_cast<std::int32_t>(i % 2 == 0 ? 2 + i : 100 + i);
            right[i] = static_cast<std::int32_t>(i % 2 == 0 ? 100 + i : 2 + i);
        }
        SharedFjWeights shared;
        shared.publish(left, right, 0);
        ExecutionContext exec = s.exec;
        exec.fj_start_weights = &shared;
        // Rebuilt on every 5th attempt, so the slot resets its worker too.
        int asked = 0;
        exec.restart_now = [&asked] { return ++asked % 5 == 0; };
        constexpr size_t kAttempt = size_t{1} << 17;
        HeuristicBudget budget = make_until_stopped_budget(kAttempt, size_t{1} << 20);
        budget.total = kAttempt * 24;
        BestSink sink(*s.problem.integrality, 0);
        Observer observer;
        static_cast<void>(fj::run_until_stopped(s.problem, budget, exec, 0, RestartSource{}, sink));
        const std::vector<Applied> seen = observer.take();
        // The first worker's build and at least one reset.
        REQUIRE(seen.size() >= 2);
        size_t whole = 0;
        for (const Applied& a : seen) {
            REQUIRE_FALSE(a.constraint_side.empty());
            REQUIRE(a.weights.size() == a.constraint_side.size());
            for (size_t k = 0; k < a.constraint_side.size(); ++k) {
                const auto row = static_cast<size_t>(a.constraint_side[k] / 2);
                const bool equality = (*s.problem.row_lower)[row] == (*s.problem.row_upper)[row];
                std::int32_t want = a.constraint_side[k] % 2 == 0 ? left[row] : right[row];
                if (equality) {
                    // One constraint per equality row, its lower side.
                    REQUIRE(a.constraint_side[k] % 2 == 0);
                    CHECK((k + 1 == a.constraint_side.size() ||
                           a.constraint_side[k + 1] != a.constraint_side[k] + 1));
                    want = std::max(left[row], right[row]);
                    ++whole;
                }
                CHECK(a.weights[k] == static_cast<double>(want));
            }
            CHECK(a.objective_weight == 0.0);
        }
        CHECK((whole > 0) == (std::string(instance) == "egout.mps"));
        // Every build and reset that applied them counted.
        CHECK(shared.applied() == seen.size());
    }
}

TEST_CASE("fj_start_weights: a copy alone counts nothing, and a clear zeroes the count",
          "[fj][fj_start_weights]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const HighsLp lp = sided_model();
    const Setup s(lp, highs.getOptions().log_options);
    BestSink sink(*s.problem.integrality, 0);
    SharedFjWeights shared;
    FjStartWeights out;
    CHECK_FALSE(shared.copy(out));
    shared.publish(std::vector<std::int32_t>{3, 10, 5, 20, 9},
                   std::vector<std::int32_t>{4, 11, 6, 7, 8}, 0);
    // Taken, never searched: a worker stopped before its first attempt.
    FjWorker idle = make_worker(s, sink);
    idle.set_start_weights(&shared);
    CHECK(shared.applied() == 0);
    FjWorker fj = make_worker(s, sink);
    fj.set_start_weights(&shared);
    static_cast<void>(fj.run_attempt(kAttemptBudget));
    CHECK(shared.applied() == 1);
    // A clear empties the snapshot too, so no epoch's weights reach the next.
    shared.clear();
    CHECK(shared.applied() == 0);
    CHECK_FALSE(shared.copy(out));
}
