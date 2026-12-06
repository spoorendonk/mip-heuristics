// FJ's native equality rows (#462): with `fj_native_equal`, `FjWorker`
// hands FJ an equality row as one `Equal` constraint, side 0, whose start
// weight is the larger of the row's two, and keeps a ranged row's two
// sides; and FJ's finds still hold on the model.  That the option reaches
// a solve's workers is `test_fj.cpp`'s.

#include "core_test_support.h"
#include "fj_start_weights.h"
#include "fj_worker.h"
#include "heuristic_context.h"
#include "Highs.h"
#include "test_paths.h"

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

using namespace core_test;

namespace {

// minimise x0 + x1 over integers in [0, 5]:
//   r0: x0 + x1 = 3;  r1: 1 <= x0 - x1 <= 2;  r2: x0 >= 1.
HighsLp equality_model() {
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = {1.0, 1.0};
    lp.col_lower_ = {0.0, 0.0};
    lp.col_upper_ = {5.0, 5.0};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
    lp.row_lower_ = {3.0, 1.0, 1.0};
    lp.row_upper_ = {3.0, 2.0, kHighsInf};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_ = {0, 3, 5};
    lp.a_matrix_.index_ = {0, 1, 2, 0, 1};
    lp.a_matrix_.value_ = {1.0, 1.0, 1.0, 1.0, -1.0};
    return lp;
}

// The last weights FJ was handed while alive.
class Observer {
public:
    Observer() {
        FjWorker::set_weights_observer_for_test([this](const FjAppliedWeightsForTest& a) {
            std::scoped_lock lock(mtx_);
            sides_.assign(a.constraint_side.begin(), a.constraint_side.end());
            weights_ = a.weights;
        });
    }
    Observer(const Observer&) = delete;
    Observer& operator=(const Observer&) = delete;
    ~Observer() { FjWorker::set_weights_observer_for_test({}); }

    std::vector<std::int32_t> sides() {
        std::scoped_lock lock(mtx_);
        return sides_;
    }
    std::vector<double> weights() {
        std::scoped_lock lock(mtx_);
        return weights_;
    }

private:
    std::mutex mtx_;
    std::vector<std::int32_t> sides_;
    std::vector<double> weights_;
};

}  // namespace

TEST_CASE("fj_native_equal: an equality row is one constraint, a ranged row two",
          "[fj][fj_native_equal]") {
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const HighsLp lp = equality_model();
    Setup s(lp, highs.getOptions().log_options);
    SharedFjWeights shared;
    shared.publish(std::vector<std::int32_t>{3, 5, 7}, std::vector<std::int32_t>{6, 4, 9}, 0);
    for (const bool native : {false, true}) {
        s.exec.fj_native_equal = native;
        BestSink sink(*s.problem.integrality, 0);
        Observer observer;
        FjWorker fj(s.problem, s.exec, sink, kBudget, kBudget, /*seed=*/7, {}, WorkerTrace{});
        fj.set_start_weights(&shared);
        run_until_found(fj, sink);
        if (native) {
            // r0 whole at the larger of 3 and 6; r1's sides; r2's lower.
            CHECK(observer.sides() == std::vector<std::int32_t>{0, 2, 3, 4});
            CHECK(observer.weights() == std::vector<double>{6.0, 5.0, 4.0, 7.0});
        } else {
            CHECK(observer.sides() == std::vector<std::int32_t>{0, 1, 2, 3, 4});
            CHECK(observer.weights() == std::vector<double>{3.0, 6.0, 5.0, 4.0, 7.0});
        }
        REQUIRE(sink.found);
        CHECK(is_feasible(lp, sink.solution));
    }
}

TEST_CASE("fj_native_equal: FJ's finds on equality rows hold on the model",
          "[fj][fj_native_equal]") {
    for (const char* name : {"egout", "rgn"}) {
        CAPTURE(name);
        Highs highs;
        highs.setOptionValue("output_flag", false);
        REQUIRE(highs.readModel(instances_dir() + "/" + name + ".mps") == HighsStatus::kOk);
        const HighsLp& lp = highs.getLp();
        Setup s(lp, highs.getOptions().log_options);
        // The fixture's default too, set here so this case does not lean on it.
        s.exec.fj_native_equal = true;
        BestSink sink(*s.problem.integrality, 0);
        FjWorker fj(s.problem, s.exec, sink, kBudget, kBudget, /*seed=*/0, {}, WorkerTrace{});
        run_until_found(fj, sink);
        REQUIRE(sink.found);
        CHECK(is_feasible(lp, sink.solution));
    }
}
