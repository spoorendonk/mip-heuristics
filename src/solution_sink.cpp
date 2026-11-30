#include "solution_sink.h"

#include "lp_data/HConst.h"

#include <atomic>
#include <memory>
#include <utility>
#include <vector>

std::shared_ptr<SolutionPool> make_solution_pool(const std::vector<HighsVarType>& integrality,
                                                 RadiusMode mode) {
    std::vector<bool> int_mask(integrality.size());
    bool any_integer = false;
    for (size_t j = 0; j < integrality.size(); ++j) {
        int_mask[j] = (integrality[j] != HighsVarType::kContinuous);
        any_integer = any_integer || int_mask[j];
    }
    // The radius is measured on integer columns: without one there is none.
    const bool radius = any_integer && mode != RadiusMode::kOff;
    auto pool = std::make_shared<SolutionPool>(radius ? kRadiusPoolCapacity : kPoolCapacity,
                                               radius ? mode : RadiusMode::kOff);
    pool->set_integer_mask(std::move(int_mask));
    return pool;
}

SolutionSink::SolutionSink(const std::vector<HighsVarType>& integrality, int source)
    : SolutionSink(make_solution_pool(integrality), source) {}

SolutionSink::SolutionSink(std::shared_ptr<SolutionPool> pool, int source)
    : pool_(std::move(pool)), source_(source) {}

SolutionSink::OfferResult SolutionSink::admit(double objective,
                                              const std::vector<double>& solution) {
    const SolutionPool::AddResult added = pool_->try_add(objective, solution, source_);
    if (added.accepted) {
        accepted_.fetch_add(1, std::memory_order_relaxed);
    }
    return OfferResult{.accepted = added.accepted, .improved_incumbent = added.improved_best};
}

// `accepted_` and `on_accept` both stay on the admission verdict: they feed
// `[Heur] found` and `[HeurSol] accepted`, whose meaning external tooling
// depends on.  Only the gates read the other flag.
SolutionSink::OfferResult SolutionSink::offer(double objective, const std::vector<double>& solution,
                                              const WorkerTrace& trace, size_t effort_at) {
    const OfferResult result = admit(objective, solution);
    if (result.accepted) {
        on_accept(objective, solution, source_, trace, effort_at);
    }
    return result;
}

SolutionSink::OfferResult SolutionSink::offer_held(double objective,
                                                   const std::vector<double>& solution,
                                                   const WorkerTrace& trace, size_t effort_at,
                                                   std::vector<Held>& held) {
    const OfferResult result = admit(objective, solution);
    if (result.accepted) {
        held.push_back({.objective = objective,
                        .solution = solution,
                        .source = source_,
                        .trace = trace,
                        .effort_at = effort_at});
    }
    return result;
}

void SolutionSink::on_accept(double /*objective*/, const std::vector<double>& /*solution*/,
                             int /*source*/, const WorkerTrace& /*trace*/, size_t /*effort_at*/) {}
