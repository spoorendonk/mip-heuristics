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

SolutionPool::AddResult SolutionSink::admit(double objective, const std::vector<double>& solution) {
    const SolutionPool::AddResult added = pool_->try_add(objective, solution, source_);
    if (added.accepted) {
        accepted_.fetch_add(1, std::memory_order_relaxed);
    }
    return added;
}

bool SolutionSink::retry(double objective, const std::vector<double>& solution, int source,
                         const WorkerTrace& trace, size_t effort_at) {
    if (!on_crowded(objective, solution, source, trace, effort_at)) {
        return false;
    }
    static_cast<void>(pool_->try_add(objective,
                                     std::make_shared<const std::vector<double>>(solution), source,
                                     SolutionPool::Admission::kAlways));
    accepted_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// `accepted_` and `on_accept` both stay on the admission verdict: they feed
// `[Heur] found` and `[HeurSol] accepted`, whose meaning external tooling
// depends on.  Only the gates read the other flag.
SolutionSink::OfferResult SolutionSink::offer(double objective, const std::vector<double>& solution,
                                              const WorkerTrace& trace, size_t effort_at) {
    const SolutionPool::AddResult added = admit(objective, solution);
    bool accepted = added.accepted;
    if (accepted) {
        on_accept(objective, solution, source_, trace, effort_at);
    } else if (worth_retry(added, solution)) {
        accepted = retry(objective, solution, source_, trace, effort_at);
    }
    return OfferResult{.accepted = accepted, .improved_incumbent = added.improved_best};
}

SolutionSink::OfferResult SolutionSink::offer_held(double objective,
                                                   const std::vector<double>& solution,
                                                   const WorkerTrace& trace, size_t effort_at,
                                                   std::vector<Held>& held) {
    const SolutionPool::AddResult added = admit(objective, solution);
    const bool crowded = worth_retry(added, solution);
    if (added.accepted || crowded) {
        held.push_back({.objective = objective,
                        .solution = solution,
                        .source = source_,
                        .trace = trace,
                        .effort_at = effort_at,
                        .crowded = crowded});
    }
    return OfferResult{.accepted = added.accepted, .improved_incumbent = added.improved_best};
}

void SolutionSink::on_accept(double /*objective*/, const std::vector<double>& /*solution*/,
                             int /*source*/, const WorkerTrace& /*trace*/, size_t /*effort_at*/) {}
