#include "long_lived.h"

#include "contested_pdlp.h"
#include "effort_ledger.h"
#include "fj_race.h"
#include "HConfig.h"  // CUPDLP_GPU
#include "heuristic_common.h"
#include "highs_context.h"
#include "io/HighsIO.h"
#include "long_lived_owner.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsSolution.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "parallel/HighsParallel.h"
#include "presolve/HighsPostsolveStack.h"
#include "scylla.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

namespace heuristics {

namespace {

// Best-first order of the queue and the drain; a NaN objective ranks last.
double rank(const HighsObjective& objective) {
    return std::isnan(objective.value) ? std::numeric_limits<double>::infinity() : objective.value;
}

LongLivedOwner::StartHook& start_hook() {
    static LongLivedOwner::StartHook hook;
    return hook;
}

// `LongLivedOwner::hardware_threads`: the CPUs in this process's affinity
// set on Linux, sized as HiGHS's `available_core_count` sizes it for
// machines past 1024 CPUs; `hardware_concurrency` elsewhere or when the set
// cannot be read.
unsigned allowed_hardware_threads() {
#ifdef __linux__
    const long conf = sysconf(_SC_NPROCESSORS_CONF);
    const int num_cpus = conf > 0 ? static_cast<int>(conf) : CPU_SETSIZE;
    cpu_set_t* set = CPU_ALLOC(num_cpus);
    if (set != nullptr) {
        const size_t size = CPU_ALLOC_SIZE(num_cpus);
        const int count = sched_getaffinity(0, size, set) == 0 ? CPU_COUNT_S(size, set) : 0;
        CPU_FREE(set);
        if (count > 0) {
            return static_cast<unsigned>(count);
        }
    }
#endif
    return std::thread::hardware_concurrency();
}

}  // namespace

SolutionQueue::SolutionQueue() {
    entries_.reserve(kLongLivedQueueCapacity);
}

bool SolutionQueue::push(int epoch, int source, const HighsObjective& objective,
                         const std::vector<double>& x) {
    const double key = rank(objective);
    std::scoped_lock lock(mtx_);
    if (epoch < epoch_) {
        return false;
    }
    if (!callback_sees_all_ && epoch == epoch_ && !may_improve(objective, bound_)) {
        return false;
    }
    if (entries_.size() < kLongLivedQueueCapacity) {
        entries_.push_back({.epoch = epoch, .source = source, .objective = objective, .x = x});
        return true;
    }
    // An entry of an older epoch than the point's goes first, whatever its
    // rank: the next drain drops it anyway, and objectives of two spaces do
    // not compare.
    auto victim =
        std::ranges::find_if(entries_, [epoch](const Entry& e) { return e.epoch < epoch; });
    if (victim == entries_.end()) {
        victim = std::ranges::max_element(entries_, {},
                                          [](const Entry& e) { return rank(e.objective); });
        if (!(key < rank(victim->objective))) {
            return false;
        }
    }
    victim->epoch = epoch;
    victim->source = source;
    victim->objective = objective;
    victim->x.assign(x.begin(), x.end());
    return true;
}

bool SolutionQueue::push_crowded(int epoch, int source, const HighsObjective& objective,
                                 const std::vector<double>& x) {
    std::scoped_lock lock(mtx_);
    if (epoch != epoch_ || !tries_left_ || !clears_margin(objective.value, bound_) ||
        (has_crowded_ && !(objective.value < crowded_.objective.value))) {
        return false;
    }
    crowded_.epoch = epoch;
    crowded_.source = source;
    crowded_.objective = objective;
    crowded_.x.assign(x.begin(), x.end());
    has_crowded_ = true;
    return true;
}

bool SolutionQueue::take(std::vector<Entry>& out, Entry& crowded) {
    out.clear();
    std::scoped_lock lock(mtx_);
    out.swap(entries_);
    // `out`'s old buffer came back empty; keep the queue's capacity so a
    // push never reallocates the entry array.
    entries_.reserve(kLongLivedQueueCapacity);
    std::swap(crowded, crowded_);
    return std::exchange(has_crowded_, false);
}

size_t SolutionQueue::publish(int epoch, double bound, bool callback_sees_all, bool tries_left) {
    std::scoped_lock lock(mtx_);
    epoch_ = epoch;
    bound_ = bound;
    callback_sees_all_ = callback_sees_all;
    tries_left_ = tries_left;
    const bool stale_crowded = has_crowded_ && crowded_.epoch < epoch;
    has_crowded_ = has_crowded_ && !stale_crowded;
    return std::erase_if(entries_, [epoch](const Entry& e) { return e.epoch < epoch; }) +
           static_cast<size_t>(stale_crowded);
}

// A running slot.  Built on the solving thread; `effort` and `end_s` are
// written on the slot's thread and read after the join.
struct LongLivedOwner::Slot {
    Slot(HighsMipSolver& mipsolver, LongLivedOwner& owner, const LongLivedSlotSpec& slot_spec,
         const Deadline& deadline)
        : spec(slot_spec),
          sink(mipsolver, owner, slot_spec.source),
          source(owner.restart_source(slot_spec.policy)),
          exec{.num_workers = 1,
               .base_seed = heuristic_base_seed(mipsolver.options_mip_->random_seed),
               .deadline = deadline,
               .log_options = mipsolver.options_mip_->log_options,
               // No terminator: `terminatorTerminated` writes, and only the
               // solving thread may.
               .terminator = {},
               .stop = &owner.stop_} {}

    LongLivedSlotSpec spec;
    LongLivedSink sink;
    RestartSource source;
    ExecutionContext exec;
    double start_s = 0.0;
    size_t effort = 0;
    double end_s = 0.0;
    // The GPU race's report, on its slot alone (`start_gpu`).
    std::optional<fj::GpuRaceReport> gpu;
};

LongLivedOwner::LongLivedOwner(HighsMipSolver& mipsolver)
    : mipsolver_(mipsolver),
      pool_(make_solution_pool(mipsolver.model_->integrality_, radius_mode(mipsolver))),
      pool_epoch_(mipsolver.mipdata_->numRestarts),
      deadline_(deadline_of(mipsolver)),
      hardware_threads_(allowed_hardware_threads()) {
    incumbent_origin_ = kSolutionSourceHeuristic;
    drained_.reserve(kLongLivedQueueCapacity);
    feed_incumbent(kSolutionSourceHeuristic);
    publish();
    if (start_hook()) {
        // A hook that throws after `start` leaves the destructor unrun:
        // join here, or the joinable thread terminates the test binary.
        try {
            start_hook()(mipsolver_, *this);
        } catch (...) {
            stop();
            throw;
        }
    }
}

LongLivedOwner::~LongLivedOwner() {
    join_threads();
}

void LongLivedOwner::set_start_hook(StartHook hook) {
    start_hook() = std::move(hook);
}

void LongLivedOwner::start(std::function<void(LongLivedOwner&)> body) {
    threads_.emplace_back([this, body = std::move(body)] {
        try {
            body(*this);
        } catch (...) {
            std::scoped_lock lock(error_mtx_);
            if (!error_) {
                error_ = std::current_exception();
            }
        }
    });
}

const ProblemView& LongLivedOwner::view() {
    if (!view_.has_value()) {
        view_.emplace(make_problem(mipsolver_, csc_));
    }
    return *view_;
}

Deadline LongLivedOwner::slot_deadline() const {
    // The stop flag on the deadline too, for the sub-algorithms that poll a
    // `Deadline` and not `exec` (recombine's bound-prop arm, FPR's DFS).
    Deadline deadline = deadline_;
    deadline.stop = &stop_;
    return deadline;
}

void LongLivedOwner::start_gpu() {
    const HighsOptions& options = *mipsolver_.options_mip_;
    // A device that failed once stays failed for the solve, so a restart
    // neither redoes its setup nor warns again (#283's review).
    if (gpu_slot_ || gpu_failed_ || !long_lived_gpu_requested(options) || stop_requested() ||
        deadline_.expired()) {
        return;
    }
#ifdef MIP_HEURISTICS_HAS_GPU_FJ
    const ProblemView& problem = view();
    const LongLivedSlotSpec spec{
        // FJ's name, as its `[HeurSol]` lines (from the source tag) carry
        // it, so the parser binds them by name and dispatch; `gpu_steps`
        // tells its `[Heur]` line from a CPU FJ slot's.
        .name = "fj",
        .source = kSolutionSourceFJ,
        .policy = SolutionPool::RestartPolicy::kMixed,
        .worker = static_cast<int>(options.mip_heuristic_long_lived_threads)};
    gpu_slot_ = std::make_unique<Slot>(mipsolver_, *this, spec, slot_deadline());
    Slot* slot = gpu_slot_.get();
    slot->gpu.emplace();
    const HighsTimer* timer = &mipsolver_.timer_;
    slot->start_s = timer->read();
    // `race_long_lived` throws nothing, so `end_s` is always written.
    start([slot, timer, &problem](LongLivedOwner& /*owner*/) {
        fj::race_long_lived(problem, slot->exec, slot->spec.worker, slot->source, slot->sink,
                            *slot->gpu);
        slot->effort = slot->gpu->effort;
        slot->end_s = timer->read();
    });
#endif
}

size_t LongLivedOwner::start_slots(std::span<const LongLivedSlotSpec> specs) {
    if (specs.empty() || stop_requested() || deadline_.expired() || !slots_.empty()) {
        return 0;
    }
    const Deadline deadline = slot_deadline();
    slots_.reserve(specs.size());
    const auto add = [&](const LongLivedSlotSpec& spec) {
        launch(*slots_.emplace_back(std::make_unique<Slot>(mipsolver_, *this, spec, deadline)));
    };
    // The pumps last: their setup is this thread's and unbounded in wall
    // time, and the others need not wait for it.
    std::vector<LongLivedSlotSpec> pumps;
    for (const LongLivedSlotSpec& spec : specs) {
        if (spec.run != nullptr) {
            add(spec);
        } else {
            pumps.push_back(spec);
        }
    }
    if (!pumps.empty() && build_pump_setup(pumps)) {
        for (const LongLivedSlotSpec& spec : pumps) {
            add(spec);
        }
    }
    return slots_.size();
}

void LongLivedOwner::launch(Slot& slot) {
    const HighsTimer* timer = &mipsolver_.timer_;
    const ProblemView& problem = view();
    slot.start_s = timer->read();
    start([&slot, timer, &problem, setup = pump_setup_.get()](LongLivedOwner& /*owner*/) {
        try {
            if (slot.spec.run != nullptr) {
                slot.effort = slot.spec.run(problem, slot.spec.budget, slot.exec, slot.spec.worker,
                                            slot.source, slot.sink);
            } else {
                // `Highs::run` starts a scheduler on a thread that has none,
                // of one worker per physical core: one of this thread alone
                // instead, gone with the thread.
                highs::parallel::initialize_scheduler(1);
                slot.effort =
                    scylla::run_until_stopped(*setup, problem, slot.spec.budget, slot.exec,
                                              slot.spec.worker, slot.source, slot.sink);
            }
        } catch (...) {
            slot.end_s = timer->read();
            throw;
        }
        slot.end_s = timer->read();
    });
}

bool LongLivedOwner::build_pump_setup(std::span<LongLivedSlotSpec> pumps) {
    const ProblemView& problem = view();
    // One LP copy a slot, as `mip_heuristic_scylla_pdlp_per_worker` (#410);
    // a GPU PDLP build shares one, as there, to keep one solve on the device.
#ifdef CUPDLP_GPU
    const int num_pdlps = 1;
#else
    const int num_pdlps = static_cast<int>(pumps.size());
#endif
    const ExecutionContext exec{
        .num_workers = 1,
        .base_seed = heuristic_base_seed(mipsolver_.options_mip_->random_seed),
        .deadline = slot_deadline(),
        .log_options = mipsolver_.options_mip_->log_options,
        .terminator = {},
        .stop = &stop_};
    const HighsInt pdlp_iter_cap =
        scylla::until_stopped_pdlp_iter_cap(pumps.front().budget.attempt_cap, problem.nnz);
    auto built = scylla::build_setup(mipsolver_, problem, exec, pdlp_iter_cap, num_pdlps);
    if (!built) {
        highsLogDev(mipsolver_.options_mip_->log_options, HighsLogType::kVerbose,
                    "[LongLivedPump] epoch=%d slots=0 reason=%s\n", pool_epoch_,
                    exec.deadline.expired() ? "deadline" : "setup");
        return false;
    }
    pump_setup_ = std::make_unique<scylla::Setup>(std::move(*built));
    const size_t nnz_lp = pump_setup_->pdlps.front()->nnz_lp();
    for (LongLivedSlotSpec& spec : pumps) {
        spec.budget = scylla::until_stopped_rounding_budget(spec.budget, nnz_lp);
    }
    highsLogDev(mipsolver_.options_mip_->log_options, HighsLogType::kVerbose,
                "[LongLivedPump] epoch=%d slots=%zu pdlps=%d pdlp_iter_cap=%d nnz=%zu nnz_lp=%zu "
                "attempt_cap=%zu\n",
                pool_epoch_, pumps.size(), num_pdlps, static_cast<int>(pdlp_iter_cap), problem.nnz,
                nnz_lp, pumps.front().budget.attempt_cap);
    return true;
}

void LongLivedOwner::log_pump() const {
    if (!pump_setup_) {
        return;
    }
    size_t moves = 0;
    double infeasible_at = -kHighsInf;
    for (const std::unique_ptr<ContestedPdlp>& pdlp : pump_setup_->pdlps) {
        moves += pdlp->cut_moves().size();
        infeasible_at = std::max(infeasible_at, pdlp->cut_infeasible_at());
    }
    highsLogDev(mipsolver_.options_mip_->log_options, HighsLogType::kVerbose,
                "[LongLivedPump] epoch=%d cut_moves=%zu infeasible_at=%.10g\n", pool_epoch_, moves,
                infeasible_at);
}

void LongLivedOwner::charge_slots(SlotStop why) {
    // Also with no slot to book: a pump whose setup failed leaves the view
    // over the model this phase ran on, and the next phase's is another.
    const double limit = deadline_.timer != nullptr ? deadline_.limit : kHighsInf;
    // What a slot that was still running had to stop for: the first of the
    // time limit and the owner's stop.
    const double trigger = std::min(stop_s_, limit);
    const char* reason = "end";
    if (limit <= stop_s_) {
        reason = "deadline";
    } else if (why == SlotStop::kRestart) {
        reason = "restart";
    }
    EffortLedger ledger(mipsolver_);
    auto book = [&](const Slot& slot) {
        const bool stopped = slot.end_s >= trigger;
        const double join_ms = stopped ? (slot.end_s - trigger) * 1000.0 : 0.0;
        std::optional<LongLivedGpu> gpu;
        if (slot.gpu.has_value()) {
            gpu = LongLivedGpu{.steps = slot.gpu->steps,
                               .context_pending = slot.gpu->context_pending};
        }
        ledger.charge_long_lived(slot.spec.name, slot.effort, slot.sink.accepted() > 0,
                                 slot.start_s, slot.end_s, stopped ? reason : "done",
                                 slot.sink.dispatch_id(), join_ms, gpu);
    };
    for (const std::unique_ptr<Slot>& slot : slots_) {
        book(*slot);
    }
    log_pump();
    if (gpu_slot_) {
        book(*gpu_slot_);
#ifdef MIP_HEURISTICS_HAS_GPU_FJ
        // One warning per solve; the bench-contract string only when no
        // phase of the solve raced.
        const std::optional<fj::GpuRaceReport>& report = gpu_slot_->gpu;
        if (report.has_value()) {
            gpu_raced_ = gpu_raced_ || report->raced;
            if (!report->error.empty()) {
                fj::warn_gpu_failure(mipsolver_.options_mip_->log_options, gpu_raced_,
                                     report->error);
                gpu_failed_ = true;
            }
        }
#endif
    }
    slots_.clear();
    gpu_slot_.reset();
    pump_setup_.reset();
    view_.reset();
    csc_ = CscMatrix{};
}

void LongLivedOwner::stop() {
    if (!stop_requested()) {
        stop_s_ = mipsolver_.timer_.read();
    }
    join_threads();
}

void LongLivedOwner::resume() {
    assert(threads_.empty() && slots_.empty() && !gpu_slot_);
    stop_.store(false, std::memory_order_release);
    // The new epoch's pool before a sink is built over it, and the queue
    // filtering against this epoch's bound before a member is queued.
    swap_pool();
    publish();
    const HighsOptions& options = *mipsolver_.options_mip_;
    const HighsLp& model = *mipsolver_.model_;
    // Whether a producer will restart from the pool at all: with none, a run
    // with the mode on does what a default run does.
    const bool producers =
        !long_lived_slot_specs(options, mipsolver_.mipdata_->ARindex_.size()).empty() ||
        (long_lived_gpu_requested(options) && !gpu_failed_);
    const double bound = highs_bound(mipsolver_) + model.offset_;
    const bool radius = pool_->has_radius();
    const int origin = restart_origin();
    size_t kept = 0;
    for (const CarriedMember& member : carried_) {
        std::vector<double> x;
        double objective = 0.0;
        if (!crush_feasible(mipsolver_, member.x, x, objective)) {
            continue;
        }
        ++kept;
        // One the new presolve made the incumbent's twin refuses it, so it goes
        // in, and to HiGHS, as the incumbent (#444).
        const int source = radius && is_incumbent(objective, x) ? origin : member.source;
        if (producers && clears_margin(objective, member.objective) &&
            clears_margin(objective, bound)) {
            static_cast<void>(
                queue_.push(pool_epoch_, source, highs_objective(model.col_cost_, x), x));
        }
        static_cast<void>(pool_->try_add(
            objective, std::make_shared<const std::vector<double>>(std::move(x)), source));
    }
    const size_t carried = carried_.size();
    carried_.clear();
    feed_incumbent(origin);
    highsLogDev(options.log_options, HighsLogType::kVerbose,
                "[LongLivedCarry] epoch=%d carried=%zu kept=%zu dropped=%zu\n", pool_epoch_,
                carried, kept, carried - kept);
}

void LongLivedOwner::carry_pool() {
    assert(threads_.empty() && pool_epoch_ == mipsolver_.mipdata_->numRestarts);
    carried_objective_ = mipsolver_.solution_objective_;
    pool_->entry_refs(refs_);
    carried_.clear();
    carried_.reserve(refs_.size());
    for (const SolutionPool::EntryRef& ref : refs_) {
        // As `transformNewIntegerFeasibleSolution` postsolves an incumbent.
        HighsSolution solution;
        solution.col_value = *ref.solution;
        solution.value_valid = true;
        mipsolver_.mipdata_->postSolveStack.undoPrimal(*mipsolver_.options_mip_, solution);
        carried_.push_back(
            {.objective = ref.objective, .source = ref.source, .x = std::move(solution.col_value)});
    }
    refs_.clear();
}

void LongLivedOwner::join_threads() {
    stop_.store(true, std::memory_order_release);
    for (std::thread& thread : threads_) {
        thread.join();
    }
    threads_.clear();
}

void LongLivedOwner::rethrow() {
    std::exception_ptr error;
    {
        std::scoped_lock lock(error_mtx_);
        error = std::exchange(error_, nullptr);
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

void LongLivedOwner::publish() {
    const size_t stale = queue_.publish(mipsolver_.mipdata_->numRestarts, highs_bound(mipsolver_),
                                        callback_sees_all(mipsolver_), tries_ > 0);
    dropped_.fetch_add(stale, std::memory_order_relaxed);
}

void LongLivedOwner::sync_epoch() {
    if (mipsolver_.mipdata_->numRestarts == pool_epoch_) {
        return;
    }
    swap_pool();
    // The fresh pool holds the incumbent from the start, as the first
    // epoch's does from the constructor: a sink built over an empty one
    // would count every offer as an improvement, and a restart source would
    // find no best member.
    feed_incumbent(restart_origin());
}

int LongLivedOwner::restart_origin() const {
    // The new presolve moves the bound's reference, so the objective in the
    // original space, untouched by it, says whether HiGHS found a new one.
    const bool same = mipsolver_.solution_objective_ == carried_objective_;
    return pool_->has_radius() && same ? incumbent_origin_ : kSolutionSourceHeuristic;
}

void LongLivedOwner::swap_pool() {
    pool_ = make_solution_pool(mipsolver_.model_->integrality_, radius_mode(mipsolver_));
    pool_epoch_ = mipsolver_.mipdata_->numRestarts;
    fed_bound_ = std::numeric_limits<double>::infinity();
    tries_ = kMaxCrowdedTries;
}

void LongLivedOwner::feed_incumbent(int origin) {
    // `highs_bound` is +inf while there is no incumbent, so an empty one is
    // never fed; within an epoch the bound only falls.
    const double bound = highs_bound(mipsolver_);
    if (!(bound < fed_bound_)) {
        return;
    }
    fed_bound_ = bound;
    tries_ = kMaxCrowdedTries;
    incumbent_origin_ = origin;
    admit_incumbent();
}

void LongLivedOwner::admit_incumbent() {
    const std::vector<double>& incumbent = mipsolver_.mipdata_->incumbent;
    static_cast<void>(pool_->try_add(pool_objective(mipsolver_, incumbent),
                                     std::make_shared<const std::vector<double>>(incumbent),
                                     incumbent_origin_, SolutionPool::Admission::kAlways));
}

bool LongLivedOwner::is_incumbent(double value, const std::vector<double>& x) const {
    const std::vector<double>& incumbent = mipsolver_.mipdata_->incumbent;
    // Without a bound no install gave it a tag to pass on (#444).
    if (!(highs_bound(mipsolver_) < kHighsInf) || !pool_->same_integers(x, incumbent)) {
        return false;
    }
    const double held = pool_objective(mipsolver_, incumbent);
    return !clears_margin(held, value) && !clears_margin(value, held);
}

const std::shared_ptr<SolutionPool>& LongLivedOwner::pool() {
    sync_epoch();
    return pool_;
}

RestartSource LongLivedOwner::restart_source(SolutionPool::RestartPolicy policy) {
    return [pool = pool(), policy](Rng& rng, std::vector<double>& out) {
        return pool->get_restart(rng, out, policy);
    };
}

void LongLivedOwner::seed(IncumbentSink& chain) {
    sync_epoch();
    // The chain's entries first, so an incumbent the chain found is their
    // twin and keeps its finder's tag.
    // With a radius they, or what they meet in the shared pool, may also keep
    // the incumbent out, and the chain's own copy of it may be the generic one
    // its pool starts from: the tag is the one remembered (#434, #438).
    const bool radius = pool_->has_radius();
    int origin = kSolutionSourceHeuristic;
    if (radius) {
        const bool fell = highs_bound(mipsolver_) < fed_bound_;
        origin = fell ? chain.incumbent_origin() : incumbent_origin_;
    }
    // The chain's generic copy of an incumbent without a bound is of a point
    // HiGHS refused, no find, and stays there (#445).
    const bool skip_copy = radius && !chain.starts_bounded();
    chain.entry_refs(refs_);
    for (const SolutionPool::EntryRef& ref : refs_) {
        if (skip_copy && ref.source == kSolutionSourceHeuristic) {
            continue;
        }
        const bool held = radius && is_incumbent(ref.objective, *ref.solution);
        static_cast<void>(pool_->try_add(ref.objective, ref.solution, held ? origin : ref.source));
    }
    refs_.clear();
    feed_incumbent(origin);
    // After a resume the bound has not moved, so that fed nothing; a copy the
    // pool still holds is refused as a twin.  Not without a bound: it is
    // never fed, and the remembered tag is not its finder's (#445).
    if (radius && highs_bound(mipsolver_) < kHighsInf) {
        admit_incumbent();
    }
}

void LongLivedOwner::log_pool() {
    const HighsLogOptions& log_options = mipsolver_.options_mip_->log_options;
    if (*log_options.log_dev_level < kHighsLogDevLevelVerbose) {
        return;
    }
    sync_epoch();
    highsLogDev(log_options, HighsLogType::kVerbose, "[LongLivedPool] epoch=%d %s\n", pool_epoch_,
                pool_fields(mipsolver_, *pool_).c_str());
}

void LongLivedOwner::drain() {
    sync_epoch();
    feed_incumbent(kSolutionSourceHeuristic);
    // Publishing first drops every entry from before a restart, and the
    // queue refuses older epochs from then on, so what `take` hands over
    // is all of the current epoch.
    publish();
    const bool has_crowded = queue_.take(drained_, crowded_);
    HighsMipSolverData& mipdata = *mipsolver_.mipdata_;
    const bool sees_all = callback_sees_all(mipsolver_);
    std::ranges::stable_sort(drained_, {},
                             [](const SolutionQueue::Entry& e) { return rank(e.objective); });
    // The tag of the entry that last lowered HiGHS's bound, if one did:
    // installs are serialised here, so that entry is the incumbent.
    int installed = kSolutionSourceNone;
    for (const SolutionQueue::Entry& entry : drained_) {
        // Against the live bound, which the entries before this one may
        // have lowered: best-first, so a later entry rarely gets through.
        const double bound = highs_bound(mipsolver_);
        if (!sees_all && !may_improve(entry.objective, bound)) {
            continue;
        }
        mipdata.trySolution(entry.x, entry.source);
        submitted_.fetch_add(1, std::memory_order_relaxed);
        if (highs_bound(mipsolver_) < bound) {
            installed = entry.source;
        }
    }
    drained_.clear();
    // The best point the radius refused (#432), after whatever crowded it out.
    // A bound the loop lowered refills the tries for this one already.
    if (installed != kSolutionSourceNone) {
        tries_ = kMaxCrowdedTries;
    }
    const double bound = highs_bound(mipsolver_);
    if (has_crowded && tries_ > 0 && clears_margin(crowded_.objective.value, bound)) {
        mipdata.trySolution(crowded_.x, crowded_.source);
        submitted_.fetch_add(1, std::memory_order_relaxed);
        if (highs_bound(mipsolver_) < bound) {
            installed = crowded_.source;
        } else {
            --tries_;
        }
    }
    if (installed != kSolutionSourceNone) {
        feed_incumbent(installed);
    }
    publish();
}

LongLivedSink::LongLivedSink(HighsMipSolver& mipsolver, LongLivedOwner& owner, int source)
    : HighsSink(mipsolver, owner.pool(), source),
      queue_(owner.queue()),
      cost_(mipsolver.model_->col_cost_),
      epoch_(mipsolver.mipdata_->numRestarts) {}

void LongLivedSink::on_accept(double objective, const std::vector<double>& solution, int source,
                              const WorkerTrace& trace, size_t effort_at) {
    // A point of another width cannot be this epoch's, and `trySolution`
    // refuses it before `addIncumbent`, so the callback would not see it
    // either: dropping it here loses nothing.
    if (solution.size() == cost_.size()) {
        static_cast<void>(queue_.push(epoch_, source, highs_objective(cost_, solution), solution));
    }
    trace_offer(trace, effort_at, objective);
}

bool LongLivedSink::on_crowded(double /*objective*/, const std::vector<double>& solution,
                               int source, const WorkerTrace& /*trace*/, size_t /*effort_at*/) {
    static_cast<void>(
        queue_.push_crowded(epoch_, source, highs_objective(cost_, solution), solution));
    return false;
}

LongLived::LongLived(HighsMipSolver& mipsolver) : mipsolver_(mipsolver) {
    if (mipsolver.submip || !mipsolver.options_mip_->mip_heuristic_long_lived) {
        return;
    }
    owner_ = std::make_unique<LongLivedOwner>(mipsolver);
    // Right after `runSetup`: the GPU race needs no presolve chain, and
    // spans it.  Before the pointer is published, so a throw here (the
    // view's copy, the thread's start) leaves no dangling `long_lived_`.
    owner_->start_gpu();
    mipsolver.long_lived_ = owner_.get();
}

LongLived::~LongLived() {
    mipsolver_.long_lived_ = nullptr;
}

void drain_long_lived(HighsMipSolver& mipsolver) {
    if (mipsolver.long_lived_ != nullptr) {
        mipsolver.long_lived_->drain();
    }
}

void start_long_lived(HighsMipSolver& mipsolver) {
    LongLivedOwner* owner = mipsolver.long_lived_;
    const HighsOptions& options = *mipsolver.options_mip_;
    if (owner == nullptr || options.mip_heuristic_long_lived_threads <= 0) {
        return;
    }
    const std::vector<LongLivedSlotSpec> specs =
        long_lived_slot_specs(options, mipsolver.mipdata_->ARindex_.size());
    const size_t started = owner->start_slots(specs);
    if (started == 0) {
        return;
    }
    // Once per solve: a resume after a restart starts the same slots again.
    const int threads = highs::parallel::num_threads();
    const unsigned hardware = owner->hardware_threads();
    if (mipsolver.mipdata_->numRestarts == 0 && long_lived_pump_withheld(options)) {
        highsLogUser(options.log_options, HighsLogType::kWarning,
                     "Long-lived mode: no Scylla slot runs beside the GPU race, which has the "
                     "device for the whole solve; the pre-root chain's Scylla still runs\n");
    }
    if (mipsolver.mipdata_->numRestarts == 0 &&
        long_lived_oversubscribes(threads, started, hardware)) {
        highsLogUser(options.log_options, HighsLogType::kWarning,
                     "Long-lived mode: %d scheduler threads and %zu slot thread(s) exceed the %u "
                     "hardware threads this process may use\n",
                     threads, started, hardware);
    }
}

void restart_long_lived(HighsMipSolver& mipsolver) {
    LongLivedOwner* owner = mipsolver.long_lived_;
    if (owner == nullptr) {
        return;
    }
    owner->stop();
    // Before `numRestarts` moves and the model is replaced: what the slots
    // queued since the last poll point is still in this space, and the
    // first drain after the restart would drop it as an older epoch's.
    // Before the booking, so each `[Heur]` line follows its phase's drains.
    owner->drain();
    owner->charge_slots(SlotStop::kRestart);
    owner->carry_pool();
}

void resume_long_lived(HighsMipSolver& mipsolver) {
    LongLivedOwner* owner = mipsolver.long_lived_;
    if (owner == nullptr || mipsolver.modelstatus_ != HighsModelStatus::kNotset ||
        mipsolver.terminate()) {
        return;
    }
    owner->resume();
    owner->start_gpu();
    start_long_lived(mipsolver);
}

void stop_long_lived(HighsMipSolver& mipsolver) {
    LongLivedOwner* owner = mipsolver.long_lived_;
    if (owner == nullptr) {
        return;
    }
    owner->stop();
    owner->drain();
    owner->charge_slots(SlotStop::kEnd);
    owner->log_pool();
    owner->rethrow();
}

}  // namespace heuristics
