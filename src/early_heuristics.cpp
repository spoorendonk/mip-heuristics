#include "early_heuristics.h"

#include "effort_ledger.h"
#include "fj.h"
#include "fj_personas.h"
#include "fj_race.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "highs_context.h"
#include "io/HighsIO.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsSolution.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "parallel/HighsParallel.h"
#include "presolve/HighsPostsolveStack.h"
#include "solution_sink.h"
#include "util/HighsCDouble.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace heuristics {

namespace {

// `log_options` with its log callbacks taken out: the log file and the
// console only.  Made on the solving thread, for the worker thread to log
// through.
HighsLogOptions without_callbacks(const HighsLogOptions& log_options) {
    HighsLogOptions streams = log_options;
    streams.user_log_callback = nullptr;
    streams.user_callback = nullptr;
    streams.user_callback_active = false;
    return streams;
}

// The FJ slot whose lane is cuOpt's unit-commitment start (#406), which
// early FJ also runs when `mip_heuristic_fj_personas` is on and the chain has
// such a slot (at least `kUnitCommitmentSlot + 1` threads).
constexpr int kUnitCommitmentSlot = 6;
static_assert(kLanePersonas[kUnitCommitmentSlot] == FjPersona::kUnitCommitment);

// Logs each improving point when a worker finds it (#240), since presolve
// may hold the handover back for many seconds.  Early FJ's slots offer into
// it from their own threads, so `on_accept` takes `mutex_`.
//
// What the worker thread touches of the solve is read-only for its whole
// length: `orig_model_` (presolve works on its own copy), the options, clock 0
// of `timer_`.  `solutionFeasible` is const and keeps its row values in a
// local.  The log line goes to the log file and the console at once, one
// `highsLogUser` call, as `[HeurSol]` is one `highsLogDev` call from a worker.
// Not to a log callback (#309): presolve logs on the solving thread meanwhile,
// and a callback need not be thread-safe (a Python one, say), so the line is
// kept for `deliver_to_callbacks`, which the solving thread calls after the
// join.  The improving-solution callback is not called here either: it writes
// `callback_->data_out`, which the solving thread uses too.  `runSetup` fires
// it for the handed-over point.
class ReportingSink final : public SolutionSink {
public:
    ReportingSink(const std::vector<HighsVarType>& integrality, int source,
                  const HighsMipSolver& mipsolver, const HighsLogOptions& streams)
        : SolutionSink(integrality, source), mipsolver_(mipsolver), streams_(streams) {}

    // Moves the best point that passed into `out`; whether there is one.  Only
    // after the join.
    [[nodiscard]] bool take_best_checked(std::vector<double>& out) {
        if (best_logged_ == kHighsInf) {
            return false;
        }
        out = std::move(best_checked_);
        return true;
    }

    // The lines logged to the file and the console, now to the log
    // callbacks, on the calling thread.  Only after the join, and once.
    void deliver_to_callbacks(const HighsLogOptions& log_options) {
        bool no_console = false;
        HighsLogOptions callbacks = log_options;
        callbacks.log_stream = nullptr;
        callbacks.log_to_console = &no_console;
        for (const std::string& line : lines_) {
            highsLogUser(callbacks, HighsLogType::kInfo, "%s", line.c_str());
        }
        lines_.clear();
    }

protected:
    void on_accept(double objective, const std::vector<double>& solution, int /*source*/,
                   const WorkerTrace& /*trace*/, size_t /*effort_at*/) override {
        const std::scoped_lock lock(mutex_);
        if (objective >= best_logged_) {
            return;
        }
        // The test `finish()` will apply, and the last point to pass is the
        // one it hands over, not the pool's best: a better point that fails
        // here must not cost the run a logged one.  `objective` is the view's
        // minimisation form; the line carries the model's own sense.
        MipViolation violation{};
        HighsCDouble quad_objective = 0.0;
        if (!mipsolver_.solutionFeasible(mipsolver_.orig_model_, solution, nullptr, violation,
                                         quad_objective)) {
            return;
        }
        best_logged_ = objective;
        best_checked_ = solution;
        std::array<char, 128> line{};
        std::snprintf(line.data(), line.size(),
                      "Early FeasibilityJump on the original model: objective %.12g found at "
                      "%.3fs\n",
                      static_cast<double>(quad_objective), mipsolver_.timer_.read());
        highsLogUser(streams_, HighsLogType::kInfo, "%s", line.data());
        lines_.emplace_back(line.data());
    }

private:
    const HighsMipSolver& mipsolver_;
    const HighsLogOptions& streams_;
    std::mutex mutex_;
    double best_logged_ = kHighsInf;
    std::vector<double> best_checked_;
    std::vector<std::string> lines_;
};

}  // namespace

// Everything the worker thread owns.  `storage`, `problem` and `sink` are
// built on that thread and read by `finish()` only after the join.  With
// `lane_slot`, that thread starts a second one for FJ slot
// `kUnitCommitmentSlot` once the view is built (#406), over the same view and
// sink, and joins it before it ends.
struct EarlyFj::Run {
    Run(HighsMipSolver& mipsolver, double effort, bool with_lane_slot)
        : solver(mipsolver),
          model(*mipsolver.orig_model_),
          options(*mipsolver.options_mip_),
          effort_option(effort),
          lane_slot(with_lane_slot),
          streams(without_callbacks(options.log_options)),
          exec{.num_workers = 1,
               .base_seed = heuristic_base_seed(options.random_seed),
               .deadline = deadline_of(mipsolver),
               // FJ's own dev lines too go to the file and the console
               // only (#309).
               .log_options = streams,
               // No terminator: `terminatorTerminated` writes, and this
               // thread is not the solve's.  The stop flag and the clock
               // are the write-free halves (`ExecutionContext`).
               .terminator = {},
               .stop = &stop} {}

    // The worker thread's body: build the view, size the budget, search.
    // Slot 0 is plain FJ.  The lane slot runs its lane (`fj_personas`), the
    // unit-commitment start first, with a budget of the same size: each
    // cuOpt lane has its own.  A rebuilt worker of either slot restarts from
    // the shared sink, so from the other slot's points too.  A lane thread
    // that cannot be started leaves slot 0 to run alone.
    void search() {
        std::thread lane_thread;
        try {
            auto view = make_problem(model, storage, options.mip_feasibility_tolerance,
                                     options.small_matrix_value);
            if (!view) {
                return;
            }
            problem.emplace(*view);
            const size_t total = heuristic_effort_budget(nnz, effort_option);
            HeuristicBudget budget = make_budget(
                total, 1, patience_threshold(nnz, options.mip_heuristic_fj_patience, total));
            // The record bounds the option to the enum's range.
            budget.restart = static_cast<RestartPoint>(options.mip_heuristic_fj_restart);
            sink.emplace(*problem->integrality, kSolutionSourceFJ, solver, streams);
            if (lane_slot) {
                HeuristicBudget lane = budget;
                lane.fj_personas = true;
                try {
                    lane_thread = std::thread([this, lane] {
                        try {
                            lane_effort = fj::run_until_stopped(
                                *problem, lane, exec, kUnitCommitmentSlot, RestartSource{}, *sink);
                        } catch (...) {
                            lane_error = std::current_exception();
                        }
                    });
                } catch (const std::system_error&) {
                    // No thread to be had: slot 0 alone, as without the lane.
                    lane_slot = false;
                }
            }
            effort = fj::run_until_stopped(*problem, budget, exec, 0, RestartSource{}, *sink);
        } catch (...) {
            error = std::current_exception();
        }
        if (lane_thread.joinable()) {
            // A slot 0 that threw leaves nothing to wait for.
            if (error) {
                stop.store(true, std::memory_order_relaxed);
            }
            lane_thread.join();
            effort += lane_effort;
            if (!error) {
                error = lane_error;
            }
        }
    }

    const HighsMipSolver& solver;
    const HighsLp& model;
    const HighsOptions& options;
    double effort_option;
    bool lane_slot;
    HighsLogOptions streams;
    // The original model's nnz, the unit of the budget and of the `[Heur]`
    // line both: read off the model, since the view may never be built.
    size_t nnz = static_cast<size_t>(model.a_matrix_.numNz());
    std::atomic<bool> stop{false};
    ExecutionContext exec;
    ProblemStorage storage;
    std::optional<ProblemView> problem;
    std::optional<ReportingSink> sink;
    // Both slots', once `search` has joined the lane slot.
    size_t effort = 0;
    std::exception_ptr error;
    // The lane slot's, written on its thread, read after its join.
    size_t lane_effort = 0;
    std::exception_ptr lane_error;
    double t0_s = 0.0;
    std::thread thread;
};

EarlyFj::EarlyFj(HighsMipSolver& mipsolver) : mipsolver_(mipsolver) {
    const HighsOptions& options = *mipsolver.options_mip_;
    // The GPU FJ race's CUDA context, created while presolve runs (#289).
    gpu_race_ = !mipsolver.submip && options.mip_heuristic_fj_gpu &&
                options.mip_heuristic_fj_effort > 0.0 && options.mip_heuristic_run_feasibility_jump;
#ifdef MIP_HEURISTICS_HAS_GPU_FJ
    if (gpu_race_) {
        fj::warm_gpu();
    }
#endif
    if (mipsolver.submip || options.mip_heuristic_early_fj_effort <= 0.0) {
        return;
    }
    // The chain has a slot on lane 6 when it runs FJ with that many workers
    // (`make_exec`); read here, on the solving thread.
    const bool lane_slot = options.mip_heuristic_fj_personas &&
                           options.mip_heuristic_fj_effort > 0.0 &&
                           options.mip_heuristic_run_feasibility_jump &&
                           highs::parallel::num_threads() > kUnitCommitmentSlot;
    run_ = std::make_unique<Run>(mipsolver, options.mip_heuristic_early_fj_effort, lane_slot);
    run_->t0_s = EffortLedger(mipsolver).now_s();
    Run* run = run_.get();
    run_->thread = std::thread([run] { run->search(); });
}

EarlyFj::~EarlyFj() {
    if (run_ && run_->thread.joinable()) {
        run_->stop.store(true, std::memory_order_relaxed);
        run_->thread.join();
        // Lines `finish()` did not deliver are left only by an early return
        // or a throw (a callback's, say); a callback called again while one
        // unwinds, from this noexcept destructor, could end the process.
        if (run_->sink.has_value() && std::uncaught_exceptions() == 0) {
            run_->sink->deliver_to_callbacks(mipsolver_.options_mip_->log_options);
        }
    }
#ifdef MIP_HEURISTICS_HAS_GPU_FJ
    // The end of the solve, past every dispatch: the context's creation
    // must finish before `main` returns into the runtime's teardown (#289).
    if (gpu_race_) {
        fj::wait_gpu_warmup();
    }
#endif
}

namespace {

// Whether `mipsolver`'s current original-space solution is feasible, by the
// same test `cleanupSolve` applies to it.
bool current_solution_feasible(const HighsMipSolver& mipsolver) {
    const double tol = mipsolver.options_mip_->mip_feasibility_tolerance;
    return mipsolver.solution_objective_ != kHighsInf && mipsolver.bound_violation_ <= tol &&
           mipsolver.integrality_violation_ <= tol && mipsolver.row_violation_ <= tol;
}

// Whether `a` differs from `b` by more than `checkAddSolution`'s relative
// tolerance, the test by which it reports a start's objective as changed.
bool objectives_differ(const HighsMipSolver& mipsolver, double a, double b) {
    return std::fabs(a - b) / (1.0 + std::fabs(b)) >
           mipsolver.options_mip_->mip_feasibility_tolerance;
}

// `point` crushed into the presolved space as `checkAddSolution` crushes a
// start, into `crushed`: whether it is feasible on the presolved model, by the
// test `point` passed on the original one, with its objective, in the
// original sense as `checkAddSolution` states it, in `objective`.  The crush
// moves only the postsolve stack's read cursor, which every crush sets before
// it reads.
bool crush(HighsMipSolver& mipsolver, const std::vector<double>& point,
           std::vector<double>& crushed, double& objective) {
    const HighsLp& presolved = *mipsolver.model_;
    crushed = mipsolver.mipdata_->postSolveStack.getReducedPrimalSolution(point);
    MipViolation violation{};
    HighsCDouble quad_objective = 0.0;
    if (crushed.size() != static_cast<std::size_t>(presolved.num_col_) ||
        !mipsolver.solutionFeasible(&presolved, crushed, nullptr, violation, quad_objective)) {
        return false;
    }
    // Presolve states its model as a minimisation; before presolve has run
    // (a test's `finish()`) the model is still the original, in its own sense.
    const int sense_change =
        static_cast<int>(mipsolver.orig_model_->sense_) * static_cast<int>(presolved.sense_);
    objective = static_cast<double>(sense_change) * static_cast<double>(quad_objective);
    return true;
}

// The start `checkAddSolution` will make of `point`, whose original-space
// `objective` and `violation` are given: whether there is one, with `point`,
// `objective` and `violation` then describing it, else why not in `reason`.
//
// `checkAddSolution` crushes `point` into the presolved space as the
// incumbent, takes the upper bound and `solution_objective_` from the crushed
// point's objective, and leaves `solution_` as `point`.  The crush only
// applies duplicate-column and linear transforms and drops removed columns,
// so two things can come apart:
// - The crushed point can be infeasible on the presolved model (#306), e.g.
//   when a dual reduction removed a column that another must compensate
//   for: it would set a cutoff no presolved point reaches.  Dropped.
// - It can be feasible with another objective (#343), e.g. when presolve
//   fixed a dominated column at the bound `point` does not take: the run
//   would report the crushed objective beside a vector that does not attain
//   it.  The crushed point is then postsolved, as `transformNewIntegerFeasible
//   Solution` postsolves every presolved incumbent, and its image becomes the
//   start if it passes both tests in its turn: feasible on the original model,
//   and crushed, feasible on the presolved one with the same objective.
//   Otherwise dropped: there is no repair LP here, unlike upstream's.
bool presolved_start(HighsMipSolver& mipsolver, std::vector<double>& point, double& objective,
                     MipViolation& violation, const char*& reason) {
    HighsSolution image;
    double crushed_objective = 0.0;
    if (!crush(mipsolver, point, image.col_value, crushed_objective)) {
        reason = "infeasible in the presolved model";
        return false;
    }
    if (!objectives_differ(mipsolver, crushed_objective, objective)) {
        return true;
    }

    image.value_valid = true;
    mipsolver.mipdata_->postSolveStack.undoPrimal(*mipsolver.options_mip_, image);
    MipViolation image_violation{};
    HighsCDouble image_quad_objective = 0.0;
    std::vector<double> recrushed;
    double recrushed_objective = 0.0;
    const bool attained =
        mipsolver.solutionFeasible(mipsolver.orig_model_, image.col_value, nullptr, image_violation,
                                   image_quad_objective) &&
        crush(mipsolver, image.col_value, recrushed, recrushed_objective) &&
        !objectives_differ(mipsolver, recrushed_objective,
                           static_cast<double>(image_quad_objective));
    if (!attained) {
        reason = "the presolved model gives it another objective and no feasible point attains it";
        return false;
    }
    const auto image_objective = static_cast<double>(image_quad_objective);
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "Early FeasibilityJump on the original model: objective %.12g postsolved from "
                 "its presolved image to objective %.12g\n",
                 objective, image_objective);
    point = std::move(image.col_value);
    objective = image_objective;
    violation = image_violation;
    return true;
}

}  // namespace

bool install_early_start(HighsMipSolver& mipsolver, std::vector<double>& point) {
    // Presolve's own verdict decides whether there is anything to hand
    // over: an optimal, infeasible or unbounded model, or one presolve ran
    // out of memory on, keeps what presolve concluded.
    const HighsModelStatus status = mipsolver.modelstatus_;
    if (status != HighsModelStatus::kNotset && status != HighsModelStatus::kTimeLimit) {
        return false;
    }

    // Checked on the original model with HiGHS's own test, which is what
    // `cleanupSolve` will judge `solution_` by.
    const HighsLp& model = *mipsolver.orig_model_;
    MipViolation violation{};
    HighsCDouble quad_objective = 0.0;
    if (!mipsolver.solutionFeasible(&model, point, nullptr, violation, quad_objective)) {
        return false;
    }
    auto objective = static_cast<double>(quad_objective);
    // `runSetup` follows only when presolve gave no verdict.  After a
    // time-out nothing searches: the bound set below is the point's own
    // original-space objective, which it attains, and nothing prunes on it.
    const char* reason = nullptr;
    if (status == HighsModelStatus::kNotset &&
        !presolved_start(mipsolver, point, objective, violation, reason)) {
        highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                     "Early FeasibilityJump on the original model: objective %.12g at %.3fs, "
                     "dropped: %s\n",
                     objective, EffortLedger(mipsolver).now_s(), reason);
        return false;
    }
    const auto sense = static_cast<double>(static_cast<int>(model.sense_));
    if (current_solution_feasible(mipsolver) &&
        sense * mipsolver.solution_objective_ <= sense * objective) {
        return false;
    }

    mipsolver.solution_ = std::move(point);
    mipsolver.solution_objective_ = objective;
    violation.copy(mipsolver.bound_violation_, mipsolver.row_violation_,
                   mipsolver.integrality_violation_);
    // The time is here because HiGHS prints no display row for a MIP start:
    // this is when HiGHS can first use the point, and the worker's `found at`
    // lines say when it existed.
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "Early FeasibilityJump on the original model: objective %.12g at %.3fs, passed "
                 "on as the MIP start\n",
                 objective, EffortLedger(mipsolver).now_s());

    // Presolve stopped on the time limit, so there is no `runSetup` to take
    // the bound from `solution_`.  `upper_bound` is still in the original
    // minimisation space here and `cleanupSolve` adds the presolved
    // model's offset to it, so this is what makes the run report the
    // solution's objective as its primal bound.  The improving-solution
    // callback, the saved list and the file are reported as upstream's
    // presolve-optimal exit reports its solution: with `-kHighsInf` as the
    // new upper limit, so the point always counts as improving.
    if (status == HighsModelStatus::kTimeLimit) {
        mipsolver.mipdata_->upper_bound = (sense * objective) - mipsolver.model_->offset_;
        mipsolver.mipdata_->saveReportMipSolution(-kHighsInf);
    }
    return true;
}

void EarlyFj::finish(bool run_to_budget) {
    if (!run_ || !run_->thread.joinable()) {
        return;
    }
    if (!run_to_budget) {
        run_->stop.store(true, std::memory_order_relaxed);
    }
    run_->thread.join();
    // Ahead of the hand-over's own lines, which a `found at` line precedes
    // in the log file, and of a worker exception, past which nothing would.
    if (run_->sink.has_value()) {
        run_->sink->deliver_to_callbacks(mipsolver_.options_mip_->log_options);
    }
    if (run_->error) {
        std::rethrow_exception(run_->error);
    }

    std::vector<double> best;
    const bool found = run_->sink.has_value() && run_->sink->take_best_checked(best);
    // Booked as found only when it was handed over, so `found=1` means the
    // run's answer can be this worker's.
    const bool installed = found && install_early_start(mipsolver_, best);
    EffortLedger ledger(mipsolver_);
    ledger.charge_early("early_fj", run_->effort, installed, run_->nnz, run_->t0_s, ledger.now_s());
}

}  // namespace heuristics
