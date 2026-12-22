#include "fpr_lp_refs.h"

#include "deadline.h"
#include "Highs.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

// ===================================================================
// LP reference solutions
// ===================================================================

namespace {

// `setOptionValue` whose failure is not silent.  Every `Highs` instance we
// build sets `output_flag=false`, so a rejected write — an option renamed
// by a HiGHS tag bump, a value out of domain — reports itself only through
// the return status nobody was reading here.  One of the four writes below
// is `time_limit`, i.e. the whole reason this solve is bounded at all, so
// losing it silently is the failure this helper exists to prevent.
//
// Deliberately a second copy of `contested_pdlp.cpp`'s helper rather than a
// shared one: it is nine lines, the message names its own subsystem, and a
// common header for it would be a dependency between two translation units
// that otherwise share nothing.
template <typename T>
void set_option_or_die(Highs& highs, const char* name, T value) {
    if (highs.setOptionValue(name, value) != HighsStatus::kOk) {
        std::fprintf(stderr,
                     "fpr_lp reference LP: HiGHS rejected option '%s' (unknown name or invalid "
                     "value). This is a build-time bug, not a solve failure.\n",
                     name);
        // `assert` is a no-op under `NDEBUG`, which is every Release build,
        // and a silently unset `time_limit` is exactly what this guards —
        // so abort unconditionally, as the ContestedPdlp helper does.  Every
        // call site passes a compile-time-constant name, and the one
        // runtime-valued write is provably in domain (`time_limit` is
        // `min(30, remaining)` with `remaining > 0` checked just above).
        assert(false && "fpr_lp reference LP: unknown or invalid HiGHS option");
        std::abort();
    }
}

// Solve the zero-objective LP relaxation of the presolved MIP model.
// analytic_center: IPX with centring, as HiGHS's own root analytic center
// (`HighsMipSolverData::startAnalyticCenterComputation`) runs it; `centred`
// is set when centring succeeded.  Otherwise HiGHS's default LP solver
// (simplex, a vertex).
// lp_iterations: incremented by the LP iterations this solve consumed
// (simplex + IPM + crossover counts summed — a deliberate simple proxy;
// an IPM iteration costs more than a simplex one, but the counts are
// small and only feed the shared B&B heuristic-budget accounting).
std::vector<double> solve_lp_relaxation(const HighsMipSolver& mipsolver, bool analytic_center,
                                        const Deadline& deadline, int64_t& lp_iterations,
                                        bool& centred) {
    centred = false;
    // Respect the outer MIP time limit: never exceed what remains, cap at 30s.
    // Once the deadline has passed there is nothing to hand a sub-solver, and
    // 0.0 is not a way to say so: HiGHS's LP presolve guards its own timeout
    // on `time_limit > 0` (`Highs.cpp`), so 0.0 removes that guard, while
    // simplex guards on `< kHighsInf` (`HEkk.cpp`) and IPM on `>= 0.0`
    // (`ipx/control.cc`, where a *negative* limit is how "none" is spelled)
    // — neither excludes 0.0, so both read it as a finite limit *already
    // passed* and abort on their first check.
    // Neither is a limit anyone asked for, and LP presolve on a large model is
    // itself a real unbounded unit — so return before constructing `Highs`,
    // and ahead of the O(nnz) matrix copies below, which are equally wasted on
    // a solve that cannot run.
    // The scalar comes from the shared `Deadline` the caller threads in
    // (issue #118); it used to be `time_limit - timer_.read()` inlined here,
    // which is the same clock read and the same subtraction, but left this
    // file with a second spelling of the deadline and no way for the caller
    // to tell an expiry here from a failed solve.  `remaining()` is
    // `kHighsInf` when the solve carries no limit, which the cap below
    // collapses to 30 s exactly as before.
    const double remaining = deadline.remaining();
    if (remaining <= 0.0) {
        return {};
    }

    const auto* model = mipsolver.model_;
    const auto& mipdata = *mipsolver.mipdata_;
    const HighsInt ncol = model->num_col_;

    HighsLp lp;
    lp.num_col_ = ncol;
    lp.num_row_ = model->num_row_;
    lp.col_lower_ = model->col_lower_;
    lp.col_upper_ = model->col_upper_;
    lp.row_lower_ = model->row_lower_;
    lp.row_upper_ = model->row_upper_;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.num_col_ = ncol;
    lp.a_matrix_.num_row_ = model->num_row_;
    lp.a_matrix_.start_ = mipdata.ARstart_;
    lp.a_matrix_.index_ = mipdata.ARindex_;
    lp.a_matrix_.value_ = mipdata.ARvalue_;
    lp.col_cost_.assign(ncol, 0.0);

    Highs highs;
    set_option_or_die(highs, "output_flag", false);
    set_option_or_die(highs, "time_limit", std::min(30.0, remaining));
    if (analytic_center) {
        // HiGHS's own settings, except its 200-iteration cap: this solve
        // is bounded by the clock above.  Centring is what makes the point
        // the analytic center rather than merely interior, and presolve
        // stays off because postsolve can put integer columns back on
        // their bounds, which is no center at all (HiGHS's comment there).
        set_option_or_die(highs, "solver", "ipx");
        set_option_or_die(highs, "run_crossover", "off");
        set_option_or_die(highs, "run_centring", true);
        set_option_or_die(highs, "presolve", "off");
    }

    highs.passModel(std::move(lp));
    highs.run();

    const auto& info = highs.getInfo();
    lp_iterations += static_cast<int64_t>(info.simplex_iteration_count) +
                     static_cast<int64_t>(info.ipm_iteration_count) +
                     static_cast<int64_t>(info.crossover_iteration_count);
    centred = info.centring_status == kCentringStatusSuccess;

    const auto& sol = highs.getSolution();
    if (std::cmp_equal(sol.col_value.size(), ncol)) {
        return sol.col_value;
    }
    return {};
}

}  // namespace

std::vector<double> compute_analytic_center(const HighsMipSolver& mipsolver,
                                            const Deadline& deadline, int64_t& lp_iterations,
                                            bool& centred) {
    return solve_lp_relaxation(mipsolver, /*analytic_center=*/true, deadline, lp_iterations,
                               centred);
}

std::vector<double> compute_zero_obj_vertex(const HighsMipSolver& mipsolver,
                                            const Deadline& deadline, int64_t& lp_iterations) {
    bool centred = false;
    return solve_lp_relaxation(mipsolver, /*analytic_center=*/false, deadline, lp_iterations,
                               centred);
}
