#include "fj_personas.h"

#include "fj_substitution.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "structure.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <optional>
#include <random>
#include <utility>

// Deviations from cuOpt's starts (`cpu/starts/covering.cpp`,
// `cpu/starts/cardinality.cpp`), all for reproducibility or to read this
// model's tolerances:
// - No wall-clock budget of its own (cuOpt: 0.4 s covering, 0.5 s exact-k,
//   0.1 s anchor repair).
//   A start is O(rows log rows + passes * nnz log width), and
//   `kPersonaNnzLimit` is cuOpt's own size gate; a clock would make the
//   start, and so the whole FJ trajectory, depend on the machine.  It is
//   charged to FJ's effort and stops at the solve's deadline instead
//   (`StartBudget`, #326), which changes only a run the clock ends.
// - Stable sorts, so ties break by row or entry order on every standard
//   library rather than by `std::sort`'s implementation.
// - `problem.feastol` where cuOpt hard-codes `1e-6` (HiGHS's default
//   `mip_feasibility_tolerance` is that value), and a plain row sum where it
//   uses a compensated one.
// - The ambiguous-lock coins (`cpu/setup/bounds.cpp`) are an `Rng` of the
//   slot's seed and cuOpt's stream number, not its PCG.
// - Bound propagation (`cpu/setup/bounds.cpp`, #386) reads `feastol` where
//   cuOpt reads its integrality tolerance, to round a limit, and its
//   absolute tolerance, for the commit threshold: `FjWorker` rounds an
//   integer column's bounds with `feastol` too.  It takes a row's two
//   activities in one read of the row, the same sums.  Like cuOpt's it runs
//   whatever the model's size, after the lane's construction-time starts,
//   which read the model's bounds; unlike cuOpt's, lane 0 does not run it
//   (vanilla FJ here), and a deadline cut keeps the bounds it proved.  No
//   binary index is rebuilt after it, since nothing that follows reads one.
// - The ordinal-midpoint groups (`cpu/starts/cardinality.cpp`) are
//   `detect_structure`'s exact-k rows, which the exchange (#218) also reads
//   for cuOpt's cardinality index; that index also takes rows with a
//   negative uniform coefficient and reads a count side to `1e-6`, not
//   `kCountTol`.
// - A step the deadline cuts short keeps its input, where cuOpt's clock cut
//   of the anchor repair still keeps a partial repair that helps.
// - Above `kPersonaNnzLimit` every lane is seeded (`lane_persona`); cuOpt
//   gates only its lock, covering and exact-k steps by `start_nnz_limit`, so
//   its anchor repair, ordinal midpoint and precedence start still run on
//   such a model.
// - The precedence start (`cpu/starts/chain.cpp`, #370) stops at
//   `kPrecedenceEffortCap` units of its own charge, read at every row,
//   where cuOpt reads a 0.05 s clock every 512 rows; reaching it ends the
//   pass and keeps the best pass, as cuOpt's clock does.  Its gate counts
//   `detect_structure`'s rows, so it is evaluated once per dispatch, and
//   `lane_persona` seeds lane 8 rather than run it where the gate fails and
//   the lane has no other start.  cuOpt's `low_latency` mode, which turns
//   it off, has no counterpart here.  It reads `feastol` where cuOpt reads
//   its `row_tolerance`, 0.9 of its absolute tolerance, both for a row's
//   deficit and for counting violated rows.
// - The affine start (`cpu/starts/affine.cpp`, #371) stops at
//   `affine_effort_cap`, read between iterations, where cuOpt reads a
//   `min(3 s, 0.3 x the lane's time left)` clock: cuOpt's lane time is the
//   worker's effort here, its elapsed time the charge so far.  It reads
//   `feastol` for its violated-row count and its bound and integrality
//   check, where cuOpt reads its row and variable tolerances; its exchange
//   draws are an `Rng` of the slot's seed and `kAffineStream`, not cuOpt's
//   PCG.  On lanes 2 and 4 it follows bound propagation (#386) and reads
//   the propagated domains, as cuOpt's; it shares no lane with the
//   unit-commitment start (lane 6, #397) or the p-median start (#396; it
//   follows the network start, #383); like every lane, lanes 2 and 4 are
//   seeded above `kPersonaNnzLimit`.
// - cuOpt's integer cap and start clamp (`cap_integer_domains`,
//   `clamp_start_magnitude`, #379) hold a start the lane table builds
//   (`apply_persona`); a lane that keeps its point, a seeded lane that
//   neither propagates nor keeps a network start, and lane 0 start as FJ
//   does, unclamped, where cuOpt clamps every lane's start.  Nor is a
//   feasible kept point clamped (a network, p-median or unit-commitment
//   point, or an affine one that passes `affine_feasible`): cuOpt reports
//   it (`try_commit_start`, the affine start's report) before its clamp,
//   and nothing offers it here before the worker starts from it.  Only a
//   propagating lane's workers search the capped domains, the others the
//   model's bounds; every persona lane's worker holds its moves to
//   `kStartMagnitudeLimit` (#405), as cuOpt's climber does
//   (`search/update.hpp`), and lane 0's, which cuOpt's also holds, does not.

void StartBudget::poll() {
    next_poll_ = effort_ + kStartPollEffort;
    expired_ = exec_.past_deadline();
}

namespace {

// A sort's charge: `n log2 n` entries read.
size_t sort_effort(size_t n) {
    return n * static_cast<size_t>(std::bit_width(n));
}

double row_activity(const ProblemView& problem, HighsInt row, const std::vector<double>& x) {
    double sum = 0.0;
    for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
        sum += (*problem.ar_value)[p] * x[(*problem.ar_index)[p]];
    }
    return sum;
}

struct RepairMove {
    double effect;
    HighsInt var;
    double coeff;
    double new_val;
};

// cuOpt's `collect_row_repair_moves`: every integer column of the row that
// can move one step in the direction that shifts the row sum by
// `direction`, by decreasing effect.
void collect_repair_moves(const ProblemView& problem, HighsInt row, double direction,
                          const std::vector<double>& x, std::vector<RepairMove>& out) {
    const double tol = problem.feastol;
    out.clear();
    for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
        const HighsInt var = (*problem.ar_index)[p];
        if (!is_integer(*problem.integrality, var)) {
            continue;
        }
        const double coeff = (*problem.ar_value)[p];
        const double val = x[var];
        const double lb = (*problem.col_lower)[var];
        const double ub = (*problem.col_upper)[var];
        const bool is_bin = problem.binary[var] != 0;
        // Raising the column shifts the sum by `direction * coeff`.
        const double raise = direction * coeff;
        if (raise > 0 && val < ub - tol) {
            const double new_val = is_bin ? 1.0 : std::floor(val) + 1;
            if (new_val > val && new_val <= ub + tol) {
                out.push_back({raise, var, coeff, new_val});
            }
        } else if (raise < 0 && val > lb + tol) {
            const double new_val = is_bin ? 0.0 : std::ceil(val) - 1;
            if (new_val < val && new_val >= lb - tol) {
                out.push_back({-raise, var, coeff, new_val});
            }
        }
    }
    std::ranges::stable_sort(
        out, [](const RepairMove& a, const RepairMove& b) { return a.effect > b.effect; });
}

HighsInt row_width(const ProblemView& problem, HighsInt row) {
    return (*problem.ar_start)[row + 1] - (*problem.ar_start)[row];
}

// The side a row with activity `sum` violates: the direction to move its
// activity in (+1 up, -1 down) and the side to reach, or nothing when the
// row holds.  An equality is driven to its side from either direction.
struct Violation {
    double direction;
    double target;
};

std::optional<Violation> violated_side(double lb, double ub, double sum, double tol) {
    const bool has_lb = std::isfinite(lb);
    const bool has_ub = std::isfinite(ub);
    // `detect_structure`'s equality test, so an exact-k row is an equality
    // here too whatever the feasibility tolerance.
    const bool is_equality = has_lb && has_ub && std::abs(lb - ub) <= kExactKTol;
    if (is_equality && std::abs(sum - lb) > tol) {
        return Violation{sum < lb ? 1.0 : -1.0, lb};
    }
    if (has_lb && sum < lb - tol) {
        return Violation{1.0, lb};
    }
    if (has_ub && sum > ub + tol) {
        return Violation{-1.0, ub};
    }
    return std::nullopt;
}

// One covering pass over `order`: each row violated at `x` repaired by
// cuOpt's greedy one-step moves, equalities driven to their side.  Each row
// is charged its width plus one, so an empty row is charged too; a repaired
// one its width again and the sort of its moves.
void covering_pass(const ProblemView& problem, const std::vector<HighsInt>& order,
                   std::vector<double>& x, std::vector<RepairMove>& candidates,
                   StartBudget& budget) {
    const double tol = problem.feastol;
    for (const HighsInt row : order) {
        const HighsInt width = row_width(problem, row);
        if (budget.charge(static_cast<size_t>(width) + 1)) {
            return;
        }
        if (width == 0) {
            continue;
        }
        double sum = row_activity(problem, row, x);
        const auto violation =
            violated_side((*problem.row_lower)[row], (*problem.row_upper)[row], sum, tol);
        if (!violation) {
            continue;
        }
        const auto [direction, target] = *violation;
        collect_repair_moves(problem, row, direction, x, candidates);
        budget.charge(static_cast<size_t>(width) + sort_effort(candidates.size()));
        for (const RepairMove& m : candidates) {
            if (direction > 0 ? sum >= target - tol : sum <= target + tol) {
                break;
            }
            sum += m.coeff * (m.new_val - x[m.var]);
            x[m.var] = m.new_val;
        }
    }
}

// How many exact-k rows each column appears in. A deadline cut leaves it
// partial; the caller checks `budget.expired()`.
std::vector<HighsInt> exact_k_degrees(const ProblemView& problem, std::span<const ExactKRow> rows,
                                      StartBudget& budget) {
    const auto& start = *problem.ar_start;
    const auto& index = *problem.ar_index;
    std::vector<HighsInt> degree(static_cast<size_t>(problem.ncol), 0);
    for (const ExactKRow& r : rows) {
        if (budget.charge(static_cast<size_t>(row_width(problem, r.row)) + 1)) {
            break;
        }
        for (HighsInt p = start[r.row]; p < start[r.row + 1]; ++p) {
            ++degree[index[p]];
        }
    }
    return degree;
}

// Each column's decided value, -1 if undecided: rows in order, each fixing
// its free columns, lowest degree first, to reach exactly k ones. A deadline
// cut leaves it partial; the caller checks `budget.expired()`.
std::vector<int8_t> exact_k_states(const ProblemView& problem, std::span<const ExactKRow> rows,
                                   const std::vector<HighsInt>& degree, StartBudget& budget) {
    const auto& start = *problem.ar_start;
    const auto& index = *problem.ar_index;
    std::vector<int8_t> state(static_cast<size_t>(problem.ncol), -1);
    std::vector<HighsInt> free_vars;
    for (const ExactKRow& r : rows) {
        if (budget.charge(static_cast<size_t>(row_width(problem, r.row)) + 1)) {
            break;
        }
        HighsInt selected = 0;
        free_vars.clear();
        for (HighsInt p = start[r.row]; p < start[r.row + 1]; ++p) {
            const HighsInt var = index[p];
            selected += state[var] == 1 ? 1 : 0;
            if (state[var] < 0) {
                free_vars.push_back(var);
            }
        }
        const HighsInt needed = r.k - selected;
        if (needed < 0 || std::cmp_less(free_vars.size(), needed)) {
            continue;
        }
        std::ranges::stable_sort(free_vars,
                                 [&](HighsInt a, HighsInt b) { return degree[a] < degree[b]; });
        budget.charge(sort_effort(free_vars.size()));
        for (size_t i = 0; i < free_vars.size(); ++i) {
            state[free_vars[i]] = static_cast<int8_t>(std::cmp_less(i, needed) ? 1 : 0);
        }
    }
    return state;
}

// Each column's locks (cuOpt's `apply_lock_weighted_start` count): the
// rows with a finite side that raising (`up`) or lowering (`down`) it moves
// towards.  One pass over the rows, each charged its width plus one;
// nothing once the deadline cuts it.
struct Locks {
    std::vector<HighsInt> up;
    std::vector<HighsInt> down;
};

std::optional<Locks> count_locks(const ProblemView& problem, StartBudget& budget) {
    const auto ncol = static_cast<size_t>(problem.ncol);
    Locks locks{.up = std::vector<HighsInt>(ncol, 0), .down = std::vector<HighsInt>(ncol, 0)};
    for (HighsInt row = 0; row < problem.nrow; ++row) {
        if (budget.charge(static_cast<size_t>(row_width(problem, row)) + 1)) {
            return std::nullopt;
        }
        const HighsInt has_lb = std::isfinite((*problem.row_lower)[row]) ? 1 : 0;
        const HighsInt has_ub = std::isfinite((*problem.row_upper)[row]) ? 1 : 0;
        for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
            const HighsInt col = (*problem.ar_index)[p];
            const double coeff = (*problem.ar_value)[p];
            if (coeff > 0) {
                locks.up[col] += has_ub;
                locks.down[col] += has_lb;
            } else if (coeff < 0) {
                locks.up[col] += has_lb;
                locks.down[col] += has_ub;
            }
        }
    }
    return locks;
}

// Set every column with finite, distinct bounds to the bound `goes_up`
// picks for it, rounded for an integer column; the others keep their value.
template <class GoesUp>
void set_lock_bounds(const ProblemView& problem, std::vector<double>& x, GoesUp&& goes_up) {
    for (HighsInt col = 0; col < problem.ncol; ++col) {
        const double lower = (*problem.col_lower)[col];
        const double upper = (*problem.col_upper)[col];
        if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper) {
            continue;
        }
        const double value = goes_up(col) ? upper : lower;
        x[col] = is_integer(*problem.integrality, col) ? std::round(value) : value;
    }
}

// cuOpt's `card_group_of_variable` over `rows`: the one row (its index in
// `rows`) holding a column, -1 for none, -2 for several.  Nothing once the
// deadline cuts it.
std::optional<std::vector<HighsInt>> group_owners(const ProblemView& problem,
                                                  std::span<const ExactKRow> rows,
                                                  StartBudget& budget) {
    const auto& start = *problem.ar_start;
    const auto& index = *problem.ar_index;
    std::vector<HighsInt> owner(static_cast<size_t>(problem.ncol), -1);
    for (size_t g = 0; g < rows.size(); ++g) {
        const HighsInt row = rows[g].row;
        if (budget.charge(static_cast<size_t>(row_width(problem, row)) + 1)) {
            return std::nullopt;
        }
        const auto group = static_cast<HighsInt>(g);
        for (HighsInt p = start[row]; p < start[row + 1]; ++p) {
            HighsInt& o = owner[index[p]];
            o = o == -1 || o == group ? group : -2;
        }
    }
    return owner;
}

// Whether `row`, group `group` of `owner`, shares no column with another
// group and has exactly one member at 1 in `x` (cuOpt's one-hot test).
bool is_lone_one_hot(const ProblemView& problem, HighsInt row, HighsInt group,
                     const std::vector<HighsInt>& owner, const std::vector<double>& x) {
    HighsInt selected = 0;
    for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
        const HighsInt col = (*problem.ar_index)[p];
        if (owner[col] != group) {
            return false;
        }
        selected += x[col] > 0.5 ? 1 : 0;
    }
    return selected == 1;
}

// A point's rows violated by more than `feastol` and their total violation,
// cuOpt's `recompute_lhs` count and `total_violations`; the activities are
// left in `activity`.  A deadline cut leaves them partial; the caller checks
// `budget.expired()`.
struct RowViolations {
    HighsInt count = 0;
    double total = 0.0;
};

RowViolations evaluate_rows(const ProblemView& problem, const std::vector<double>& x,
                            std::vector<double>& activity, StartBudget& budget) {
    RowViolations out;
    for (HighsInt row = 0; row < problem.nrow; ++row) {
        if (budget.charge(static_cast<size_t>(row_width(problem, row)) + 1)) {
            break;
        }
        activity[row] = row_activity(problem, row, x);
        const double lower = (*problem.row_lower)[row];
        const double upper = (*problem.row_upper)[row];
        if (is_row_violated(activity[row], lower, upper, problem.feastol)) {
            ++out.count;
            out.total += row_violation(activity[row], lower, upper);
        }
    }
    return out;
}

// cuOpt's precedence test: fewer violated rows, then less violation.
bool fewer_violations(const RowViolations& a, const RowViolations& b) {
    return a.count < b.count || (a.count == b.count && a.total < b.total);
}

// Lane 8's construction-time starts as `lane_persona` picks them: exact-k
// (then covering) when an exact-k row with `k >= 1` exists, else covering
// when it is supported, else none.
FjPersona exact_k_persona(const RowStructure& structure) {
    // A `k = 0` row only re-fixes what the bound start already has at zero.
    if (std::ranges::any_of(structure.exact_k, [](const ExactKRow& r) { return r.k >= 1; })) {
        return FjPersona::kExactK;
    }
    return structure.lower_bound_rows > 0 ? FjPersona::kCovering : FjPersona::kSeeded;
}

}  // namespace

HighsInt count_violated_rows(const ProblemView& problem, const std::vector<double>& x,
                             StartBudget& budget) {
    HighsInt violated = 0;
    for (HighsInt row = 0; row < problem.nrow; ++row) {
        if (budget.charge(static_cast<size_t>(row_width(problem, row)) + 1)) {
            break;
        }
        violated += is_row_violated(row_activity(problem, row, x), (*problem.row_lower)[row],
                                    (*problem.row_upper)[row], problem.feastol)
                        ? 1
                        : 0;
    }
    return violated;
}

bool greedy_covering_start(const ProblemView& problem, std::vector<double>& x,
                           StartBudget& budget) {
    const HighsInt baseline = count_violated_rows(problem, x, budget);
    if (budget.expired()) {
        return false;
    }
    std::vector<double> candidate = x;
    std::vector<HighsInt> order(static_cast<size_t>(problem.nrow));
    std::ranges::iota(order, HighsInt{0});
    std::ranges::stable_sort(order, [&](HighsInt a, HighsInt b) {
        return row_width(problem, a) < row_width(problem, b);
    });
    budget.charge(sort_effort(order.size()));
    std::vector<RepairMove> candidates;
    for (int pass = 0; pass < kCoveringPasses && !budget.expired(); ++pass) {
        covering_pass(problem, order, candidate, candidates, budget);
    }
    const HighsInt violated = count_violated_rows(problem, candidate, budget);
    if (budget.expired() || violated >= baseline) {
        return false;
    }
    x = std::move(candidate);
    return true;
}

bool exact_k_start(const ProblemView& problem, std::span<const ExactKRow> rows,
                   std::vector<double>& x, StartBudget& budget) {
    if (rows.empty()) {
        return false;
    }
    std::vector<ExactKRow> by_width(rows.begin(), rows.end());
    std::ranges::stable_sort(by_width, [&](const ExactKRow& a, const ExactKRow& b) {
        return row_width(problem, a.row) < row_width(problem, b.row);
    });
    if (budget.charge(sort_effort(by_width.size()))) {
        return false;
    }

    const std::vector<HighsInt> degree = exact_k_degrees(problem, by_width, budget);
    if (budget.expired()) {
        return false;
    }
    const std::vector<int8_t> state = exact_k_states(problem, by_width, degree, budget);
    if (budget.expired()) {
        return false;
    }

    const HighsInt baseline = count_violated_rows(problem, x, budget);
    std::vector<double> candidate = x;
    for (HighsInt var = 0; var < problem.ncol; ++var) {
        if (state[var] >= 0) {
            candidate[var] = state[var];
        }
    }
    budget.charge(static_cast<size_t>(problem.ncol));
    const HighsInt violated = count_violated_rows(problem, candidate, budget);
    if (budget.expired() || violated >= baseline) {
        return false;
    }
    x = std::move(candidate);
    return true;
}

bool lock_weighted_start(const ProblemView& problem, std::vector<double>& x, StartBudget& budget) {
    const std::optional<Locks> locks = count_locks(problem, budget);
    if (!locks) {
        return false;
    }
    set_lock_bounds(problem, x, [&](HighsInt col) { return locks->up[col] <= locks->down[col]; });
    budget.charge(static_cast<size_t>(problem.ncol));
    return true;
}

Rng ambiguous_lock_rng(uint32_t seed) {
    return Rng((kAmbiguousLockStream << 32) | seed);
}

bool ambiguous_lock_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                          StartBudget& budget) {
    const std::optional<Locks> locks = count_locks(problem, budget);
    if (!locks) {
        return false;
    }
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    // cuOpt's order: a coin only for a column that does not go up outright.
    set_lock_bounds(problem, x, [&](HighsInt col) {
        const HighsInt up = locks->up[col];
        const HighsInt down = locks->down[col];
        const bool ambiguous = std::abs(up - down) <= kAmbiguousLockGap;
        return up < down || (ambiguous && coin(rng) < 0.5);
    });
    budget.charge(static_cast<size_t>(problem.ncol));
    return true;
}

bool anchor_repair(const ProblemView& problem, std::vector<double>& x, StartBudget& budget) {
    // The activities at the anchor and the rows violated there.
    std::vector<double> activity(static_cast<size_t>(problem.nrow));
    std::vector<HighsInt> violated;
    for (HighsInt row = 0; row < problem.nrow; ++row) {
        if (budget.charge(static_cast<size_t>(row_width(problem, row)) + 1)) {
            return false;
        }
        activity[row] = row_activity(problem, row, x);
        if (is_row_violated(activity[row], (*problem.row_lower)[row], (*problem.row_upper)[row],
                            problem.feastol)) {
            violated.push_back(row);
        }
    }
    const auto baseline = static_cast<HighsInt>(violated.size());
    if (baseline == 0 || baseline <= problem.nrow / kAnchorRepairViolatedShare) {
        return false;
    }
    std::vector<double> candidate = x;
    std::vector<RepairMove> candidates;
    for (const HighsInt row : violated) {
        if (budget.charge(static_cast<size_t>(row_width(problem, row)))) {
            return false;
        }
        const double lb = (*problem.row_lower)[row];
        const double ub = (*problem.row_upper)[row];
        // cuOpt moves each row from its activity at the anchor (its `h_lhs`,
        // not recomputed as earlier rows move shared columns), with no
        // tolerance on where it stops: kept as written.
        double sum = activity[row];
        double direction = 0.0;
        double target = 0.0;
        if (sum < lb) {
            direction = 1.0;
            target = lb;
        } else if (sum > ub) {
            direction = -1.0;
            target = ub;
        } else {
            continue;
        }
        collect_repair_moves(problem, row, direction, candidate, candidates);
        budget.charge(sort_effort(candidates.size()));
        for (const RepairMove& m : candidates) {
            if (direction > 0 ? sum >= target : sum <= target) {
                break;
            }
            sum += m.coeff * (m.new_val - candidate[m.var]);
            candidate[m.var] = m.new_val;
        }
    }
    const HighsInt after = count_violated_rows(problem, candidate, budget);
    if (budget.expired() || after >= baseline) {
        return false;
    }
    x = std::move(candidate);
    return true;
}

bool structural_completion_start(const ProblemView& problem, const RowStructure& structure,
                                 std::vector<double>& x, StartBudget& budget) {
    const bool locked = lock_weighted_start(problem, x, budget);
    const bool exact = exact_k_start(problem, structure.exact_k, x, budget);
    const bool covered = greedy_covering_start(problem, x, budget);
    const bool repaired = anchor_repair(problem, x, budget);
    return locked || exact || covered || repaired;
}

bool ordinal_midpoint_start(const ProblemView& problem, std::span<const ExactKRow> rows,
                            std::vector<double>& x, StartBudget& budget) {
    if (rows.empty()) {
        return false;
    }
    const std::optional<std::vector<HighsInt>> owner = group_owners(problem, rows, budget);
    if (!owner) {
        return false;
    }
    std::vector<HighsInt> groups;
    int64_t covered = 0;
    for (size_t g = 0; g < rows.size(); ++g) {
        const HighsInt row = rows[g].row;
        const HighsInt width = row_width(problem, row);
        if (budget.charge(static_cast<size_t>(width) + 1)) {
            return false;
        }
        if (width >= kOrdinalMinWidth &&
            is_lone_one_hot(problem, row, static_cast<HighsInt>(g), *owner, x)) {
            groups.push_back(row);
            covered += width;
        }
    }
    const auto n_binary = static_cast<int64_t>(std::ranges::count(problem.binary, uint8_t{1}));
    if (budget.charge(static_cast<size_t>(problem.ncol)) || groups.size() < kOrdinalMinGroups ||
        n_binary == 0 || kOrdinalCoverDen * covered < kOrdinalCoverNum * n_binary) {
        return false;
    }
    const auto& start = *problem.ar_start;
    const auto& index = *problem.ar_index;
    for (const HighsInt row : groups) {
        const HighsInt middle = start[row] + (row_width(problem, row) / 2);
        for (HighsInt p = start[row]; p < start[row + 1]; ++p) {
            x[index[p]] = p == middle ? 1.0 : 0.0;
        }
    }
    budget.charge(static_cast<size_t>(covered));
    return true;
}

bool precedence_start_applies(const RowStructure& structure) {
    // `detect_structure` gives every row exactly one kind.  cuOpt's gate
    // also passes a model with no rows, where the start can change nothing:
    // that one stays seeded here.
    const int64_t rows =
        std::accumulate(structure.count.begin(), structure.count.end(), int64_t{0});
    return rows > 0 &&
           kPrecedenceLowerDen * int64_t{structure.lower_only_rows} >= kPrecedenceLowerNum * rows;
}

namespace {

// A precedence row's head: its one positive coefficient on a continuous
// column.
struct Head {
    HighsInt col;
    double coeff;
};

// The head of `row`, or nothing for a row with none or several, which the
// precedence start leaves to the search.
std::optional<Head> precedence_head(const ProblemView& problem, HighsInt row) {
    std::optional<Head> head;
    for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
        const HighsInt var = (*problem.ar_index)[p];
        const double coeff = (*problem.ar_value)[p];
        if (coeff <= 0.0 || is_integer(*problem.integrality, var)) {
            continue;
        }
        if (head) {
            return std::nullopt;
        }
        head = Head{.col = var, .coeff = coeff};
    }
    return head;
}

// Raise `head` of a row short by `deficit` by the deficit over its
// coefficient, capped at its upper bound, `activity` following through its
// column; whether it moved.
bool raise_head(const ProblemView& problem, Head head, double deficit, std::vector<double>& x,
                std::vector<double>& activity, StartBudget& budget) {
    const double old_val = x[head.col];
    const double new_val =
        std::min((*problem.col_upper)[head.col], old_val + (deficit / head.coeff));
    const double delta = new_val - old_val;
    if (!(delta > 0.0) || !std::isfinite(new_val)) {
        return false;
    }
    x[head.col] = new_val;
    const CscMatrix& csc = *problem.csc;
    const HighsInt col_begin = csc.col_start[head.col];
    const HighsInt col_end = csc.col_start[head.col + 1];
    budget.charge(static_cast<size_t>(col_end - col_begin));
    for (HighsInt q = col_begin; q < col_end; ++q) {
        activity[csc.col_row[q]] += csc.col_val[q] * delta;
    }
    return true;
}

// One pass of the precedence start over the rows in order, until `budget`
// has charged `cap_at` (cuOpt reads its clock every 512 rows; the cap is
// read at every row).  `activity` follows every raise of the pass, as
// cuOpt's `h_lhs`.  Whether a head moved; the caller checks the deadline.
bool precedence_pass(const ProblemView& problem, std::vector<double>& x,
                     std::vector<double>& activity, StartBudget& budget, size_t cap_at) {
    bool changed = false;
    for (HighsInt row = 0; row < problem.nrow && budget.effort() < cap_at; ++row) {
        if (budget.charge(1)) {
            break;
        }
        const double lower = (*problem.row_lower)[row];
        if (!std::isfinite(lower) || std::isfinite((*problem.row_upper)[row])) {
            continue;
        }
        const double deficit = lower - activity[row];
        if (deficit <= problem.feastol) {
            continue;
        }
        budget.charge(static_cast<size_t>(row_width(problem, row)));
        const std::optional<Head> head = precedence_head(problem, row);
        changed = (head && raise_head(problem, *head, deficit, x, activity, budget)) || changed;
    }
    return changed;
}

}  // namespace

bool precedence_completion_start(const ProblemView& problem, const RowStructure& structure,
                                 std::vector<double>& x, StartBudget& budget) {
    if (!precedence_start_applies(structure)) {
        return false;
    }
    const size_t cap_at = budget.effort() + kPrecedenceEffortCap;
    std::vector<double> activity(static_cast<size_t>(problem.nrow));
    RowViolations best_violations = evaluate_rows(problem, x, activity, budget);
    if (budget.expired()) {
        return false;
    }
    std::vector<double> current = x;
    // Empty until a pass beats the start it was given.
    std::vector<double> best;
    for (int pass = 0; pass < kPrecedencePasses; ++pass) {
        const bool changed = precedence_pass(problem, current, activity, budget, cap_at);
        // cuOpt's `recompute_lhs` after each pass.
        const RowViolations after = evaluate_rows(problem, current, activity, budget);
        if (budget.expired()) {
            return false;
        }
        if (fewer_violations(after, best_violations)) {
            best_violations = after;
            best = current;
            budget.charge(static_cast<size_t>(problem.ncol));
            if (after.count == 0) {
                break;
            }
        }
        if (!changed || budget.effort() >= cap_at) {
            break;
        }
    }
    if (best.empty()) {
        return false;
    }
    x = std::move(best);
    return true;
}

// ── The affine equality start (#371; cuOpt's `cpu/starts/affine.cpp`) ──

bool affine_start_applies(const RowStructure& structure) {
    return structure.affine_rows > 0;
}

size_t affine_effort_cap(const StartBudget& budget) {
    return std::min(kAffineEffortCap,
                    (budget.lane_left() / kAffineLaneShareDen) * kAffineLaneShareNum);
}

Rng affine_rng(uint32_t seed) {
    return Rng((kAffineStream << 32) | seed);
}

namespace {

double dot2(const double* u, const double* v, size_t n) {
    Dot2 acc;
    for (size_t k = 0; k < n; ++k) {
        acc.add(u[k], v[k]);
    }
    return acc.value();
}

// The affine start's block: its rows, the columns' rounded domains, and
// each column's image in the block's rows, scaled and whitened.
struct AffineBlock {
    std::vector<HighsInt> rows;
    // cuOpt's `1 / sqrt` of each row's squared norm over the unfixed columns.
    std::vector<double> scale;
    // Lower triangle of the Gram matrix's Cholesky factor, row-major q x q.
    std::vector<double> chol;
    // Column `v`'s q entries at `v * q`, column-major.
    std::vector<double> columns;
    std::vector<double> norm;
    std::vector<double> lower;
    std::vector<double> upper;
    std::vector<uint8_t> integer;
    // The columns with a nonzero whitened image, in column order.
    std::vector<HighsInt> active;

    [[nodiscard]] size_t q() const { return rows.size(); }
    [[nodiscard]] const double* column(HighsInt v) const {
        return columns.data() + (static_cast<size_t>(v) * q());
    }
    // Forward substitution through the factor, in place.
    void whiten(double* a) const {
        const size_t n = q();
        for (size_t r = 0; r < n; ++r) {
            a[r] -= dot2(chol.data() + (r * n), a, r);
            a[r] /= chol[(r * n) + r];
        }
    }
};

// The block's rows: cuOpt's first `block_size` affine rows in row order.
std::vector<HighsInt> affine_rows(const ProblemView& problem, size_t block_size,
                                  StartBudget& budget) {
    std::vector<HighsInt> rows;
    rows.reserve(block_size);
    for (HighsInt row = 0; row < problem.nrow && rows.size() < block_size; ++row) {
        // At most the row's sides and entries.
        budget.charge(1 + static_cast<size_t>(row_width(problem, row)));
        if (is_affine_row(problem, row)) {
            rows.push_back(row);
        }
    }
    return rows;
}

// The rounded domains, and the rows' coefficients on the columns whose
// domain is not a point; false where cuOpt gives up (crossed bounds, a
// value that is not finite) or at `stop`, which is read before the block's
// columns are filled.
template <typename Stop>
bool affine_columns(const ProblemView& problem, const std::vector<double>& x, AffineBlock& block,
                    StartBudget& budget, Stop&& stop) {
    const auto n = static_cast<size_t>(problem.ncol);
    const size_t q = block.q();
    block.lower.resize(n);
    block.upper.resize(n);
    block.integer.resize(n);
    budget.charge(n);
    for (HighsInt v = 0; v < problem.ncol; ++v) {
        const bool integer = is_integer(*problem.integrality, v);
        const double lower = (*problem.col_lower)[v];
        const double upper = (*problem.col_upper)[v];
        block.integer[v] = integer ? 1 : 0;
        block.lower[v] = integer ? std::ceil(lower) : lower;
        block.upper[v] = integer ? std::floor(upper) : upper;
        if (block.lower[v] > block.upper[v] || !std::isfinite(x[v])) {
            return false;
        }
    }
    budget.charge(n * q);
    if (stop()) {
        return false;
    }
    block.columns.assign(n * q, 0.0);
    for (size_t r = 0; r < q; ++r) {
        const HighsInt row = block.rows[r];
        budget.charge(static_cast<size_t>(row_width(problem, row)));
        for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
            const HighsInt v = (*problem.ar_index)[p];
            if (block.lower[v] < block.upper[v]) {
                block.columns[(static_cast<size_t>(v) * q) + r] += (*problem.ar_value)[p];
            }
        }
    }
    return true;
}

// At every `kAffineCheckColumns`-th column `v` of a sweep over `n`, charge
// the next `kAffineCheckColumns` columns' work, `per_column` each, and read
// `stop`, where cuOpt's setup reads its clock: whether to stop.  Charged
// ahead, so the cap stops the sweep before the work that would cross it.
template <typename Stop>
bool sweep_stop(size_t v, size_t n, size_t per_column, StartBudget& budget, Stop&& stop) {
    if (v % kAffineCheckColumns != 0) {
        return false;
    }
    budget.charge(std::min(kAffineCheckColumns, n - v) * per_column);
    return stop();
}

// Scale each row to unit norm; false at a row of no norm, where cuOpt
// gives up, or at `stop`.
template <typename Stop>
bool scale_affine_rows(AffineBlock& block, size_t n, StartBudget& budget, Stop&& stop) {
    const size_t q = block.q();
    std::vector<Dot2> norms(q);
    for (size_t v = 0; v < n; ++v) {
        if (sweep_stop(v, n, q, budget, stop)) {
            return false;
        }
        const double* a = block.columns.data() + (v * q);
        for (size_t r = 0; r < q; ++r) {
            norms[r].add(a[r], a[r]);
        }
    }
    block.scale.resize(q);
    for (size_t r = 0; r < q; ++r) {
        const double s = norms[r].value();
        if (!(s > 0) || !std::isfinite(s)) {
            return false;
        }
        block.scale[r] = 1 / std::sqrt(s);
    }
    for (size_t v = 0; v < n; ++v) {
        if (sweep_stop(v, n, q, budget, stop)) {
            return false;
        }
        double* a = block.columns.data() + (v * q);
        for (size_t r = 0; r < q; ++r) {
            a[r] *= block.scale[r];
        }
    }
    return true;
}

// The scaled rows' Gram matrix, its lower triangle with entry (r, s) at
// `r * (r + 1) / 2 + s`.  cuOpt sums each entry over the columns in order
// with Dot2; this sums all of them in one sweep of the columns, each entry
// in the same order, so the same values.  False at `stop`.
template <typename Stop>
bool affine_gram(const AffineBlock& block, size_t n, std::vector<Dot2>& gram, StartBudget& budget,
                 Stop&& stop) {
    const size_t q = block.q();
    gram.assign(q * (q + 1) / 2, Dot2{});
    for (size_t v = 0; v < n; ++v) {
        if (sweep_stop(v, n, gram.size(), budget, stop)) {
            return false;
        }
        const double* a = block.columns.data() + (v * q);
        size_t k = 0;
        for (size_t r = 0; r < q; ++r) {
            for (size_t s = 0; s <= r; ++s) {
                gram[k++].add(a[r], a[s]);
            }
        }
    }
    return true;
}

// The Cholesky factor of `gram` plus `kAffineRidge` on its diagonal, into
// `block.chol`; false at a factor that is not positive definite, where
// cuOpt gives up.
bool factor_gram(const std::vector<Dot2>& gram, AffineBlock& block, StartBudget& budget) {
    const size_t q = block.q();
    block.chol.assign(q * q, 0.0);
    budget.charge((q * q * q / 6) + (q * q));
    for (size_t r = 0; r < q; ++r) {
        for (size_t s = 0; s <= r; ++s) {
            block.chol[(r * q) + s] = gram[(r * (r + 1) / 2) + s].value();
        }
    }
    for (size_t r = 0; r < q; ++r) {
        block.chol[(r * q) + r] += kAffineRidge;
        for (size_t s = 0; s <= r; ++s) {
            const double a = block.chol[(r * q) + s] -
                             dot2(block.chol.data() + (r * q), block.chol.data() + (s * q), s);
            if (r == s) {
                if (!(a > 0) || !std::isfinite(a)) {
                    return false;
                }
                block.chol[(r * q) + s] = std::sqrt(a);
            } else {
                block.chol[(r * q) + s] = a / block.chol[(s * q) + s];
            }
        }
    }
    return true;
}

// Scale the rows, then factor their Gram matrix; false where cuOpt gives
// up, or at `stop`.
template <typename Stop>
bool factor_affine_block(AffineBlock& block, size_t n, StartBudget& budget, Stop&& stop) {
    std::vector<Dot2> gram;
    return scale_affine_rows(block, n, budget, stop) && affine_gram(block, n, gram, budget, stop) &&
           factor_gram(gram, block, budget) && !stop();
}

// The whole of cuOpt's setup: rows, columns, factor, then each column
// whitened and, with a nonzero image, made active and set to 0 clamped
// into its domain in `point`.  False, `point` partly set, where cuOpt's
// setup returns.
template <typename Stop>
bool build_affine_block(const ProblemView& problem, std::vector<double>& point, AffineBlock& block,
                        StartBudget& budget, Stop&& stop) {
    const auto n = static_cast<size_t>(problem.ncol);
    const size_t block_size = n == 0 ? 0 : std::min(kAffineMaxRows, kAffineBlockEntries / n);
    if (block_size == 0) {
        return false;
    }
    block.rows = affine_rows(problem, block_size, budget);
    if (block.rows.empty() || stop() || !affine_columns(problem, point, block, budget, stop) ||
        !factor_affine_block(block, n, budget, stop)) {
        return false;
    }
    const size_t q = block.q();
    block.norm.assign(n, 0.0);
    block.active.reserve(n);
    budget.charge(2 * n);
    for (HighsInt v = 0; v < problem.ncol; ++v) {
        if (sweep_stop(static_cast<size_t>(v), n, q * (q + 3) / 2, budget, stop)) {
            return false;
        }
        double* a = block.columns.data() + (static_cast<size_t>(v) * q);
        block.whiten(a);
        block.norm[v] = dot2(a, a, q);
        if (!std::isfinite(block.norm[v])) {
            return false;
        }
        if (block.norm[v] > 0) {
            block.active.push_back(v);
            point[v] = std::clamp(0.0, block.lower[v], block.upper[v]);
        }
    }
    return !block.active.empty() && !stop();
}

// cuOpt's Gram-row cache: row `u` of the whitened columns' Gram matrix on
// the active columns, least recently used out.  A full matrix would be
// quadratic in the columns.
class GramCache {
public:
    // Room for every row is reserved, not filled: a row is taken as it is
    // first used, so the pointers `row` returns stay valid.
    GramCache(const AffineBlock& block, size_t n)
        : block_(block),
          n_(n),
          capacity_(std::min(kAffineCacheRows, std::max<size_t>(1, kAffineCacheEntries / n))),
          slot_of_(n, -1) {
        rows_.reserve(capacity_ * n);
        owner_.reserve(capacity_);
        age_.reserve(capacity_);
    }

    const double* row(HighsInt u, StartBudget& budget) {
        HighsInt slot = slot_of_[u];
        if (slot < 0) {
            if (owner_.size() < capacity_) {
                slot = static_cast<HighsInt>(owner_.size());
                owner_.push_back(u);
                age_.push_back(0);
                rows_.resize(rows_.size() + n_);
            } else {
                slot = static_cast<HighsInt>(std::ranges::min_element(age_) - age_.begin());
                slot_of_[owner_[slot]] = -1;
            }
            owner_[slot] = u;
            slot_of_[u] = slot;
            double* out = rows_.data() + (static_cast<size_t>(slot) * n_);
            std::fill_n(out, n_, 0.0);
            const double* a = block_.column(u);
            const size_t q = block_.q();
            for (const HighsInt v : block_.active) {
                out[v] = dot2(a, block_.column(v), q);
            }
            out[u] = block_.norm[u];
            budget.charge(n_ + (block_.active.size() * q) + age_.size());
        }
        age_[slot] = ++clock_;
        return rows_.data() + (static_cast<size_t>(slot) * n_);
    }

private:
    const AffineBlock& block_;
    size_t n_;
    size_t capacity_;
    std::vector<double> rows_;
    std::vector<HighsInt> owner_;
    std::vector<HighsInt> slot_of_;
    std::vector<uint64_t> age_;
    uint64_t clock_ = 0;
};

// The descent's state: the point, the whitened residual and multiplier, and
// each active column's gradients.
class AffineDescent {
public:
    AffineDescent(const ProblemView& problem, const AffineBlock& block, std::vector<double> point)
        : problem_(problem),
          block_(block),
          cache_(block, point.size()),
          point_(std::move(point)),
          error_(block.q(), 0.0),
          multiplier_(block.q(), 0.0),
          residual_gradient_(point_.size(), 0.0),
          multiplier_gradient_(point_.size(), 0.0),
          gradient_(point_.size(), 0.0) {
        donors_.reserve(block.active.size());
    }

    [[nodiscard]] const std::vector<double>& point() const { return point_; }

    // cuOpt's `refresh`: the residual from the model, whitened, and both
    // gradients from it.
    void refresh(StartBudget& budget) {
        const size_t q = block_.q();
        for (size_t r = 0; r < q; ++r) {
            const HighsInt row = block_.rows[r];
            Dot2 activity;
            for (HighsInt p = (*problem_.ar_start)[row]; p < (*problem_.ar_start)[row + 1]; ++p) {
                activity.add((*problem_.ar_value)[p], point_[(*problem_.ar_index)[p]]);
            }
            budget.charge(static_cast<size_t>(row_width(problem_, row)));
            error_[r] = (activity.value() - (*problem_.row_lower)[row]) * block_.scale[r];
        }
        block_.whiten(error_.data());
        for (const HighsInt v : block_.active) {
            const double* a = block_.column(v);
            residual_gradient_[v] = dot2(a, error_.data(), q);
            multiplier_gradient_[v] = dot2(a, multiplier_.data(), q);
        }
        budget.charge((q * q) + (2 * block_.active.size() * q));
    }

    [[nodiscard]] double metric(StartBudget& budget) const {
        budget.charge(error_.size());
        return dot2(error_.data(), error_.data(), error_.size());
    }

    // The best integer-rounded coordinate step; whether one gained more than
    // `improvement`, which it lowers to the gain.  Sets every active
    // column's gradient, which the exchange reads.
    bool coordinate_move(double& improvement, StartBudget& budget) {
        HighsInt chosen = -1;
        double chosen_delta = 0.0;
        budget.charge(block_.active.size());
        for (const HighsInt v : block_.active) {
            const double g = residual_gradient_[v] + multiplier_gradient_[v];
            gradient_[v] = g;
            const double norm = block_.norm[v];
            double delta = -g / norm;
            if (block_.integer[v] != 0) {
                delta = std::round(delta);
            }
            delta = std::clamp(delta, block_.lower[v] - point_[v], block_.upper[v] - point_[v]);
            const double cost = delta * ((2 * g) + (norm * delta));
            if (std::isfinite(delta) && cost < improvement) {
                improvement = cost;
                chosen = v;
                chosen_delta = delta;
            }
        }
        if (chosen < 0) {
            return false;
        }
        move(chosen, chosen_delta, budget);
        return true;
    }

    // A unit exchange from a donor integer column, one of up to
    // `kAffineDonorDraws` drawn by `rng`, to the receiver that gains most
    // over `improvement`; whether one did.
    template <typename Stop>
    bool exchange_move(double improvement, Rng& rng, StartBudget& budget, Stop&& stop) {
        donors_.clear();
        budget.charge(block_.active.size());
        for (const HighsInt v : block_.active) {
            if (block_.integer[v] != 0 && point_[v] - 1 >= block_.lower[v]) {
                donors_.push_back(v);
            }
        }
        HighsInt donor = -1;
        HighsInt receiver = -1;
        const size_t draws = std::min(kAffineDonorDraws, donors_.size());
        for (size_t k = 0; k < draws && !stop(); ++k) {
            const size_t j = k + static_cast<size_t>(rng() % (donors_.size() - k));
            std::swap(donors_[k], donors_[j]);
            const HighsInt u = donors_[k];
            const double* gram = cache_.row(u, budget);
            const double removal = block_.norm[u] - (2 * gradient_[u]);
            budget.charge(block_.active.size());
            for (const HighsInt v : block_.active) {
                if (v == u || block_.integer[v] == 0 || point_[v] + 1 > block_.upper[v]) {
                    continue;
                }
                const double cost = removal + block_.norm[v] + (2 * (gradient_[v] - gram[v]));
                if (cost < improvement) {
                    improvement = cost;
                    donor = u;
                    receiver = v;
                }
            }
            if (donor >= 0) {
                break;
            }
        }
        if (donor < 0) {
            return false;
        }
        move(donor, -1.0, budget);
        move(receiver, 1.0, budget);
        return true;
    }

    // cuOpt's augmented-Lagrangian step at a stall: the multiplier follows
    // the residual, and decays every `kAffineDecayPeriod` stalls.
    void stall(int stalls, StartBudget& budget) {
        const bool decay = stalls % kAffineDecayPeriod == 0;
        for (size_t r = 0; r < error_.size(); ++r) {
            multiplier_[r] += kAffineMultiplierStep * error_[r];
            if (decay) {
                multiplier_[r] *= kAffineMultiplierDecay;
            }
        }
        for (const HighsInt v : block_.active) {
            multiplier_gradient_[v] += kAffineMultiplierStep * residual_gradient_[v];
            if (decay) {
                multiplier_gradient_[v] *= kAffineMultiplierDecay;
            }
        }
        budget.charge(error_.size() + block_.active.size());
    }

private:
    // Column `u` by `delta`: the residual through its image, the gradients
    // through its Gram row.
    void move(HighsInt u, double delta, StartBudget& budget) {
        point_[u] += delta;
        const double* a = block_.column(u);
        for (size_t r = 0; r < error_.size(); ++r) {
            error_[r] += delta * a[r];
        }
        const double* gram = cache_.row(u, budget);
        for (const HighsInt v : block_.active) {
            residual_gradient_[v] += delta * gram[v];
        }
        budget.charge(error_.size() + block_.active.size());
    }

    const ProblemView& problem_;
    const AffineBlock& block_;
    GramCache cache_;
    std::vector<double> point_;
    std::vector<double> error_;
    std::vector<double> multiplier_;
    std::vector<double> residual_gradient_;
    std::vector<double> multiplier_gradient_;
    std::vector<double> gradient_;
    std::vector<HighsInt> donors_;
};

// The best point the descent has met, by fewer violated rows then less
// total violation; empty until one beats the start the descent was given.
struct AffineBest {
    RowViolations violations;
    std::vector<double> point;
    double metric = std::numeric_limits<double>::infinity();

    // Check `x`, a new lowest residual, on the whole model, and keep it if
    // it beats the best or is feasible.  Whether the descent ends: at a
    // feasible point, which is kept, or at the deadline, which keeps
    // nothing.
    bool offer(const ProblemView& problem, const std::vector<double>& x,
               std::vector<double>& activity, StartBudget& budget) {
        const RowViolations now = evaluate_rows(problem, x, activity, budget);
        if (budget.expired()) {
            return true;
        }
        const bool feasible = now.count == 0 && within_domains(problem, x, budget);
        if (feasible || fewer_violations(now, violations)) {
            violations = now;
            point = x;
            budget.charge(static_cast<size_t>(problem.ncol));
        }
        return feasible;
    }
};

}  // namespace

bool within_domains(const ProblemView& problem, const std::vector<double>& x, StartBudget& budget) {
    budget.charge(static_cast<size_t>(problem.ncol));
    for (HighsInt v = 0; v < problem.ncol; ++v) {
        const double value = x[v];
        if (value < (*problem.col_lower)[v] - problem.feastol ||
            value > (*problem.col_upper)[v] + problem.feastol ||
            (is_integer(*problem.integrality, v) &&
             std::abs(value - std::round(value)) > problem.feastol)) {
            return false;
        }
    }
    return true;
}

bool beats(const ProblemView& problem, const std::vector<double>& x, double beat,
           StartBudget& budget) {
    if (!std::isfinite(beat)) {
        return true;
    }
    budget.charge(static_cast<size_t>(problem.ncol));
    return problem.objective(x) < beat - kStartCommitGain;
}

bool affine_equality_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                           StartBudget& budget) {
    const size_t cap = affine_effort_cap(budget);
    if (cap == 0) {
        return false;
    }
    const size_t cap_at = budget.effort() + cap;
    const auto stop = [&] { return budget.expired() || budget.effort() >= cap_at; };
    AffineBlock block;
    std::vector<double> point = x;
    if (!build_affine_block(problem, point, block, budget, stop)) {
        return false;
    }
    // cuOpt's `recompute_lhs` of the start it was given: what to beat.
    std::vector<double> activity(static_cast<size_t>(problem.nrow));
    AffineBest best{.violations = evaluate_rows(problem, x, activity, budget)};
    if (budget.expired()) {
        return false;
    }
    int stalls = 0;
    // The descent's column-length vectors, filled once.
    budget.charge(4 * static_cast<size_t>(problem.ncol));
    AffineDescent descent(problem, block, std::move(point));
    descent.refresh(budget);
    for (int iteration = 0; !stop(); ++iteration) {
        if (iteration != 0 && iteration % kAffineRefreshPeriod == 0) {
            descent.refresh(budget);
        }
        const double metric = descent.metric(budget);
        if (!std::isfinite(metric)) {
            break;
        }
        if (metric < best.metric) {
            best.metric = metric;
            if (best.offer(problem, descent.point(), activity, budget)) {
                break;
            }
        }
        if (metric < kAffineSolvedMetric) {
            break;
        }
        double improvement = -kAffineMinGain;
        if (descent.coordinate_move(improvement, budget)) {
            continue;
        }
        if (!descent.exchange_move(improvement, rng, budget, stop)) {
            descent.stall(++stalls, budget);
        }
    }
    // A deadline cut keeps the start as it came; the cap keeps the best.
    if (budget.expired() || best.point.empty()) {
        return false;
    }
    x = std::move(best.point);
    return true;
}

namespace {

// cuOpt's `tighten_lower_bound`: `limit`, rounded up for an integer column,
// as `col`'s lower bound, if it moves it by more than `commit` and stays
// within the upper.
bool tighten_lower(const ProblemView& problem, LaneDomains& d, HighsInt col, double limit,
                   double commit) {
    if (!std::isfinite(limit)) {
        return false;
    }
    if (is_integer(*problem.integrality, col)) {
        limit = std::ceil(limit - problem.feastol);
    }
    if (limit > d.upper[col] || limit <= d.lower[col] + commit) {
        return false;
    }
    d.lower[col] = limit;
    return true;
}

// cuOpt's `tighten_upper_bound`, its mirror.
bool tighten_upper(const ProblemView& problem, LaneDomains& d, HighsInt col, double limit,
                   double commit) {
    if (!std::isfinite(limit)) {
        return false;
    }
    if (is_integer(*problem.integrality, col)) {
        limit = std::floor(limit + problem.feastol);
    }
    if (limit < d.lower[col] || limit >= d.upper[col] - commit) {
        return false;
    }
    d.upper[col] = limit;
    return true;
}

// A row's minimum and maximum activity over the domains, each valid only if
// every term of it is finite.  One read of the row, where cuOpt's reads it
// for the finiteness test and again for each sum it takes: the same sums,
// since a term it skips adds nothing to them.
struct RowActivity {
    double min = 0.0;
    double max = 0.0;
    bool finite_min = true;
    bool finite_max = true;
};

RowActivity row_bounds_activity(const ProblemView& problem, const LaneDomains& d, HighsInt row) {
    Dot2 min_sum;
    Dot2 max_sum;
    RowActivity out;
    for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
        const double coeff = (*problem.ar_value)[p];
        if (coeff == 0.0) {
            continue;
        }
        const HighsInt col = (*problem.ar_index)[p];
        const double min_x = coeff > 0 ? d.lower[col] : d.upper[col];
        const double max_x = coeff > 0 ? d.upper[col] : d.lower[col];
        out.finite_min = out.finite_min && std::isfinite(min_x);
        out.finite_max = out.finite_max && std::isfinite(max_x);
        if (out.finite_min) {
            min_sum.add(coeff, min_x);
        }
        if (out.finite_max) {
            max_sum.add(coeff, max_x);
        }
    }
    out.min = min_sum.value();
    out.max = max_sum.value();
    return out;
}

// One column's deduction from one side of its row, cuOpt's loop body: from
// the upper side `side` and the minimum activity `activity` when `upper`,
// else from the lower side and the maximum.  The rest reads the column's
// bounds as they are now, so a bound the row has just moved makes it the
// looser one: cuOpt's reading, kept.
bool tighten_from_side(const ProblemView& problem, LaneDomains& d, HighsInt col, double coeff,
                       double side, double activity, bool upper, double commit) {
    // Whether the activity took the column at its lower bound.
    const bool at_lower = (coeff > 0) == upper;
    const double rest = activity - (coeff * (at_lower ? d.lower[col] : d.upper[col]));
    const double limit = (side - rest) / coeff;
    return at_lower ? tighten_upper(problem, d, col, limit, commit)
                    : tighten_lower(problem, d, col, limit, commit);
}

// One row of a propagation pass: whether it moved a bound, or nothing once
// the deadline has passed.
std::optional<bool> propagate_row(const ProblemView& problem, LaneDomains& d, HighsInt row,
                                  double commit, StartBudget& budget) {
    const double row_lb = (*problem.row_lower)[row];
    const double row_ub = (*problem.row_upper)[row];
    const bool has_lb = std::isfinite(row_lb);
    const bool has_ub = std::isfinite(row_ub);
    if (!has_lb && !has_ub) {
        return false;
    }
    const auto width = static_cast<size_t>(row_width(problem, row));
    const RowActivity activity = row_bounds_activity(problem, d, row);
    if (budget.charge(width)) {
        return std::nullopt;
    }
    const bool from_ub = activity.finite_min && has_ub;
    const bool from_lb = activity.finite_max && has_lb;
    if (!from_ub && !from_lb) {
        return false;
    }
    bool changed = false;
    for (HighsInt p = (*problem.ar_start)[row]; p < (*problem.ar_start)[row + 1]; ++p) {
        const double coeff = (*problem.ar_value)[p];
        if (coeff == 0.0) {
            continue;
        }
        const HighsInt col = (*problem.ar_index)[p];
        if (from_ub) {
            changed |=
                tighten_from_side(problem, d, col, coeff, row_ub, activity.min, true, commit);
        }
        if (from_lb) {
            changed |=
                tighten_from_side(problem, d, col, coeff, row_lb, activity.max, false, commit);
        }
    }
    if (budget.charge(width)) {
        return std::nullopt;
    }
    return changed;
}

}  // namespace

ProblemView with_domains(const ProblemView& problem, const LaneDomains& domains) {
    ProblemView lane = problem;
    lane.col_lower = &domains.lower;
    lane.col_upper = &domains.upper;
    return lane;
}

void bound_propagation(const ProblemView& problem, LaneDomains& domains, StartBudget& budget) {
    const double commit = kBoundPropCommitScale * problem.feastol;
    bool changed = true;
    bool cut = false;
    int pass = 0;
    for (; changed && !cut && pass < kBoundPropRounds; ++pass) {
        changed = false;
        for (HighsInt row = 0; row < problem.nrow; ++row) {
            const std::optional<bool> moved = propagate_row(problem, domains, row, commit, budget);
            if (!moved) {
                cut = true;
                break;
            }
            changed = changed || *moved;
        }
    }
    domains.passes = pass;
    domains.tightened = 0;
    for (HighsInt col = 0; col < problem.ncol; ++col) {
        const bool moved = domains.lower[col] != (*problem.col_lower)[col] ||
                           domains.upper[col] != (*problem.col_upper)[col];
        domains.tightened += moved ? 1 : 0;
    }
    budget.charge(static_cast<size_t>(problem.ncol));
}

FjPersona lane_persona(const RowStructure& structure, size_t nnz, size_t slot) {
    const FjPersona persona = kLanePersonas[lane_of(slot)];
    if (nnz > kPersonaNnzLimit) {
        return FjPersona::kSeeded;
    }
    const FjPersona covering =
        structure.lower_bound_rows > 0 ? FjPersona::kCovering : FjPersona::kSeeded;
    switch (persona) {
        case FjPersona::kSeeded:
            return FjPersona::kSeeded;
        case FjPersona::kCovering:
            return covering;
        case FjPersona::kExactK:
            return exact_k_persona(structure);
        case FjPersona::kPrecedence:
            return precedence_start_applies(structure) ? FjPersona::kPrecedence
                                                       : exact_k_persona(structure);
        case FjPersona::kAffine:
            return affine_start_applies(structure) ? FjPersona::kAffine : FjPersona::kSeeded;
        case FjPersona::kCompletion:
        case FjPersona::kCoveringCompletion:
        case FjPersona::kAmbiguousLock:
        case FjPersona::kOrdinalMidpoint:
        // The p-median start's own gates (cuOpt's) make it a no-op on a
        // model it does not recognise.
        case FjPersona::kPmedian:
        case FjPersona::kUnitCommitment:
            return persona;
    }
    return FjPersona::kSeeded;
}

bool continuous_objective_model(const ProblemView& problem) {
    // Integer arithmetic, as cuOpt's `10 c >= 9 n` and `10 n >= ncol`.
    int64_t objective_cols = 0;
    int64_t continuous = 0;
    for (HighsInt col = 0; col < problem.ncol; ++col) {
        if ((*problem.col_cost)[col] != 0.0) {
            ++objective_cols;
            continuous += (*problem.integrality)[col] == HighsVarType::kContinuous ? 1 : 0;
        }
    }
    return objective_cols > 0 && 10 * continuous >= 9 * objective_cols &&
           10 * objective_cols >= int64_t{problem.ncol};
}

FjMovePolicy lane_move_policy(size_t slot, bool extreme_hub, uint64_t base_seed) {
    const size_t lane = lane_of(slot);
    if (lane == 0) {
        return {};
    }
    // cuOpt's `pcgenerator_t(base_seed, lane)`: a stream per (seed, lane).
    Rng rng((base_seed << 4) | lane);
    const auto draw = [&](SampleRange r) {
        return r.lo + static_cast<size_t>(rng() % (r.hi - r.lo));
    };
    FjMovePolicy p{.tabu_min = kLaneTabuMin[lane % 8], .tabu_max = kLaneTabuMax[lane % 8]};
    p.violated_samples = draw(kLaneViolatedSamples);
    p.satisfied_samples = draw(kLaneSatisfiedSamples);
    p.nnz_samples = draw(kLaneNnzSamples);
    // cuOpt's `perturb_interval` (#382), before lanes 11 and 12 redraw.
    p.perturb_interval = draw(kLanePerturbInterval);
    // cuOpt's pair lift (#398), on every lane but 0, as every move policy.
    p.pair_lift = true;
    // cuOpt's `use_compound_repair` (#399).
    p.compound_repair = lane == 3 || lane == 5 || lane == 11;
    // cuOpt's tight-row exchange (#400), which no flag gates: on every lane
    // but 0, as the pair lift.
    p.tight_row_exchange = true;
    // cuOpt's climber holds every move to its start magnitude limit
    // (`apply_move`, #405), on every lane; here on every lane but 0.
    p.magnitude_limit = kStartMagnitudeLimit;
    const auto take_sizes = [&](const FjMovePolicy& fixed) {
        p.violated_samples = fixed.violated_samples;
        p.satisfied_samples = fixed.satisfied_samples;
        p.nnz_samples = fixed.nnz_samples;
    };
    if (lane == 7 || lane == 8) {
        take_sizes(kWideSampling);
    }
    if (lane == 12) {
        p.violated_samples = draw(kLane12ViolatedSamples);
        p.satisfied_samples = draw(kLane12SatisfiedSamples);
    }
    if (lane == 11) {
        p.violated_samples = draw(kLane11ViolatedSamples);
        p.satisfied_samples = draw(kLane11SatisfiedSamples);
    }
    const bool hub_lane = lane == 9 && extreme_hub;
    if (hub_lane) {
        take_sizes(kHubSampling);
    }
    // cuOpt's `lane == 5 || lane == 6 || (lane == 9 && extreme_hub)`, with
    // lane 6 forced off.
    p.degree_balance = lane == 5 || hub_lane;
    // cuOpt's kicks: `kLaneKickInterval`, directed on lanes 2, 8, 11 and 12
    // and lane 9 of an extreme hub (lane 7's is forced off).
    p.kick_interval = kLaneKickInterval[lane];
    p.kick_vars = kKickVarsBase + (lane % 3);
    p.directed_kick = lane == 2 || lane == 8 || lane == 11 || lane == 12 || hub_lane;
    p.restore_window = kLaneRestoreWindow[lane % 8];
    p.restore_degrade = kLaneRestoreDegrade[lane % 8];
    return p;
}

bool extreme_hub_model(const ProblemView& problem) {
    if (problem.ncol == 0) {
        return false;
    }
    std::vector<HighsInt> degree(static_cast<size_t>(problem.ncol), 0);
    const std::vector<HighsInt>& index = *problem.ar_index;
    for (size_t k = 0; k < problem.nnz; ++k) {
        ++degree[static_cast<size_t>(index[k])];
    }
    const auto max_degree = static_cast<double>(std::ranges::max(degree));
    const double mean_degree = static_cast<double>(problem.nnz) / static_cast<double>(problem.ncol);
    return max_degree > kHubDegreeFloor && max_degree > kHubDegreePerMean * mean_degree;
}

bool apply_lane_start(size_t slot, FjPersona persona, const ProblemView& problem,
                      const RowStructure& structure, uint32_t seed, std::vector<double>& start,
                      StartBudget& budget, LaneDomains* domains, FjNetworkBasis* basis) {
    if (!start.empty()) {
        if (!lane_ignores_point(slot)) {
            return false;
        }
        start.clear();
    }
    const bool network = lane_runs_network(slot) && problem.nnz <= kPersonaNnzLimit &&
                         network_start_applies(structure);
    return apply_persona(persona, network, problem, structure, seed, start, budget, domains, basis,
                         lane_substitutes(slot));
}

bool lp_rounded_start(const ProblemView& problem, std::span<const double> lp_x, Rng& rng,
                      std::vector<double>& out) {
    const auto ncol = static_cast<size_t>(problem.ncol);
    out.resize(ncol);
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    for (HighsInt col = 0; col < problem.ncol; ++col) {
        const double lower = (*problem.col_lower)[col];
        const double upper = (*problem.col_upper)[col];
        // Not `std::clamp`: a column with no integral value inside its
        // bounds has them crossed once rounded inward, which `std::clamp`
        // does not allow; this form lands on `lower` and fails below.
        // The LP value is tested before the clamp, which would map a NaN
        // onto `upper` (`std::min` keeps its first argument when the
        // comparison is false) and so hide it.
        if (!std::isfinite(lp_x[col])) {
            return false;
        }
        double value = std::max(lower, std::min(upper, lp_x[col]));
        if (is_integer(*problem.integrality, col)) {
            const double fraction = value - std::floor(value);
            value = coin(rng) < fraction ? std::ceil(value) : std::floor(value);
            if (value < lower || value > upper) {
                return false;
            }
        }
        out[col] = value;
    }
    return true;
}

namespace {

// The point `FjWorker` would start from: the resolved one clamped into the
// bounds, a column it has no finite value for (or every column, for an
// empty start) at its bound start.
void fill_start(const ProblemView& problem, std::vector<double>& start, StartBudget& budget) {
    start.resize(static_cast<size_t>(problem.ncol), kHighsInf);
    for (HighsInt col = 0; col < problem.ncol; ++col) {
        const double lower = (*problem.col_lower)[col];
        const double upper = (*problem.col_upper)[col];
        start[col] = fj_clamped_start(lower, upper, start[col]);
    }
    budget.charge(static_cast<size_t>(problem.ncol));
}

// `persona`'s steps up to bound propagation (#386) and the network start
// (#383), in cuOpt's `apply_lane_diversification` order for each lane; the
// rest run after them, in `apply_persona`.
void apply_construction_steps(FjPersona persona, const ProblemView& problem,
                              const RowStructure& structure, uint32_t seed,
                              std::vector<double>& start, StartBudget& budget) {
    fill_start(problem, start, budget);
    switch (persona) {
        // The affine, p-median and unit-commitment starts run after the
        // switch.
        case FjPersona::kSeeded:
        case FjPersona::kAffine:
        case FjPersona::kPmedian:
        case FjPersona::kUnitCommitment:
            break;
        case FjPersona::kCovering:
            greedy_covering_start(problem, start, budget);
            break;
        case FjPersona::kExactK:
            exact_k_start(problem, structure.exact_k, start, budget);
            greedy_covering_start(problem, start, budget);
            break;
        case FjPersona::kPrecedence: {
            // cuOpt builds lane 8's exact-k and covering starts with the
            // portfolio, and its precedence start on the lane's own worker,
            // after them.
            const FjPersona construction = exact_k_persona(structure);
            if (construction == FjPersona::kExactK) {
                exact_k_start(problem, structure.exact_k, start, budget);
            }
            if (construction != FjPersona::kSeeded) {
                greedy_covering_start(problem, start, budget);
            }
            precedence_completion_start(problem, structure, start, budget);
            break;
        }
        case FjPersona::kCompletion:
            structural_completion_start(problem, structure, start, budget);
            break;
        case FjPersona::kCoveringCompletion:
            greedy_covering_start(problem, start, budget);
            structural_completion_start(problem, structure, start, budget);
            greedy_covering_start(problem, start, budget);
            break;
        case FjPersona::kAmbiguousLock: {
            // As in cuOpt, the completion's lock-weighted step then resets
            // every column the coins set, from the same bounds; only what
            // the covering step moved on a column with an infinite bound
            // survives, so on a bounded model lane 12 starts as lane 1
            // does.  Kept as written.
            Rng rng = ambiguous_lock_rng(seed);
            ambiguous_lock_start(problem, rng, start, budget);
            greedy_covering_start(problem, start, budget);
            structural_completion_start(problem, structure, start, budget);
            break;
        }
        case FjPersona::kOrdinalMidpoint:
            structural_completion_start(problem, structure, start, budget);
            ordinal_midpoint_start(problem, structure.exact_k, start, budget);
            break;
    }
}

// `[lower, upper]` cut to `[-limit, limit]`, or nothing when that is empty.
std::optional<std::pair<double, double>> cut_domain(double lower, double upper, double limit) {
    const double lo = std::max(lower, -limit);
    const double hi = std::min(upper, limit);
    if (lo > hi) {
        return std::nullopt;
    }
    return std::pair{lo, hi};
}

// cuOpt's `cap_integer_domains`: whether an integer column of `problem` has
// a domain `cut_domain` narrows to `kIntegerDomainLimit`; if so, `capped`
// holds the model's bounds with every such domain narrowed.  One read of
// the columns, two more when one is.
bool cap_integer_domains(const ProblemView& problem, LaneDomains& capped, StartBudget& budget) {
    // An integer column's cut domain, when the cut narrows it.
    const auto narrowed = [&](HighsInt col) -> std::optional<std::pair<double, double>> {
        if (!is_integer(*problem.integrality, col)) {
            return std::nullopt;
        }
        const double lower = (*problem.col_lower)[col];
        const double upper = (*problem.col_upper)[col];
        const auto cut = cut_domain(lower, upper, kIntegerDomainLimit);
        if (!cut || (cut->first == lower && cut->second == upper)) {
            return std::nullopt;
        }
        return cut;
    };
    const auto ncol = static_cast<size_t>(problem.ncol);
    budget.charge(ncol);
    HighsInt first = 0;
    while (first < problem.ncol && !narrowed(first)) {
        ++first;
    }
    if (first == problem.ncol) {
        return false;
    }
    capped.lower = *problem.col_lower;
    capped.upper = *problem.col_upper;
    for (HighsInt col = first; col < problem.ncol; ++col) {
        if (const auto cut = narrowed(col)) {
            capped.lower[col] = cut->first;
            capped.upper[col] = cut->second;
        }
    }
    budget.charge(2 * ncol);
    return true;
}

// cuOpt's `clamp_start_magnitude`: every column of the full point `x` into
// its domain in `problem` cut to `kStartMagnitudeLimit`, unless that is
// empty.
// empty.  Whether it moved a column.
bool clamp_start_magnitude(const ProblemView& problem, std::vector<double>& x,
                           StartBudget& budget) {
    bool moved = false;
    for (HighsInt col = 0; col < problem.ncol; ++col) {
        const auto cut =
            cut_domain((*problem.col_lower)[col], (*problem.col_upper)[col], kStartMagnitudeLimit);
        if (cut) {
            const double value = std::clamp(x[col], cut->first, cut->second);
            moved = moved || value != x[col];
            x[col] = value;
        }
    }
    budget.charge(static_cast<size_t>(problem.ncol));
    return moved;
}

// Whether the affine start's point sets cuOpt's `feasible_found`: no
// violated row and every column within its domain.  An expired budget's
// count is partial, so it proves nothing.
bool affine_feasible(const ProblemView& problem, const std::vector<double>& x,
                     StartBudget& budget) {
    return count_violated_rows(problem, x, budget) == 0 && !budget.expired() &&
           within_domains(problem, x, budget);
}

// What `apply_persona`'s steps did: `feasible` as it returns it, and
// whether the affine start kept a point, unchecked unless the caller asked.
struct PersonaSteps {
    bool feasible = false;
    bool affine_kept = false;
};

// `apply_persona`'s steps once the model's domains are capped (`base`).
PersonaSteps apply_persona_steps(FjPersona persona, bool network, const ProblemView& base,
                                 const RowStructure& structure, uint32_t seed,
                                 std::vector<double>& start, StartBudget& budget,
                                 LaneDomains* domains, FjNetworkBasis* basis, bool check_feasible) {
    // A propagating lane builds its start even when seeded, to clamp it.
    if (persona != FjPersona::kSeeded || domains != nullptr) {
        apply_construction_steps(persona, base, structure, seed, start, budget);
    }
    // cuOpt's lane worker, after the portfolio's starts and lane 8's
    // precedence start: bound propagation, the start clamped into the
    // domains, then the network and affine starts on them (lane 11's affine
    // start is on the model's: an odd lane never propagates).
    std::optional<ProblemView> lane;
    if (domains != nullptr) {
        bound_propagation(base, *domains, budget);
        for (HighsInt col = 0; col < base.ncol; ++col) {
            start[col] = std::clamp(start[col], domains->lower[col], domains->upper[col]);
        }
        budget.charge(static_cast<size_t>(base.ncol));
        lane = with_domains(base, *domains);
    }
    const ProblemView& searched = lane ? *lane : base;
    // cuOpt's lane 6 runs its unit-commitment start, then lane 5 its
    // p-median start, before the network start; a start after a kept point
    // has to beat it (`try_commit_start`).
    double kept = kHighsInf;
    if (persona == FjPersona::kUnitCommitment &&
        unit_commitment_start(searched, start, budget,
                              domains != nullptr ? &domains->unit_commitment : nullptr)) {
        budget.charge(static_cast<size_t>(searched.ncol));
        kept = searched.objective(start);
    }
    if (persona == FjPersona::kPmedian) {
        Rng rng = pmedian_rng(seed);
        if (pmedian_start(searched, rng, start, budget, kept)) {
            budget.charge(static_cast<size_t>(searched.ncol));
            kept = searched.objective(start);
        }
    }
    // The network start ignores the start it is given, so a seeded lane's
    // is left as it came unless the network start keeps its point (lane 8,
    // whose precedence start runs first, skips it).
    bool kept_tree = false;
    if (network) {
        Rng rng = network_rng(seed);
        kept_tree = fixed_charge_network_start(searched, rng, start, budget, basis, kept);
    }
    // cuOpt's lanes 2, 4 and 11 run the affine start last; a kept point sets
    // cuOpt's `feasible_found`, which the affine start returns on.
    if (kept_tree || kept != kHighsInf) {
        return {.feasible = true};
    }
    if (persona == FjPersona::kAffine ||
        (persona == FjPersona::kCoveringCompletion && affine_start_applies(structure))) {
        Rng rng = affine_rng(seed);
        // The affine start sets `feasible_found` only on a point with no
        // violated row within the domains, which a kept result need not be.
        // Only a caller that reads it pays for the check here.
        const bool affine_kept = affine_equality_start(searched, rng, start, budget);
        return {
            .feasible = affine_kept && check_feasible && affine_feasible(searched, start, budget),
            .affine_kept = affine_kept};
    }
    return {};
}

}  // namespace

bool apply_persona(FjPersona persona, bool network, const ProblemView& problem,
                   const RowStructure& structure, uint32_t seed, std::vector<double>& start,
                   StartBudget& budget, LaneDomains* domains, FjNetworkBasis* basis,
                   bool check_feasible) {
    if (domains != nullptr) {
        *domains = LaneDomains{.lower = *problem.col_lower, .upper = *problem.col_upper};
    }
    // The zero charge polls the deadline before anything is touched.
    if ((persona == FjPersona::kSeeded && !network && domains == nullptr) || budget.charge(0)) {
        return false;
    }
    // cuOpt caps the domains ahead of everything that reads one: bound
    // propagation, the starts, and a propagating lane's search.
    LaneDomains capped;
    const bool cap = cap_integer_domains(problem, capped, budget);
    if (cap && domains != nullptr) {
        domains->lower = capped.lower;
        domains->upper = capped.upper;
    }
    const ProblemView base = cap ? with_domains(problem, capped) : problem;
    const PersonaSteps steps = apply_persona_steps(persona, network, base, structure, seed, start,
                                                   budget, domains, basis, check_feasible);
    // A seeded lane whose network start kept nothing has no start to clamp.
    // A feasible start is not clamped: cuOpt reports a kept point
    // (`try_commit_start`, the affine start's own report) before its clamp,
    // and nothing here offers it first, so the clamp could cut the only copy
    // of a feasible point.  A kept affine point nobody checked is checked
    // only when the clamp would move it.
    if (steps.feasible || start.size() != static_cast<size_t>(problem.ncol)) {
        return steps.feasible;
    }
    const ProblemView searched = domains != nullptr ? with_domains(base, *domains) : base;
    if (!steps.affine_kept) {
        clamp_start_magnitude(searched, start, budget);
        return false;
    }
    std::vector<double> clamped = start;
    if (clamp_start_magnitude(searched, clamped, budget) &&
        !affine_feasible(searched, start, budget)) {
        start = std::move(clamped);
    }
    return false;
}

// The lanes that substitute and what their child re-runs: lane 4 the network
// and affine starts, lane 8 the precedence start, lane 12 the network start.
// None pivots, so the child keeps no tree.
static_assert(kLanePersonas[4] == FjPersona::kAffine &&
              kLanePersonas[8] == FjPersona::kPrecedence &&
              kLanePersonas[12] == FjPersona::kAmbiguousLock && lane_runs_network(4) &&
              !lane_runs_network(8) && lane_runs_network(12) && !lane_pivots(4) &&
              !lane_pivots(8) && !lane_pivots(12));

void apply_reduced_lane_start(size_t slot, const ProblemView& reduced, uint32_t seed,
                              std::vector<double>& start, StartBudget& budget,
                              LaneDomains& domains) {
    const size_t lane = lane_of(slot);
    // The structure pass, one unit per nonzero, within `kPersonaNnzLimit` as
    // `fj::run`'s, unless the start budget's last poll saw the deadline pass
    // (`fj::run` polls the clock itself; the pass is bounded either way).
    const bool structured = reduced.nnz <= kPersonaNnzLimit && !budget.expired();
    RowStructure structure;
    if (structured) {
        structure = detect_structure(reduced);
        budget.charge(reduced.nnz);
    }
    // cuOpt's `use_precedence_start`, ahead of bound propagation.
    if (structured && kLanePersonas[lane] == FjPersona::kPrecedence &&
        precedence_start_applies(structure)) {
        // A projected start is already a clamped point of `reduced`.
        if (start.empty()) {
            fill_start(reduced, start, budget);
        }
        precedence_completion_start(reduced, structure, start, budget);
    }
    // Then bound propagation, the network start and the affine start, each
    // gated on the reduced model as the lane's own are on the slot's.
    const FjPersona persona = kLanePersonas[lane] == FjPersona::kAffine
                                  ? lane_persona(structure, reduced.nnz, slot)
                                  : FjPersona::kSeeded;
    const bool network = structured && lane_runs_network(slot) && network_start_applies(structure);
    apply_persona(persona, network, reduced, structure, seed, start, budget, &domains);
}
