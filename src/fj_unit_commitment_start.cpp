// cuOpt's unit-commitment start (#397; `cpu/starts/affine.cpp`
// `apply_unit_commitment_start`): prove from the matrix that the model is a
// unit-commitment schedule (mode groups over binary commitments, production
// columns bounded by them, `kUnitCommitmentHorizon` per-period balance rows,
// reserve rows, startup/shutdown pairs and multi-period duration rows),
// dispatch each period in merit order against a candidate commitment set,
// sweep the committed capacity, flip units, and keep the best point that
// passes a full audit.  Anything unrecognised declines the whole start.
// Deviations, for reproducibility or to read this model:
// - It stops at `unit_commitment_effort_cap`, polled where cuOpt reads its
//   `min(0.75 s, 0.15 x the lane's time left)` clock (every
//   `kUnitCommitmentCheckPeriod` rows or columns of each recognition pass,
//   each product of the merit order, each sweep step and each flip).  As
//   cuOpt's clock does, a cap reached in the search keeps the best point
//   found; one reached in the recognition, or the deadline, keeps nothing.
// - The unit order is a stable sort, where cuOpt's `std::sort` leaves ties
//   to its library; sums are plain where cuOpt's are compensated.
// - Binaries are counted on the view's bounds (integer, exactly [0, 1]), as
//   cuOpt counts them on its climber's after bound propagation; lane 6
//   propagates, so these are the lane's domains.
// - A point the audit passes at `kUnitCommitmentTolerance` is kept only if
//   it is also within the view's bounds and violates no row to `feastol`
//   (`within_domains`, `count_violated_rows`), where cuOpt's re-check reads
//   its climber's own tolerances.  cuOpt publishes each better point as it
//   finds it; this keeps the best and returns it once the search ends.
// - It never runs above `kPersonaNnzLimit`, where lane 6 is seeded with no
//   persona; cuOpt's `start_nnz_limit` does not gate this start and runs it
//   on unpropagated bounds there.

#include "fj_personas.h"
#include "heuristic_common.h"
#include "heuristic_context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// An aggregate commitment column over mutually exclusive mode columns; a
// single mode may be the aggregate itself.
struct ModeGroup {
    HighsInt aggregate = -1;
    HighsInt unit = -1;
    HighsInt period = -1;
    std::vector<HighsInt> modes;
};

// A production column, the mode column bounding it from both sides, and
// its period once the balance rows are read.
struct Production {
    HighsInt var = -1;
    HighsInt mode = -1;
    HighsInt period = -1;
    double lower_limit = 0.0;
    double upper_limit = -1.0;
    double merit = 0.0;
    bool has_lower = false;
};

struct Period {
    HighsInt row = -1;
    std::vector<HighsInt> products;
    std::vector<HighsInt> groups;
    std::vector<HighsInt> reserves;
    std::vector<HighsInt> objective_vars;
};

// A startup/shutdown pair: the positive and negative part of a commitment
// difference in an equality row.
struct Transition {
    HighsInt row = -1;
    HighsInt positive = -1;
    HighsInt negative = -1;
    double scale = 0.0;
};

// One row's support as the coupling pass reads it.
struct RowShape {
    HighsInt first_commitment = -1;
    HighsInt n_commitment = 0;
    HighsInt n_other = 0;
    HighsInt n_pinned = 0;
    HighsInt positive = -1;
    HighsInt negative = -1;
    double positive_coef = 0.0;
    double negative_coef = 0.0;
    HighsInt period = -1;
    HighsInt n_production = 0;
    bool only_slack_besides_commitment = true;
    bool reserve_shape = true;
};

class UnitCommitmentStart {
public:
    UnitCommitmentStart(const ProblemView& problem, StartBudget& budget, size_t cap)
        : p_(problem),
          budget_(budget),
          origin_(budget.effort()),
          cap_(cap),
          lower_(*problem.col_lower),
          upper_(*problem.col_upper),
          row_lower_(*problem.row_lower),
          row_upper_(*problem.row_upper),
          cost_(*problem.col_cost),
          ar_start_(*problem.ar_start),
          ar_index_(*problem.ar_index),
          ar_value_(*problem.ar_value),
          csc_(*problem.csc),
          n_(static_cast<size_t>(problem.ncol)) {}

    // The recognition; false declines the start, with the step that ended
    // it and how in `report`.
    bool recognise(UnitCommitmentReport& report) {
        using Step = UnitCommitmentStep;
        using Pass = bool (UnitCommitmentStart::*)();
        constexpr std::array<std::pair<Step, Pass>, 6> kPasses{{
            {Step::kColumns, &UnitCommitmentStart::classify_columns},
            {Step::kGroups, &UnitCommitmentStart::find_groups},
            {Step::kProducts, &UnitCommitmentStart::find_products},
            {Step::kPeriods, &UnitCommitmentStart::find_periods},
            {Step::kCouplings, &UnitCommitmentStart::find_couplings},
            {Step::kOrder, &UnitCommitmentStart::order_units},
        }};
        for (const auto& [step, pass] : kPasses) {
            report.step = step;
            if (!(this->*pass)()) {
                report.outcome = stop_outcome(UnitCommitmentOutcome::kDeclined);
                return false;
            }
        }
        return true;
    }

    // The commitment search; true when a point passed the audit, now in `x`.
    bool search(std::vector<double>& x, UnitCommitmentReport& report) {
        report.step = UnitCommitmentStep::kSearch;
        sweep_capacity();
        flip_units();
        if (budget_.expired()) {
            report.outcome = UnitCommitmentOutcome::kDeadline;
            return false;
        }
        if (!found_) {
            report.outcome = stop_outcome(UnitCommitmentOutcome::kNoPoint);
            return false;
        }
        report.outcome = UnitCommitmentOutcome::kKept;
        report.objective = best_objective_;
        x = std::move(best_x_);
        return true;
    }

private:
    // True once the deadline or the cap is reached, which every caller
    // obeys by stopping; `halted_` remembers that one did.
    [[nodiscard]] bool stopped() {
        halted_ = halted_ || budget_.expired() || budget_.effort() - origin_ >= cap_;
        return halted_;
    }
    // How a step that gave up ended: on the deadline or the cap when a poll
    // stopped it, else `otherwise`, even if the cap was crossed after its
    // last poll (#402).
    [[nodiscard]] UnitCommitmentOutcome stop_outcome(UnitCommitmentOutcome otherwise) const {
        if (!halted_) {
            return otherwise;
        }
        return budget_.expired() ? UnitCommitmentOutcome::kDeadline : UnitCommitmentOutcome::kCap;
    }
    // The cap and deadline poll every `kUnitCommitmentCheckPeriod` items.
    [[nodiscard]] bool poll_stopped(size_t i) {
        return i % kUnitCommitmentCheckPeriod == 0 && stopped();
    }
    [[nodiscard]] bool is_continuous(HighsInt v) const { return !is_integer(*p_.integrality, v); }
    [[nodiscard]] bool is_binary(HighsInt v) const {
        return is_integer(*p_.integrality, v) && lower_[v] == 0.0 && upper_[v] == 1.0;
    }
    [[nodiscard]] bool is_pinned_integer(HighsInt v) const {
        return is_integer(*p_.integrality, v) && lower_[v] == upper_[v];
    }
    [[nodiscard]] HighsInt width(HighsInt r) const { return ar_start_[r + 1] - ar_start_[r]; }
    void charge_row(HighsInt r) { budget_.charge(static_cast<size_t>(width(r)) + 1); }
    double activity(HighsInt r) {
        charge_row(r);
        double sum = 0.0;
        for (HighsInt q = ar_start_[r]; q < ar_start_[r + 1]; ++q) {
            sum += ar_value_[q] * x_[ar_index_[q]];
        }
        return sum;
    }

    bool classify_columns();
    bool find_groups();
    void read_group_row(HighsInt r);
    bool find_products();
    bool read_capacity_row(HighsInt r);
    bool find_periods();
    bool read_balance_row(HighsInt r);
    bool find_couplings();
    [[nodiscard]] RowShape read_shape(HighsInt r) const;
    void classify_row(HighsInt r);
    bool order_units();
    [[nodiscard]] double epigraph_merit(const Production& prod) const;
    double dispatch(HighsInt t);
    void swap_modes(HighsInt t, double& current);
    void commit_groups(const std::vector<uint8_t>& on);
    void set_transitions();
    void raise_slacks();
    double audit_and_keep();
    double evaluate(const std::vector<uint8_t>& on);
    void sweep_capacity();
    void flip_units();

    const ProblemView& p_;
    StartBudget& budget_;
    size_t origin_;
    size_t cap_;
    bool halted_ = false;
    const std::vector<double>& lower_;
    const std::vector<double>& upper_;
    const std::vector<double>& row_lower_;
    const std::vector<double>& row_upper_;
    const std::vector<double>& cost_;
    const std::vector<HighsInt>& ar_start_;
    const std::vector<HighsInt>& ar_index_;
    const std::vector<double>& ar_value_;
    const CscMatrix& csc_;
    size_t n_;

    std::vector<double> base_;
    std::vector<double> x_;
    std::vector<uint8_t> is_commitment_;
    std::vector<uint8_t> is_repair_slack_;
    std::vector<ModeGroup> groups_;
    std::vector<HighsInt> group_of_;
    std::vector<Production> capacity_;
    std::vector<Production> products_;
    std::vector<HighsInt> product_of_;
    std::vector<double> mode_minimum_;
    std::vector<Period> periods_;
    std::vector<HighsInt> parent_;
    std::vector<Transition> transitions_;
    std::vector<std::pair<HighsInt, HighsInt>> aliases_;
    std::vector<HighsInt> repair_slacks_;
    HighsInt duration_rows_ = 0;
    HighsInt n_units_ = 0;
    std::vector<double> unit_capacity_;
    std::vector<HighsInt> order_;
    std::vector<std::vector<HighsInt>> dispatch_order_;

    double best_objective_ = kInf;
    bool found_ = false;
    std::vector<double> best_x_;
    std::vector<uint8_t> best_on_;
    double best_score_ = kInf;

    HighsInt find_root(HighsInt v) {
        while (v != parent_[v]) {
            parent_[v] = parent_[parent_[v]];
            v = parent_[v];
        }
        return v;
    }
    void unite(HighsInt a, HighsInt b) { parent_[find_root(a)] = find_root(b); }
};

// A repair slack absorbs a shortfall at a known price: non-negative,
// penalised in the objective, and entering every one of its rows with a
// positive coefficient on a row that can only be pushed upwards.
bool UnitCommitmentStart::classify_columns() {
    base_.assign(n_, 0.0);
    x_.assign(n_, 0.0);
    is_commitment_.assign(n_, 0);
    is_repair_slack_.assign(n_, 0);
    for (HighsInt v = 0; v < p_.ncol; ++v) {
        if (poll_stopped(static_cast<size_t>(v))) {
            return false;
        }
        const HighsInt b = csc_.col_start[v];
        const HighsInt e = csc_.col_start[v + 1];
        budget_.charge(static_cast<size_t>(e - b) + 1);
        base_[v] = std::clamp(0.0, lower_[v], upper_[v]);
        is_commitment_[v] = is_binary(v) ? 1 : 0;
        bool slack = is_continuous(v) && cost_[v] > 0 && lower_[v] == 0.0 && b < e;
        for (HighsInt q = b; slack && q < e; ++q) {
            const HighsInt r = csc_.col_row[q];
            slack = csc_.col_val[q] > 0 &&
                    (!std::isfinite(row_upper_[r]) || row_lower_[r] == row_upper_[r]);
        }
        is_repair_slack_[v] = slack ? 1 : 0;
    }
    return true;
}

// A zero-rhs equality holding one negative coefficient and k positive ones
// of equal magnitude, all binary, defines an aggregate commitment over k
// mutually exclusive modes; with k == 1 it is a plain alias.
bool UnitCommitmentStart::find_groups() {
    group_of_.assign(n_, -1);
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        if (poll_stopped(static_cast<size_t>(r))) {
            return false;
        }
        charge_row(r);
        if (row_lower_[r] == 0.0 && row_upper_[r] == 0.0) {
            read_group_row(r);
        }
    }
    // Checked before the production rows add their single-mode groups.
    return groups_.size() >= kUnitCommitmentMinGroups;
}

void UnitCommitmentStart::read_group_row(HighsInt r) {
    HighsInt aggregate = -1;
    double scale = 0.0;
    std::vector<HighsInt> modes;
    for (HighsInt q = ar_start_[r]; q < ar_start_[r + 1]; ++q) {
        const HighsInt v = ar_index_[q];
        const double coef = ar_value_[q];
        if (coef < 0 && aggregate < 0) {
            aggregate = v;
            scale = -coef;
        } else if (coef > 0 && is_binary(v)) {
            modes.push_back(v);
        } else {
            return;
        }
    }
    if (aggregate < 0 || modes.empty() || group_of_[aggregate] >= 0) {
        return;
    }
    for (HighsInt q = ar_start_[r]; q < ar_start_[r + 1]; ++q) {
        if (std::abs(std::abs(ar_value_[q]) - scale) > kUnitCommitmentTolerance ||
            group_of_[ar_index_[q]] >= 0) {
            return;
        }
    }
    const auto g = static_cast<HighsInt>(groups_.size());
    group_of_[aggregate] = g;
    is_commitment_[aggregate] = 1;
    for (const HighsInt v : modes) {
        group_of_[v] = g;
    }
    groups_.push_back({.aggregate = aggregate, .modes = std::move(modes)});
}

// A two-term zero-rhs row `a*production + b*commitment` with a < 0 < b
// bounds production by the commitment: the `<=` form from below, the `>=`
// form from above.  Both must be present for the column to be a product.
bool UnitCommitmentStart::find_products() {
    capacity_.assign(n_, Production{});
    product_of_.assign(n_, -1);
    mode_minimum_.assign(n_, 0.0);
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        if (poll_stopped(static_cast<size_t>(r))) {
            return false;
        }
        charge_row(r);
        if (width(r) == 2 && !read_capacity_row(r)) {
            return false;
        }
    }
    for (HighsInt v = 0; v < p_.ncol; ++v) {
        if (poll_stopped(static_cast<size_t>(v))) {
            return false;
        }
        budget_.charge(1);
        const Production& cap = capacity_[v];
        if (!cap.has_lower || cap.upper_limit < cap.lower_limit) {
            continue;
        }
        // A product whose controller is in no mode group is a single-mode
        // unit of its own.
        if (group_of_[cap.mode] < 0) {
            group_of_[cap.mode] = static_cast<HighsInt>(groups_.size());
            groups_.push_back({.aggregate = cap.mode, .modes = {cap.mode}});
        }
        capacity_[v].merit = cost_[v];
        mode_minimum_[cap.mode] = cap.lower_limit;
        product_of_[v] = static_cast<HighsInt>(products_.size());
        products_.push_back(capacity_[v]);
    }
    return products_.size() >= kUnitCommitmentMinProducts;
}

// False when two binaries control one production column, a structure this
// start does not model.
bool UnitCommitmentStart::read_capacity_row(HighsInt r) {
    HighsInt production = -1;
    HighsInt commitment = -1;
    double production_coef = 0.0;
    double commitment_coef = 0.0;
    for (HighsInt q = ar_start_[r]; q < ar_start_[r + 1]; ++q) {
        const HighsInt v = ar_index_[q];
        if (is_commitment_[v] != 0) {
            commitment = v;
            commitment_coef = ar_value_[q];
        } else if (is_continuous(v)) {
            production = v;
            production_coef = ar_value_[q];
        }
    }
    if (production < 0 || commitment < 0 || production_coef >= 0 || commitment_coef <= 0) {
        return true;
    }
    Production& cap = capacity_[production];
    if (cap.mode >= 0 && cap.mode != commitment) {
        return false;
    }
    cap.var = production;
    cap.mode = commitment;
    const double limit = commitment_coef / -production_coef;
    if (!std::isfinite(row_lower_[r]) && row_upper_[r] == 0.0) {
        cap.lower_limit = limit;
        cap.has_lower = true;
    }
    if (!std::isfinite(row_upper_[r]) && row_lower_[r] == 0.0) {
        cap.upper_limit = limit;
    }
    return true;
}

// The per-period demand rows carry every product at exactly +1; reserve
// rows carry them at -1 and fail the sign test.  The objective-sign test
// keeps out inequality rows that merely sum production.
bool UnitCommitmentStart::find_periods() {
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        if (poll_stopped(static_cast<size_t>(r))) {
            return false;
        }
        charge_row(r);
        if (std::isfinite(row_upper_[r]) && !read_balance_row(r)) {
            return false;
        }
    }
    if (periods_.size() != kUnitCommitmentHorizon) {
        return false;
    }
    for (const Production& prod : products_) {
        if (prod.period < 0) {
            return false;
        }
    }
    for (HighsInt g = 0; std::cmp_less(g, groups_.size()); ++g) {
        if (groups_[g].period >= 0) {
            periods_[groups_[g].period].groups.push_back(g);
        }
    }
    for (Period& period : periods_) {
        for (const HighsInt g : period.groups) {
            period.objective_vars.push_back(groups_[g].aggregate);
            period.objective_vars.insert(period.objective_vars.end(), groups_[g].modes.begin(),
                                         groups_[g].modes.end());
        }
    }
    return true;
}

// False when a product or a unit-period group would straddle two periods:
// the recognition is then wrong about this model.
bool UnitCommitmentStart::read_balance_row(HighsInt r) {
    std::vector<HighsInt> entries;
    bool valid = true;
    for (HighsInt q = ar_start_[r]; q < ar_start_[r + 1]; ++q) {
        const HighsInt k = product_of_[ar_index_[q]];
        if (k < 0) {
            continue;
        }
        entries.push_back(k);
        valid = valid && ar_value_[q] == 1.0 &&
                (row_lower_[r] == row_upper_[r] || cost_[ar_index_[q]] < 0);
    }
    if (!valid || entries.size() < 2) {
        return true;
    }
    const auto t = static_cast<HighsInt>(periods_.size());
    for (const HighsInt k : entries) {
        if (products_[k].period >= 0) {
            return false;
        }
        products_[k].period = t;
        ModeGroup& g = groups_[group_of_[products_[k].mode]];
        if (g.period >= 0 && g.period != t) {
            return false;
        }
        g.period = t;
    }
    periods_.push_back({.row = r, .products = std::move(entries)});
    return true;
}

// Units are the connected components of the commitments under rows of
// commitments (and repair slacks) alone; one carrying such a row of three
// or more commitments has a multi-period duration coupling.  The same pass
// reads the startup/shutdown pairs, aliases and reserve rows.
bool UnitCommitmentStart::find_couplings() {
    parent_.resize(n_);
    std::ranges::iota(parent_, 0);
    for (const ModeGroup& g : groups_) {
        for (const HighsInt v : g.modes) {
            unite(v, g.aggregate);
        }
    }
    for (HighsInt v = 0; v < p_.ncol; ++v) {
        if (is_repair_slack_[v] != 0) {
            repair_slacks_.push_back(v);
        }
    }
    budget_.charge(n_);
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        if (poll_stopped(static_cast<size_t>(r))) {
            return false;
        }
        charge_row(r);
        classify_row(r);
    }
    std::vector<HighsInt> unit_of(n_, -1);
    for (ModeGroup& g : groups_) {
        const HighsInt root = find_root(g.aggregate);
        if (unit_of[root] < 0) {
            unit_of[root] = n_units_++;
        }
        g.unit = unit_of[root];
    }
    if (duration_rows_ == 0 || transitions_.empty()) {
        return false;
    }
    return std::ranges::all_of(periods_, [](const Period& per) { return !per.reserves.empty(); });
}

RowShape UnitCommitmentStart::read_shape(HighsInt r) const {
    RowShape s;
    for (HighsInt q = ar_start_[r]; q < ar_start_[r + 1]; ++q) {
        const HighsInt v = ar_index_[q];
        const double coef = ar_value_[q];
        if (is_commitment_[v] != 0) {
            if (s.first_commitment < 0) {
                s.first_commitment = v;
            }
            ++s.n_commitment;
        } else {
            s.only_slack_besides_commitment =
                s.only_slack_besides_commitment && is_repair_slack_[v] != 0;
            if (is_pinned_integer(v)) {
                ++s.n_pinned;
            } else {
                ++s.n_other;
                if (!is_continuous(v)) {
                    // Disqualifies the transition and alias shapes.
                    s.positive = s.negative = -2;
                } else if (coef > 0 && s.positive == -1) {
                    s.positive = v;
                    s.positive_coef = coef;
                } else if (coef < 0 && s.negative == -1) {
                    s.negative = v;
                    s.negative_coef = -coef;
                }
            }
        }
        const HighsInt k = product_of_[v];
        if (k >= 0) {
            s.reserve_shape = s.reserve_shape && coef == -1.0 &&
                              (s.period < 0 || s.period == products_[k].period);
            s.period = products_[k].period;
            ++s.n_production;
        }
    }
    return s;
}

void UnitCommitmentStart::classify_row(HighsInt r) {
    const RowShape s = read_shape(r);
    const bool balanced_pair =
        s.positive >= 0 && s.negative >= 0 &&
        std::abs(s.positive_coef - s.negative_coef) <= kUnitCommitmentTolerance;
    if (s.only_slack_besides_commitment && s.n_commitment >= 2) {
        for (HighsInt q = ar_start_[r]; q < ar_start_[r + 1]; ++q) {
            if (is_commitment_[ar_index_[q]] != 0) {
                unite(s.first_commitment, ar_index_[q]);
            }
        }
        duration_rows_ += s.n_commitment >= 3 ? 1 : 0;
    }
    const bool equality = std::isfinite(row_lower_[r]) && row_lower_[r] == row_upper_[r];
    if ((s.n_commitment != 0 || s.n_pinned != 0) && s.n_other == 2 && balanced_pair && equality) {
        transitions_.push_back(
            {.row = r, .positive = s.positive, .negative = s.negative, .scale = s.positive_coef});
    }
    if (s.n_commitment == 0 && s.n_pinned == 0 && s.n_other == 2 && balanced_pair &&
        row_lower_[r] == 0.0 && row_upper_[r] == 0.0) {
        aliases_.emplace_back(s.positive, s.negative);
    }
    if (s.reserve_shape && s.n_production >= 2 && std::isfinite(row_lower_[r]) &&
        !std::isfinite(row_upper_[r])) {
        periods_[s.period].reserves.push_back(r);
    }
}

// Epigraph models expose `c >= k*p + b*u` rows instead of a cost on
// production: the cheapest certified line slope, else 1.
double UnitCommitmentStart::epigraph_merit(const Production& prod) const {
    double merit = kInf;
    for (HighsInt q = csc_.col_start[prod.var]; q < csc_.col_start[prod.var + 1]; ++q) {
        const HighsInt r = csc_.col_row[q];
        if (row_lower_[r] != 0.0 || std::isfinite(row_upper_[r]) || width(r) != 3) {
            continue;
        }
        HighsInt cost_var = -1;
        double cost_coef = 0.0;
        bool owns_the_mode = false;
        for (HighsInt j = ar_start_[r]; j < ar_start_[r + 1]; ++j) {
            const HighsInt v = ar_index_[j];
            if (v == prod.mode) {
                owns_the_mode = true;
            } else if (v != prod.var && is_repair_slack_[v] != 0) {
                cost_var = v;
                cost_coef = ar_value_[j];
            }
        }
        if (owns_the_mode && cost_var >= 0 && cost_coef > 0) {
            merit = std::min(merit, -csc_.col_val[q] / cost_coef * cost_[cost_var]);
        }
    }
    return std::isfinite(merit) ? merit : 1.0;
}

bool UnitCommitmentStart::order_units() {
    std::vector<double> unit_merit(static_cast<size_t>(n_units_), 0.0);
    unit_capacity_.assign(static_cast<size_t>(n_units_), 0.0);
    for (Production& prod : products_) {
        if (stopped()) {
            return false;
        }
        budget_.charge(
            static_cast<size_t>(csc_.col_start[prod.var + 1] - csc_.col_start[prod.var]) + 1);
        if (!(prod.merit > 0)) {
            prod.merit = epigraph_merit(prod);
        }
        const HighsInt u = groups_[group_of_[prod.mode]].unit;
        unit_merit[u] += (prod.merit * prod.upper_limit) + cost_[prod.mode];
        unit_capacity_[u] += prod.upper_limit;
    }
    order_.resize(static_cast<size_t>(n_units_));
    std::ranges::iota(order_, 0);
    std::ranges::stable_sort(order_, [&](HighsInt a, HighsInt b) {
        return unit_merit[a] / std::max(1.0, unit_capacity_[a]) <
               unit_merit[b] / std::max(1.0, unit_capacity_[b]);
    });
    dispatch_order_.resize(periods_.size());
    for (size_t t = 0; t < periods_.size(); ++t) {
        dispatch_order_[t] = periods_[t].products;
        std::ranges::stable_sort(dispatch_order_[t], [&](HighsInt a, HighsInt b) {
            return products_[a].merit < products_[b].merit;
        });
    }
    budget_.charge(n_ + products_.size());
    return true;
}

// Fill period `t`'s demand in merit order from the committed units: for a
// convex separable cost with one balance row and box limits, the exact
// optimum of the dispatch.  Its score, with unserved demand, overgeneration
// and reserve shortfall at `kUnitCommitmentPenalty`.
double UnitCommitmentStart::dispatch(HighsInt t) {
    const Period& per = periods_[t];
    for (const HighsInt k : per.products) {
        x_[products_[k].var] = products_[k].lower_limit * x_[products_[k].mode];
    }
    double need = row_upper_[per.row] - activity(per.row);
    for (const HighsInt k : dispatch_order_[t]) {
        if (need <= 0) {
            break;
        }
        if (x_[products_[k].mode] <= 0.5) {
            continue;
        }
        const double add = std::min(need, products_[k].upper_limit - products_[k].lower_limit);
        x_[products_[k].var] += add;
        need -= add;
    }
    budget_.charge((2 * per.products.size()) + per.objective_vars.size());
    double score = kUnitCommitmentPenalty * std::max(0.0, -need);
    for (const HighsInt k : per.products) {
        score += products_[k].merit * x_[products_[k].var];
    }
    for (const HighsInt v : per.objective_vars) {
        score += cost_[v] * x_[v];
    }
    for (const HighsInt r : per.reserves) {
        score += kUnitCommitmentPenalty * std::max(0.0, row_lower_[r] - activity(r));
    }
    return score + (kUnitCommitmentPenalty * std::max(0.0, need));
}

// Modes are exclusive alternatives for one committed unit-period:
// re-dispatching after a swap is an exact best response against the fixed
// commitment set.
void UnitCommitmentStart::swap_modes(HighsInt t, double& current) {
    for (const HighsInt gi : periods_[t].groups) {
        const ModeGroup& g = groups_[gi];
        if (x_[g.aggregate] < 0.5 || g.modes.size() < 2) {
            continue;
        }
        HighsInt chosen = -1;
        for (const HighsInt v : g.modes) {
            if (x_[v] > 0.5) {
                chosen = v;
            }
        }
        if (chosen < 0) {
            continue;
        }
        for (const HighsInt v : g.modes) {
            if (v == chosen || upper_[v] < 1) {
                continue;
            }
            x_[chosen] = 0.0;
            x_[v] = 1.0;
            const double trial = dispatch(t);
            if (trial < current - kUnitCommitmentTolerance) {
                chosen = v;
                current = trial;
            } else {
                x_[v] = 0.0;
                x_[chosen] = 1.0;
            }
        }
    }
}

// Each committed group runs its available mode of the lowest minimum.
void UnitCommitmentStart::commit_groups(const std::vector<uint8_t>& on) {
    for (const ModeGroup& g : groups_) {
        HighsInt chosen = -1;
        double lowest_min = kInf;
        for (const HighsInt v : g.modes) {
            x_[v] = 0.0;
            if (on[g.unit] == 0 || upper_[v] < 1) {
                continue;
            }
            if (mode_minimum_[v] < lowest_min) {
                lowest_min = mode_minimum_[v];
                chosen = v;
            }
        }
        x_[g.aggregate] = chosen >= 0 ? 1.0 : 0.0;
        if (chosen >= 0) {
            x_[chosen] = 1.0;
        }
    }
    budget_.charge(groups_.size());
}

// A transition pair left at zero would break the initial-condition rows
// whenever a unit's initial state differs from its committed one.
void UnitCommitmentStart::set_transitions() {
    for (const Transition& tr : transitions_) {
        x_[tr.positive] = x_[tr.negative] = 0.0;
        const double delta = (row_lower_[tr.row] - activity(tr.row)) / tr.scale;
        x_[tr.positive] = std::max(0.0, delta);
        x_[tr.negative] = std::max(0.0, -delta);
    }
    for (int pass = 0; pass < kUnitCommitmentAliasPasses; ++pass) {
        for (const auto& [a, b] : aliases_) {
            x_[a] = x_[b] = std::max(x_[a], x_[b]);
        }
    }
    budget_.charge(static_cast<size_t>(kUnitCommitmentAliasPasses) * aliases_.size());
}

// A repair slack in several rows takes the largest value any of them
// demands.
void UnitCommitmentStart::raise_slacks() {
    for (int pass = 0; pass < kUnitCommitmentSlackPasses; ++pass) {
        for (const HighsInt v : repair_slacks_) {
            x_[v] = base_[v];
            double required = base_[v];
            for (HighsInt q = csc_.col_start[v]; q < csc_.col_start[v + 1]; ++q) {
                const HighsInt r = csc_.col_row[q];
                if (!std::isfinite(row_lower_[r])) {
                    continue;
                }
                const double shortfall = row_lower_[r] - activity(r);
                required = std::max(required, base_[v] + (shortfall / csc_.col_val[q]));
            }
            x_[v] = required;
        }
    }
}

// The full audit against the model: every bound, every integrality
// restriction, every row; nothing here trusts the construction.  Keeps a
// point that passes and beats the best kept; returns the objective plus the
// penalised violation.
double UnitCommitmentStart::audit_and_keep() {
    budget_.charge(n_);
    double objective = 0.0;
    double violation = 0.0;
    bool valid = true;
    for (HighsInt v = 0; v < p_.ncol; ++v) {
        objective += cost_[v] * x_[v];
        const double excess = std::max(0.0, lower_[v] - x_[v]) + std::max(0.0, x_[v] - upper_[v]);
        valid = valid && std::isfinite(x_[v]) && excess <= kUnitCommitmentTolerance &&
                (!is_integer(*p_.integrality, v) ||
                 std::abs(x_[v] - std::round(x_[v])) <= kUnitCommitmentTolerance);
        violation += excess;
    }
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        const double a = activity(r);
        const double excess = std::max(0.0, row_lower_[r] - a) + std::max(0.0, a - row_upper_[r]);
        valid = valid && excess <= kUnitCommitmentTolerance;
        violation += excess;
    }
    if (valid && objective < best_objective_ && within_domains(p_, x_, budget_) &&
        count_violated_rows(p_, x_, budget_) == 0 && !budget_.expired()) {
        best_objective_ = objective;
        best_x_ = x_;
        found_ = true;
    }
    return objective + (kUnitCommitmentPenalty * violation);
}

// The score of commitment set `on`: the point built for it, audited.  The
// deadline leaves the period loop and skips the audit: it keeps nothing.
double UnitCommitmentStart::evaluate(const std::vector<uint8_t>& on) {
    x_ = base_;
    budget_.charge(n_);
    commit_groups(on);
    set_transitions();
    double score = 0.0;
    for (HighsInt t = 0; std::cmp_less(t, periods_.size()); ++t) {
        if (budget_.expired()) {
            return kInf;
        }
        double current = dispatch(t);
        for (int pass = 0; pass < kUnitCommitmentSwapPasses; ++pass) {
            swap_modes(t, current);
        }
        score += dispatch(t);
    }
    raise_slacks();
    if (budget_.expired()) {
        return kInf;
    }
    return audit_and_keep() + score;
}

// Sweep the committed capacity, cheapest units first, rather than the unit
// count, so small fragments cannot crowd full-horizon units out.
void UnitCommitmentStart::sweep_capacity() {
    const double total_capacity =
        std::accumulate(unit_capacity_.begin(), unit_capacity_.end(), 0.0);
    std::vector<uint8_t> on(static_cast<size_t>(n_units_), 1);
    best_on_ = on;
    for (int step = kUnitCommitmentSweepSteps; step >= 0 && !stopped(); --step) {
        std::ranges::fill(on, 0);
        double committed = 0.0;
        for (const HighsInt u : order_) {
            if (step != kUnitCommitmentSweepSteps &&
                committed >= total_capacity * step / kUnitCommitmentSweepSteps) {
                break;
            }
            on[u] = 1;
            committed += unit_capacity_[u];
        }
        const double score = evaluate(on);
        if (score < best_score_) {
            best_score_ = score;
            best_on_ = on;
        }
    }
}

// From the best threshold, flip units, the most expensive first.
void UnitCommitmentStart::flip_units() {
    std::vector<uint8_t> on = best_on_;
    std::ranges::reverse(order_);
    for (int pass = 0; pass < kUnitCommitmentFlipPasses && !stopped(); ++pass) {
        for (const HighsInt u : order_) {
            if (stopped()) {
                break;
            }
            on[u] ^= 1;
            const double score = evaluate(on);
            if (score < best_score_ - kUnitCommitmentTolerance) {
                best_score_ = score;
            } else {
                on[u] ^= 1;
            }
        }
    }
}

}  // namespace

size_t unit_commitment_effort_cap(const StartBudget& budget) {
    return std::min(kUnitCommitmentEffortCap, (budget.lane_left() / kUnitCommitmentLaneShareDen) *
                                                  kUnitCommitmentLaneShareNum);
}

const char* step_name(UnitCommitmentStep step) {
    switch (step) {
        case UnitCommitmentStep::kNotRun:
            return "not_run";
        case UnitCommitmentStep::kBinaries:
            return "binaries";
        case UnitCommitmentStep::kColumns:
            return "columns";
        case UnitCommitmentStep::kGroups:
            return "groups";
        case UnitCommitmentStep::kProducts:
            return "products";
        case UnitCommitmentStep::kPeriods:
            return "periods";
        case UnitCommitmentStep::kCouplings:
            return "couplings";
        case UnitCommitmentStep::kOrder:
            return "order";
        case UnitCommitmentStep::kSearch:
            return "search";
    }
    return "?";
}

const char* outcome_name(UnitCommitmentOutcome outcome) {
    switch (outcome) {
        case UnitCommitmentOutcome::kNotRun:
            return "not_run";
        case UnitCommitmentOutcome::kDeclined:
            return "declined";
        case UnitCommitmentOutcome::kCap:
            return "cap";
        case UnitCommitmentOutcome::kDeadline:
            return "deadline";
        case UnitCommitmentOutcome::kNoPoint:
            return "no_point";
        case UnitCommitmentOutcome::kKept:
            return "kept";
    }
    return "?";
}

bool unit_commitment_start(const ProblemView& problem, std::vector<double>& x, StartBudget& budget,
                           UnitCommitmentReport* report) {
    UnitCommitmentReport local;
    UnitCommitmentReport& out = report != nullptr ? *report : local;
    out = {.step = UnitCommitmentStep::kBinaries};
    const size_t cap = unit_commitment_effort_cap(budget);
    if (cap == 0 || budget.charge(0)) {
        out.outcome =
            budget.expired() ? UnitCommitmentOutcome::kDeadline : UnitCommitmentOutcome::kCap;
        return false;
    }
    const HighsInt n_binary = count_binaries(problem, budget);
    if (std::cmp_less(n_binary, kUnitCommitmentMinGroups) || n_binary == problem.ncol) {
        out.outcome = UnitCommitmentOutcome::kDeclined;
        return false;
    }
    UnitCommitmentStart start(problem, budget, cap);
    return start.recognise(out) && start.search(x, out);
}
