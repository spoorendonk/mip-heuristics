// cuOpt's equality substitution (#387), ported from
// `cpu/setup/structure.cpp` `make_equality_reduced_climber` and
// `cpu/loop.cpp` `lift_equality_substituted_assignment` at f3fe1a5.
//
// Deviations, each forced by the setting:
// - The budget is effort on the slot's `StartBudget` and the deadline
//   (`substitution_effort_cap`), not cuOpt's clock.
// - The reduced model is searched by the slot's workers, rebuilt ones too,
//   where cuOpt's child climber is one search; a rebuilt worker's pool
//   point is projected onto it (`project_start`).
// - The reduced model's own on-worker starts (#392; cuOpt's child copies
//   the lane's start flags) run on the slot's first worker only, as the
//   lane's own starts do (`apply_reduced_lane_start`).

#include "fj_substitution.h"

#include "heuristic_common.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>

namespace {

using Term = std::pair<HighsInt, double>;

// One rewritten row, staged until its pivot is accepted.
struct StagedRow {
    HighsInt row = -1;
    std::vector<Term> terms;
    double lower = 0.0;
    double upper = 0.0;
};

// The binary columns at `problem`'s domains, the slot's propagated ones:
// integer, within `feastol` of [0, 1], as cuOpt rebuilds its binary index
// after propagation (`setup/bounds.cpp`).  `ProblemView::binary` holds the
// model's classification, which propagation leaves stale.
std::vector<uint8_t> binary_mask(const ProblemView& problem) {
    std::vector<uint8_t> mask(static_cast<size_t>(problem.ncol), 0);
    for (HighsInt v = 0; v < problem.ncol; ++v) {
        mask[v] = is_integer(*problem.integrality, v) &&
                          std::abs((*problem.col_lower)[v]) <= problem.feastol &&
                          std::abs((*problem.col_upper)[v] - 1.0) <= problem.feastol
                      ? 1
                      : 0;
    }
    return mask;
}

class Reducer {
public:
    Reducer(const ProblemView& problem, StartBudget& budget)
        : p_(problem),
          budget_(budget),
          base_(budget.effort()),
          cap_(substitution_effort_cap(budget)),
          rows_(static_cast<size_t>(problem.nrow)),
          incidence_(static_cast<size_t>(problem.ncol)),
          lower_(*problem.row_lower),
          upper_(*problem.row_upper),
          objective_(*problem.col_cost),
          binary_(binary_mask(problem)),
          eliminated_(static_cast<size_t>(problem.ncol), 0) {}

    std::unique_ptr<EqualityReduction> run();

private:
    [[nodiscard]] bool expired(size_t effort) {
        return budget_.charge(effort) || budget_.effort() - base_ >= cap_;
    }
    [[nodiscard]] bool integer(HighsInt col) const { return is_integer(*p_.integrality, col); }
    [[nodiscard]] bool binary(HighsInt col) const { return binary_[static_cast<size_t>(col)] != 0; }
    void build_rows();
    [[nodiscard]] int64_t fill_limit() const;
    [[nodiscard]] std::optional<Term> choose_pivot(HighsInt r) const;
    [[nodiscard]] std::optional<std::vector<StagedRow>> stage(HighsInt r,
                                                              const EqualitySubstitution& sub,
                                                              int64_t& next_nnz);
    [[nodiscard]] bool eliminate(HighsInt r);
    [[nodiscard]] std::unique_ptr<EqualityReduction> assemble() const;

    const ProblemView& p_;
    StartBudget& budget_;
    size_t base_;
    size_t cap_;
    std::vector<std::vector<Term>> rows_;
    std::vector<std::vector<HighsInt>> incidence_;
    std::vector<double> lower_, upper_, objective_;
    std::vector<uint8_t> binary_;
    double objective_offset_ = 0.0;
    std::vector<uint8_t> eliminated_;
    std::vector<EqualitySubstitution> substitutions_;
    std::vector<HighsInt> equalities_;
    int64_t nnz_ = 0;
    int64_t fill_limit_ = 0;
    HighsInt max_degree_ = 0;
};

// Each row sorted by column, duplicate entries summed and zeros dropped,
// each column's rows, and the equalities shortest first.
void Reducer::build_rows() {
    const std::vector<HighsInt>& start = *p_.ar_start;
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        std::vector<Term>& row = rows_[r];
        for (HighsInt k = start[r]; k < start[r + 1]; ++k) {
            row.emplace_back((*p_.ar_index)[k], (*p_.ar_value)[k]);
        }
        std::ranges::sort(row);
        size_t out = 0;
        for (size_t k = 0; k < row.size();) {
            const HighsInt v = row[k].first;
            double a = 0.0;
            do {
                a += row[k++].second;
            } while (k < row.size() && row[k].first == v);
            if (a != 0.0) {
                row[out++] = {v, a};
                incidence_[v].push_back(r);
            }
        }
        row.resize(out);
        nnz_ += static_cast<int64_t>(out);
    }
    for (HighsInt v = 0; v < p_.ncol; ++v) {
        max_degree_ = std::max(max_degree_, static_cast<HighsInt>(incidence_[v].size()));
    }
    std::ranges::stable_sort(
        equalities_, [&](HighsInt a, HighsInt b) { return rows_[a].size() < rows_[b].size(); });
}

// cuOpt's cumulative-chain scheduling test: a sparse binary model whose
// resource use is a chain of unit differences between continuous (or
// general) columns gets the wider fill limit.
int64_t Reducer::fill_limit() const {
    const auto n_binary = static_cast<HighsInt>(std::ranges::count(binary_, uint8_t{1}));
    HighsInt chain_rows = 0;
    if (n_binary > p_.ncol / 2 && max_degree_ <= kChainMaxDegree &&
        static_cast<double>(equalities_.size()) > kChainEqualityShare * p_.nrow) {
        for (const HighsInt r : equalities_) {
            if (lower_[r] != 0.0) {
                continue;
            }
            HighsInt count = 0;
            double sum = 0.0;
            bool unit = true;
            for (const auto& [v, a] : rows_[r]) {
                if (binary(v)) {
                    continue;
                }
                ++count;
                sum += a;
                unit = unit && std::abs(a) == 1.0 && objective_[v] == 0.0 &&
                       incidence_[v].size() <= 2 && std::isfinite((*p_.col_lower)[v]) &&
                       std::isfinite((*p_.col_upper)[v]);
            }
            if (unit && count == 2 && sum == 0.0) {
                ++chain_rows;
            }
        }
    }
    const bool chain = chain_rows >= kChainMinRows && 2 * chain_rows >= p_.ncol - n_binary;
    return (chain ? kSubstitutionChainFill : kSubstitutionFill) * std::max<int64_t>(1, nnz_);
}

// The pivot of equality `r` and its coefficient: of the admissible columns,
// the one whose elimination rewrites the fewest entries, first in column
// order on a tie.
std::optional<Term> Reducer::choose_pivot(HighsInt r) const {
    const std::vector<Term>& equation = rows_[r];
    bool integer_row = std::isfinite(lower_[r]) && lower_[r] == std::round(lower_[r]) &&
                       std::abs(lower_[r]) <= kSubstitutionMaxCoef;
    int64_t row_gcd = integer_row ? static_cast<int64_t>(std::abs(lower_[r])) : 0;
    for (const auto& [v, a] : equation) {
        if (!integer_row) {
            break;
        }
        integer_row = integer(v) && std::isfinite(a) && a == std::round(a) &&
                      std::abs(a) <= kSubstitutionMaxCoef;
        row_gcd = integer_row ? std::gcd(row_gcd, static_cast<int64_t>(std::abs(a))) : row_gcd;
    }
    std::optional<Term> pivot;
    uint64_t best_work = std::numeric_limits<uint64_t>::max();
    for (const auto& [v, a] : equation) {
        if (eliminated_[v] != 0 || binary(v) || (*p_.col_lower)[v] == (*p_.col_upper)[v]) {
            continue;
        }
        const bool admissible =
            integer(v) ? integer_row && row_gcd > 0 && std::abs(a) == static_cast<double>(row_gcd)
                       : std::abs(a) == 1.0;
        if (!admissible) {
            continue;
        }
        const uint64_t work = incidence_[v].size() * (equation.size() - 1);
        if (work < best_work) {
            pivot = Term{v, a};
            best_work = work;
        }
    }
    return pivot;
}

// Row `old`, which holds `sub.column` at `factor`, with the column replaced
// by its substitution, into `out`, both sorted by column and zeros dropped;
// false when an entry leaves the finite range or `kSubstitutionMaxCoef`.
bool merge_row(const std::vector<Term>& old, const EqualitySubstitution& sub, double factor,
               std::vector<Term>& out) {
    out.reserve(old.size() + sub.terms.size());
    const HighsInt past = std::numeric_limits<HighsInt>::max();
    size_t i = 0;
    size_t j = 0;
    while (i < old.size() || j < sub.terms.size()) {
        if (i < old.size() && old[i].first == sub.column) {
            ++i;
            continue;
        }
        const HighsInt v = std::min(i < old.size() ? old[i].first : past,
                                    j < sub.terms.size() ? sub.terms[j].first : past);
        double a = 0.0;
        if (i < old.size() && old[i].first == v) {
            a = old[i++].second;
        }
        if (j < sub.terms.size() && sub.terms[j].first == v) {
            a = std::fma(factor, sub.terms[j++].second, a);
        }
        if (!std::isfinite(a) || std::abs(a) > kSubstitutionMaxCoef) {
            return false;
        }
        if (a != 0.0) {
            out.emplace_back(v, a);
        }
    }
    return true;
}

// Every other row `sub.column` is in, rewritten; none when a rewritten
// entry leaves the finite range or `kSubstitutionMaxCoef`, a rewritten
// finite side leaves the finite range (cuOpt caps no side), the fill limit
// is passed, or the budget runs out.  `next_nnz` comes back as the
// rows' nonzeros after the rewrite.
std::optional<std::vector<StagedRow>> Reducer::stage(HighsInt r, const EqualitySubstitution& sub,
                                                     int64_t& next_nnz) {
    std::vector<HighsInt> affected = incidence_[sub.column];
    std::ranges::sort(affected);
    affected.erase(std::ranges::unique(affected).begin(), affected.end());
    std::vector<StagedRow> staged;
    for (const HighsInt row_index : affected) {
        if (row_index == r) {
            continue;
        }
        const std::vector<Term>& old = rows_[row_index];
        if (expired(old.size() + sub.terms.size())) {
            return std::nullopt;
        }
        const auto entry = std::ranges::lower_bound(old, sub.column, {}, &Term::first);
        if (entry == old.end() || entry->first != sub.column) {
            continue;
        }
        const double factor = entry->second;
        StagedRow replacement{.row = row_index,
                              .lower = std::fma(-factor, sub.constant, lower_[row_index]),
                              .upper = std::fma(-factor, sub.constant, upper_[row_index])};
        if ((std::isfinite(lower_[row_index]) && !std::isfinite(replacement.lower)) ||
            (std::isfinite(upper_[row_index]) && !std::isfinite(replacement.upper))) {
            return std::nullopt;
        }
        if (!merge_row(old, sub, factor, replacement.terms)) {
            return std::nullopt;
        }
        next_nnz +=
            static_cast<int64_t>(replacement.terms.size()) - static_cast<int64_t>(old.size());
        if (next_nnz > fill_limit_) {
            return std::nullopt;
        }
        staged.push_back(std::move(replacement));
    }
    return staged;
}

// Eliminate through equality `r` if a pivot is admissible and its rewrite
// staged; false only when a cost leaves the finite range, which ends the
// reduction, as in cuOpt.
bool Reducer::eliminate(HighsInt r) {
    const std::optional<Term> pivot = choose_pivot(r);
    if (!pivot) {
        return true;
    }
    const auto [col, divisor] = *pivot;
    EqualitySubstitution sub{.column = col, .constant = lower_[r] / divisor};
    if (!std::isfinite(sub.constant)) {
        return true;
    }
    for (const auto& [v, a] : rows_[r]) {
        if (v != col) {
            sub.terms.emplace_back(v, -a / divisor);
        }
    }
    const double col_lower = (*p_.col_lower)[col];
    const double col_upper = (*p_.col_upper)[col];
    const double bound_lower = col_lower - sub.constant;
    const double bound_upper = col_upper - sub.constant;
    if ((std::isfinite(col_lower) && !std::isfinite(bound_lower)) ||
        (std::isfinite(col_upper) && !std::isfinite(bound_upper))) {
        return true;
    }
    int64_t next_nnz =
        nnz_ - static_cast<int64_t>(rows_[r].size()) + static_cast<int64_t>(sub.terms.size());
    std::optional<std::vector<StagedRow>> staged = stage(r, sub, next_nnz);
    if (!staged) {
        return true;
    }
    for (StagedRow& replacement : *staged) {
        std::vector<Term>& old = rows_[replacement.row];
        size_t k = 0;
        for (const auto& [v, a] : replacement.terms) {
            while (k < old.size() && old[k].first < v) {
                ++k;
            }
            if (k == old.size() || old[k].first != v) {
                incidence_[v].push_back(replacement.row);
            }
        }
        old = std::move(replacement.terms);
        lower_[replacement.row] = replacement.lower;
        upper_[replacement.row] = replacement.upper;
    }
    rows_[r] = sub.terms;
    lower_[r] = bound_lower;
    upper_[r] = bound_upper;
    for (const auto& [v, a] : sub.terms) {
        objective_[v] = std::fma(objective_[col], a, objective_[v]);
        if (!std::isfinite(objective_[v])) {
            return false;
        }
    }
    objective_offset_ = std::fma(objective_[col], sub.constant, objective_offset_);
    if (!std::isfinite(objective_offset_)) {
        return false;
    }
    objective_[col] = 0.0;
    eliminated_[col] = 1;
    incidence_[col].clear();
    substitutions_.push_back(std::move(sub));
    nnz_ = next_nnz;
    return true;
}

// A model with no equality builds nothing, as cuOpt's returns before its
// rows; the build is charged before it runs.
std::unique_ptr<EqualityReduction> Reducer::run() {
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        if (std::isfinite(lower_[r]) && lower_[r] == upper_[r]) {
            equalities_.push_back(r);
        }
    }
    if (equalities_.empty() || expired(static_cast<size_t>(p_.nnz))) {
        return nullptr;
    }
    build_rows();
    fill_limit_ = fill_limit();
    for (const HighsInt r : equalities_) {
        if (expired(rows_[r].size())) {
            break;
        }
        if (!eliminate(r)) {
            return nullptr;
        }
    }
    if (substitutions_.empty()) {
        return nullptr;
    }
    std::unique_ptr<EqualityReduction> out = assemble();
    if (out) {
        // The column-wise copy, a model the child has to have once the
        // pivots are made, as cuOpt's child builds it past its clock.
        budget_.charge(out->view.nnz);
    }
    return out;
}

// The reduced model over the columns left: a free row is dropped, an empty
// one checked exactly against zero, as cuOpt's are.
std::unique_ptr<EqualityReduction> Reducer::assemble() const {
    auto out = std::make_unique<EqualityReduction>();
    out->substitutions = substitutions_;
    std::vector<HighsInt> mapping(static_cast<size_t>(p_.ncol), -1);
    // Each substitution eliminated one column.
    const size_t ncol = static_cast<size_t>(p_.ncol) - substitutions_.size();
    const auto nrow = static_cast<size_t>(p_.nrow);
    const auto nnz = static_cast<size_t>(std::max<int64_t>(0, nnz_));
    std::vector<uint8_t> binary;
    binary.reserve(ncol);
    out->retained.reserve(ncol);
    out->col_lower.reserve(ncol);
    out->col_upper.reserve(ncol);
    out->col_cost.reserve(ncol);
    out->integrality.reserve(ncol);
    out->ar_start.reserve(nrow + 1);
    out->ar_index.reserve(nnz);
    out->ar_value.reserve(nnz);
    out->row_lower.reserve(nrow);
    out->row_upper.reserve(nrow);
    for (HighsInt v = 0; v < p_.ncol; ++v) {
        if (eliminated_[v] != 0) {
            continue;
        }
        mapping[v] = static_cast<HighsInt>(out->retained.size());
        out->retained.push_back(v);
        out->col_lower.push_back((*p_.col_lower)[v]);
        out->col_upper.push_back((*p_.col_upper)[v]);
        out->col_cost.push_back(objective_[v]);
        out->integrality.push_back((*p_.integrality)[v]);
        binary.push_back(this->binary(v) ? 1 : 0);
    }
    out->ar_start.push_back(0);
    for (HighsInt r = 0; r < p_.nrow; ++r) {
        if (!std::isfinite(lower_[r]) && !std::isfinite(upper_[r])) {
            continue;
        }
        if (rows_[r].empty()) {
            if (lower_[r] > 0.0 || upper_[r] < 0.0) {
                return nullptr;
            }
            continue;
        }
        for (const auto& [v, a] : rows_[r]) {
            out->ar_index.push_back(mapping[v]);
            out->ar_value.push_back(a);
        }
        if (out->ar_index.size() > static_cast<size_t>(std::numeric_limits<HighsInt>::max())) {
            return nullptr;
        }
        out->ar_start.push_back(static_cast<HighsInt>(out->ar_index.size()));
        out->row_lower.push_back(lower_[r]);
        out->row_upper.push_back(upper_[r]);
    }
    if (out->retained.empty() || out->row_lower.empty()) {
        return nullptr;
    }
    ProblemView& view = out->view;
    view.col_lower = &out->col_lower;
    view.col_upper = &out->col_upper;
    view.row_lower = &out->row_lower;
    view.row_upper = &out->row_upper;
    view.col_cost = &out->col_cost;
    view.offset = p_.offset + objective_offset_;
    view.integrality = &out->integrality;
    view.ar_start = &out->ar_start;
    view.ar_index = &out->ar_index;
    view.ar_value = &out->ar_value;
    out->csc = build_csc(static_cast<HighsInt>(out->retained.size()),
                         static_cast<HighsInt>(out->row_lower.size()), out->ar_start, out->ar_index,
                         out->ar_value);
    view.csc = &out->csc;
    view.feastol = p_.feastol;
    view.epsilon = p_.epsilon;
    view.ncol = static_cast<HighsInt>(out->retained.size());
    view.nrow = static_cast<HighsInt>(out->row_lower.size());
    view.nnz = out->ar_index.size();
    view.binary = std::move(binary);
    return out;
}

}  // namespace

size_t substitution_effort_cap(const StartBudget& budget) {
    return std::min(kSubstitutionEffortCap,
                    budget.lane_left() / kSubstitutionLaneShareDen * kSubstitutionLaneShareNum);
}

std::unique_ptr<EqualityReduction> reduce_equalities(const ProblemView& problem,
                                                     StartBudget& budget) {
    if (problem.degenerate() || substitution_effort_cap(budget) == 0 || budget.charge(0)) {
        return nullptr;
    }
    return Reducer(problem, budget).run();
}

void project_start(const EqualityReduction& reduction, const LaneDomains& domains,
                   std::vector<double>& start) {
    // `retained` is ascending, so its last column is the widest a point
    // must reach.
    if (start.empty() || static_cast<size_t>(reduction.retained.back()) >= start.size()) {
        start.clear();
        return;
    }
    std::vector<double> reduced(reduction.retained.size());
    for (size_t j = 0; j < reduced.size(); ++j) {
        double value = start[static_cast<size_t>(reduction.retained[j])];
        if (is_integer(reduction.integrality, static_cast<HighsInt>(j))) {
            value = std::round(value);
        }
        reduced[j] = fj_clamped_start(domains.lower[j], domains.upper[j], value);
    }
    start = std::move(reduced);
}

bool lift_solution(const EqualityReduction& reduction, const ProblemView& problem,
                   std::span<const double> reduced, std::vector<double>& out) {
    if (reduced.size() != reduction.retained.size()) {
        return false;
    }
    out.assign(static_cast<size_t>(problem.ncol), 0.0);
    for (size_t j = 0; j < reduced.size(); ++j) {
        out[static_cast<size_t>(reduction.retained[j])] = reduced[j];
    }
    for (const EqualitySubstitution& sub : std::views::reverse(reduction.substitutions)) {
        Dot2 acc;
        for (const auto& [v, a] : sub.terms) {
            acc.add(a, out[v]);
        }
        out[sub.column] = sub.constant + acc.value();
    }
    const std::vector<double>& lower = *problem.col_lower;
    const std::vector<double>& upper = *problem.col_upper;
    for (const EqualitySubstitution& sub : reduction.substitutions) {
        double value = std::clamp(out[sub.column], lower[sub.column], upper[sub.column]);
        if (is_integer(*problem.integrality, sub.column)) {
            value = std::round(value);
        }
        out[sub.column] = value;
    }
    const double tol = problem.feastol;
    for (HighsInt v = 0; v < problem.ncol; ++v) {
        const double x = out[v];
        if (!std::isfinite(x) || x < lower[v] - tol || x > upper[v] + tol ||
            (is_integer(*problem.integrality, v) && std::abs(x - std::round(x)) > tol)) {
            return false;
        }
    }
    const std::vector<HighsInt>& start = *problem.ar_start;
    for (HighsInt r = 0; r < problem.nrow; ++r) {
        Dot2 acc;
        for (HighsInt k = start[r]; k < start[r + 1]; ++k) {
            acc.add((*problem.ar_value)[k], out[(*problem.ar_index)[k]]);
        }
        const double activity = acc.value();
        if (!std::isfinite(activity) || activity < (*problem.row_lower)[r] - tol ||
            activity > (*problem.row_upper)[r] + tol) {
            return false;
        }
    }
    return true;
}
