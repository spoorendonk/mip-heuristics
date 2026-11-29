#pragma once

// Hand-built models shared by the core tests and the HiGHS-side ones: the
// row builder, and the unit-commitment family (#397, #406).

#include "fj_personas.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsLp.h"

#include <cstddef>
#include <vector>

namespace test_models {

struct Entry {
    HighsInt col;
    double value;
};

struct Row {
    double lower;
    double upper;
    std::vector<Entry> entries;
};

// A minimisation model with zero costs from its rows; `integrality` sizes
// the columns, binaries are `kInteger` on `[0, 1]`.
inline HighsLp model(const std::vector<HighsVarType>& integrality, const std::vector<double>& upper,
                     const std::vector<Row>& rows) {
    HighsLp lp;
    lp.num_col_ = static_cast<HighsInt>(integrality.size());
    lp.num_row_ = static_cast<HighsInt>(rows.size());
    lp.col_cost_.assign(integrality.size(), 0.0);
    lp.col_lower_.assign(integrality.size(), 0.0);
    lp.col_upper_ = upper;
    lp.integrality_ = integrality;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    // Column-wise by counting, each column's rows in row order.
    std::vector<HighsInt>& start = lp.a_matrix_.start_;
    start.assign(integrality.size() + 1, 0);
    for (const Row& row : rows) {
        for (const Entry& e : row.entries) {
            ++start[e.col + 1];
        }
    }
    for (size_t col = 0; col < integrality.size(); ++col) {
        start[col + 1] += start[col];
    }
    std::vector<HighsInt> next(start.begin(), start.end() - 1);
    lp.a_matrix_.index_.resize(static_cast<size_t>(start.back()));
    lp.a_matrix_.value_.resize(static_cast<size_t>(start.back()));
    for (size_t r = 0; r < rows.size(); ++r) {
        for (const Entry& e : rows[r].entries) {
            const HighsInt at = next[e.col]++;
            lp.a_matrix_.index_[at] = static_cast<HighsInt>(r);
            lp.a_matrix_.value_[at] = e.value;
        }
    }
    for (const Row& row : rows) {
        lp.row_lower_.push_back(row.lower);
        lp.row_upper_.push_back(row.upper);
    }
    return lp;
}

// A unit-commitment model (#397): `kUcUnits` units over `periods` periods,
// each unit-period's columns `u` (on), `m` (its one mode, `m - u = 0`),
// `p` (production, `Pmin m <= p <= Pmax m` as two capacity rows), `su` and
// `sd` (startup and shutdown, `su - sd - u_t + u_(t-1) = 0`, against the
// unit's initial state at t = 0); per period a balance row `sum p = D_t`
// and a reserve row `sum Pmax u - sum p >= kUcReserve`; per unit a min-up
// row `u_t - u_(t-1) - u_(t+1) <= 0` for each inner period.  Units 0 and 1
// start on.  Marginal and fixed costs rise with the unit.
inline constexpr HighsInt kUcUnits = 6;
inline constexpr HighsInt kUcFields = 5;
inline constexpr HighsInt kUcOn = 0;
inline constexpr HighsInt kUcMode = 1;
inline constexpr HighsInt kUcPower = 2;
inline constexpr HighsInt kUcStartup = 3;
inline constexpr HighsInt kUcShutdown = 4;
inline constexpr double kUcMin = 10;
inline constexpr double kUcMax = 100;
inline constexpr double kUcReserve = 50;
inline constexpr double kUcStartupCost = 200;

inline HighsInt uc_col(HighsInt unit, HighsInt t, HighsInt periods, HighsInt field) {
    return (kUcFields * ((unit * periods) + t)) + field;
}

inline double uc_demand(HighsInt t) {
    return 150 + (100.0 * ((7 * t) % 13) / 12);
}

inline double uc_marginal(HighsInt unit) {
    return 10 + (5.0 * unit);
}

inline double uc_fixed(HighsInt unit) {
    return 100 + (20.0 * unit);
}

inline HighsLp unit_commitment(HighsInt periods = static_cast<HighsInt>(kUnitCommitmentHorizon)) {
    const auto col = [&](HighsInt i, HighsInt t, HighsInt f) { return uc_col(i, t, periods, f); };
    std::vector<Row> rows;
    for (HighsInt i = 0; i < kUcUnits; ++i) {
        for (HighsInt t = 0; t < periods; ++t) {
            rows.push_back({0, 0, {{col(i, t, kUcMode), 1}, {col(i, t, kUcOn), -1}}});
            rows.push_back(
                {-kHighsInf, 0, {{col(i, t, kUcPower), -1}, {col(i, t, kUcMode), kUcMin}}});
            rows.push_back(
                {0, kHighsInf, {{col(i, t, kUcPower), -1}, {col(i, t, kUcMode), kUcMax}}});
            Row transition{0, 0, {{col(i, t, kUcStartup), 1}, {col(i, t, kUcShutdown), -1}}};
            transition.entries.push_back({col(i, t, kUcOn), -1});
            if (t > 0) {
                transition.entries.push_back({col(i, t - 1, kUcOn), 1});
            } else if (i < 2) {
                transition.lower = transition.upper = -1;
            }
            rows.push_back(transition);
            if (t > 0 && t + 1 < periods) {
                rows.push_back({-kHighsInf,
                                0,
                                {{col(i, t, kUcOn), 1},
                                 {col(i, t - 1, kUcOn), -1},
                                 {col(i, t + 1, kUcOn), -1}}});
            }
        }
    }
    for (HighsInt t = 0; t < periods; ++t) {
        Row balance{uc_demand(t), uc_demand(t), {}};
        Row reserve{kUcReserve, kHighsInf, {}};
        for (HighsInt i = 0; i < kUcUnits; ++i) {
            balance.entries.push_back({col(i, t, kUcPower), 1});
            reserve.entries.push_back({col(i, t, kUcOn), kUcMax});
            reserve.entries.push_back({col(i, t, kUcPower), -1});
        }
        rows.push_back(balance);
        rows.push_back(reserve);
    }
    const size_t ncol = static_cast<size_t>(kUcFields) * kUcUnits * static_cast<size_t>(periods);
    std::vector<HighsVarType> integrality(ncol, HighsVarType::kContinuous);
    std::vector<double> upper(ncol, kHighsInf);
    HighsLp lp = model(integrality, upper, rows);
    for (HighsInt i = 0; i < kUcUnits; ++i) {
        for (HighsInt t = 0; t < periods; ++t) {
            for (const HighsInt f : {kUcOn, kUcMode}) {
                lp.integrality_[col(i, t, f)] = HighsVarType::kInteger;
                lp.col_upper_[col(i, t, f)] = 1;
            }
            lp.col_cost_[col(i, t, kUcOn)] = uc_fixed(i);
            lp.col_cost_[col(i, t, kUcPower)] = uc_marginal(i);
            lp.col_cost_[col(i, t, kUcStartup)] = kUcStartupCost;
        }
    }
    return lp;
}

}  // namespace test_models
