#pragma once

// The model the GPU feasibility jump reads (#210, #261), as raw host
// pointers and sizes.  nvcc compiles every file that includes this, so it
// includes nothing but <cstdint>: the C++23 headers the rest of the
// heuristics use (`heuristic_context.h`, `std::expected`) must never reach
// a `.cu` translation unit.  The host side fills one from a `ProblemView`
// (`host_model.h`); `DeviceModel` copies it to the device.  The grid
// climber's model (`GridModelData`, below) is built the same way.
//
// Indices are 32-bit: `FjWorker` finishes at once in a `HIGHSINT64` build,
// and `HostModel` there reports no legal model.

#include <cstdint>

namespace gpu_fj {

// One FJ constraint, as `FjWorker` hands it to `addConstraint`: a row with a
// finite lower bound gives a `>=` constraint, one with a finite upper bound
// a `<=` constraint, so a ranged or equality row gives both and a free row
// none.  A row with no nonzero gives none either: upstream's
// `addConstraint` stores no constraint for it.  Its coefficients are the
// row's, read through `row`.
enum class ConSense : std::uint8_t { kGte = 0, kLte = 1 };

struct GpuFjModel {
    // The solver's tolerances, as `FjWorker` builds it: `equalityTolerance`
    // is the view's `epsilon`, `violationTolerance` its `feastol`.
    double equality_tol = 0.0;
    double violation_tol = 0.0;

    std::int32_t ncol = 0;
    std::int32_t nrow = 0;
    std::int64_t nnz = 0;

    // Row-wise matrix (`ProblemView::ar_*`), `nrow + 1` starts.
    const std::int32_t* row_start = nullptr;
    const std::int32_t* row_index = nullptr;
    const double* row_value = nullptr;
    // Column-wise matrix (`ProblemView::csc`), `ncol + 1` starts.
    const std::int32_t* col_start = nullptr;
    const std::int32_t* col_row = nullptr;
    const double* col_value = nullptr;

    // Per column: bounds as FJ takes them (an integer column's rounded
    // inward by `feastol`, as `FjWorker` rounds them), the minimisation
    // cost, and 1 for an integer column.
    const double* col_lower = nullptr;
    const double* col_upper = nullptr;
    const double* col_cost = nullptr;
    const std::uint8_t* col_is_int = nullptr;

    // The FJ constraints, `ncon` of them, in `FjWorker`'s order.  Never the
    // objective cutoff row `FjWorker` adds under a finite cutoff: no GPU run
    // takes one yet.
    std::int32_t ncon = 0;
    const std::int32_t* con_row = nullptr;
    const double* con_rhs = nullptr;
    const ConSense* con_sense = nullptr;
    // Row `i`'s constraints are `row_con_start[i] .. row_con_start[i + 1]`,
    // the `>=` one first: a column's cells, read through `col_*` and this,
    // come in upstream's constraint order.  `nrow + 1` starts.
    const std::int32_t* row_con_start = nullptr;
};

// The grid climber's model (#389), as raw host pointers and sizes: one
// constraint per row, `row_lower[i] <= a_i x <= row_upper[i]`, a side
// infinite where the row has none, so a free or empty row stays.  The host
// side fills one from a `ProblemView` (`GridHostModel`); `GridModel`
// copies it to the device.
struct GridModelData {
    double equality_tol = 0.0;
    double violation_tol = 0.0;

    std::int32_t ncol = 0;
    std::int32_t nrow = 0;
    std::int64_t nnz = 0;

    // As `GpuFjModel`'s.
    const std::int32_t* row_start = nullptr;
    const std::int32_t* row_index = nullptr;
    const double* row_value = nullptr;
    const std::int32_t* col_start = nullptr;
    const std::int32_t* col_row = nullptr;
    const double* col_value = nullptr;

    const double* row_lower = nullptr;
    const double* row_upper = nullptr;

    // As `GpuFjModel`'s, plus 1 for a binary column: an integer one whose
    // bounds, as FJ takes them, are `[0, 1]`.
    const double* col_lower = nullptr;
    const double* col_upper = nullptr;
    const double* col_cost = nullptr;
    const std::uint8_t* col_is_int = nullptr;
    const std::uint8_t* col_is_bin = nullptr;

    // The binary columns, `nbin` of them, and the others, `ncol - nbin`,
    // each list ascending.
    std::int32_t nbin = 0;
    const std::int32_t* bin_cols = nullptr;
    const std::int32_t* nonbin_cols = nullptr;
};

}  // namespace gpu_fj
