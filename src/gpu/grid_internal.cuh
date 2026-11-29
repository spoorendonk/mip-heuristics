#pragma once

// What the grid climber's `.cu` files share and no host file sees:
// `GridModel`'s device arrays (#389).

#include "device_internal.cuh"
#include "grid_model.h"

#include <cstdint>

namespace gpu_fj {

// The model's device arrays, as raw pointers a kernel takes by value.
// `GridModelData` names the host arrays they copy; the per-cell ones are
// built on the device, in CSC order.
struct GridModelView {
    double equality_tol;
    double violation_tol;
    std::int32_t ncol;
    std::int32_t nrow;
    std::int64_t nnz;
    const std::int32_t* row_start;
    const std::int32_t* row_index;
    const double* row_value;
    const std::int32_t* col_start;
    const std::int32_t* col_row;
    const double* col_value;
    const double* row_lower;
    const double* row_upper;
    const double* col_lower;
    const double* col_upper;
    const double* col_cost;
    const std::uint8_t* col_is_int;
    const std::uint8_t* col_is_bin;
    std::int32_t nbin;
    const std::int32_t* bin_cols;
    const std::int32_t* nonbin_cols;
    // The columns with a nonzero cost, `nobj` of them, ascending (cuOpt's
    // `objective_vars`): what the lift and breakthrough moves stride over.
    std::int32_t nobj;
    const std::int32_t* obj_cols;
    // Cell `p` of the CSC: its row's `[lo, hi]` and its coefficient's
    // reciprocal, so a column's scan reads them contiguously.
    const double* cell_lower;
    const double* cell_upper;
    const double* cell_inverse;
    // The related-variable table (`GridModel::has_related_table`), or null
    // `rel_start` without one: column `v`'s related columns are
    // `rel_col[rel_start[v] .. rel_start[v + 1])`, ascending.
    const std::int32_t* rel_start;
    const std::int32_t* rel_col;
};

struct GridModel::Impl {
    GridModelView view{};
    DeviceBuffer<std::int32_t> row_start, row_index, col_start, col_row, bin_cols, nonbin_cols;
    DeviceBuffer<std::int32_t> obj_cols;
    DeviceBuffer<std::int32_t> rel_start, rel_col;
    DeviceBuffer<double> row_value, col_value, row_lower, row_upper, col_lower, col_upper, col_cost;
    DeviceBuffer<double> cell_lower, cell_upper, cell_inverse;
    DeviceBuffer<std::uint8_t> col_is_int, col_is_bin;
    std::int32_t max_degree = 0;
    std::int64_t related_cells = 0;
    double related_seconds = 0.0;
    std::int64_t related_slices = 0;
    std::uint64_t related_scratch_bytes = 0;
};

}  // namespace gpu_fj
