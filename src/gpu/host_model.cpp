#include "host_model.h"

#include "heuristic_context.h"
#include "lp_data/HConst.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace gpu_fj {

FjColumns fj_columns(const ProblemView& problem) {
    const auto ncol = static_cast<size_t>(problem.ncol);
    const std::vector<HighsVarType>& integrality = *problem.integrality;
    FjColumns cols;
    cols.lower.resize(ncol);
    cols.upper.resize(ncol);
    cols.is_int.resize(ncol);
    for (size_t col = 0; col < ncol; ++col) {
        double lower = (*problem.col_lower)[col];
        double upper = (*problem.col_upper)[col];
        const bool is_int = integrality[col] != HighsVarType::kContinuous;
        if (is_int) {
            lower = std::ceil(lower - problem.feastol);
            upper = std::floor(upper + problem.feastol);
        }
        cols.legal = cols.legal && lower <= upper && lower < kHighsInf && upper > -kHighsInf &&
                     !std::isnan(lower) && !std::isnan(upper);
        cols.lower[col] = lower;
        cols.upper[col] = upper;
        cols.is_int[col] = is_int ? 1 : 0;
    }
    return cols;
}

#ifdef HIGHSINT64
// `FjWorker` finishes at once in this build; so does the GPU model.
GridHostModel::GridHostModel(const ProblemView& /*problem*/) : legal_bounds_(false) {}
#else
static_assert(std::is_same_v<HighsInt, std::int32_t>,
              "the GPU model's indices are 32-bit, as FjWorker's are");

GridHostModel::GridHostModel(const ProblemView& problem) : cols_(fj_columns(problem)) {
    legal_bounds_ = cols_.legal;
    const auto ncol = static_cast<size_t>(problem.ncol);
    is_bin_.resize(ncol);
    size_t nbin = 0;
    for (size_t col = 0; col < ncol; ++col) {
        is_bin_[col] =
            cols_.is_int[col] != 0 && cols_.lower[col] == 0.0 && cols_.upper[col] == 1.0 ? 1 : 0;
        nbin += is_bin_[col];
    }
    bin_cols_.reserve(nbin);
    nonbin_cols_.reserve(ncol - nbin);
    for (size_t col = 0; col < ncol; ++col) {
        (is_bin_[col] != 0 ? bin_cols_ : nonbin_cols_).push_back(static_cast<std::int32_t>(col));
    }

    data_.equality_tol = problem.epsilon;
    data_.violation_tol = problem.feastol;
    data_.ncol = problem.ncol;
    data_.nrow = problem.nrow;
    data_.nnz = static_cast<std::int64_t>(problem.nnz);
    data_.row_start = problem.ar_start->data();
    data_.row_index = problem.ar_index->data();
    data_.row_value = problem.ar_value->data();
    data_.col_start = problem.csc->col_start.data();
    data_.col_row = problem.csc->col_row.data();
    data_.col_value = problem.csc->col_val.data();
    data_.row_lower = problem.row_lower->data();
    data_.row_upper = problem.row_upper->data();
    data_.col_lower = cols_.lower.data();
    data_.col_upper = cols_.upper.data();
    data_.col_cost = problem.col_cost->data();
    data_.col_is_int = cols_.is_int.data();
    data_.col_is_bin = is_bin_.data();
    data_.nbin = static_cast<std::int32_t>(bin_cols_.size());
    data_.bin_cols = bin_cols_.data();
    data_.nonbin_cols = nonbin_cols_.data();
}
#endif

}  // namespace gpu_fj
