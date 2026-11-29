#pragma once

// The host half of the GPU feasibility jump's models (#261, #389): the
// arrays a `GpuFjModel` or a `GridModelData` points at that a `ProblemView`
// does not already hold, built once per run on the calling thread.  Plain
// C++ in the core, compiled and tested in every tree, so the conversion is
// gated on a machine with no GPU; only the device copies
// (`device_model.cu`, `grid_model.cu`) need CUDA.

#include "gpu_fj_model.h"

#include <cstdint>
#include <vector>

struct ProblemView;

namespace gpu_fj {

// The columns as `FjWorker::run_attempt` hands them to `addVar`: an integer
// column's bounds rounded inward by `feastol`, and 1 for an integer column
// (anything but continuous).  `legal` is false when FJ would refuse one: its
// rounded bounds empty, infinite on the wrong side, or NaN.
struct FjColumns {
    std::vector<double> lower;
    std::vector<double> upper;
    std::vector<std::uint8_t> is_int;
    bool legal = true;
};
[[nodiscard]] FjColumns fj_columns(const ProblemView& problem);

class HostModel {
public:
    // `problem` must outlive this, and the `GpuFjModel` it hands out.
    explicit HostModel(const ProblemView& problem);
    // `pod_` points into this object's own vectors.
    HostModel(const HostModel&) = delete;
    HostModel& operator=(const HostModel&) = delete;
    HostModel(HostModel&&) = delete;
    HostModel& operator=(HostModel&&) = delete;

    // A view of the problem and of the arrays held here.
    [[nodiscard]] GpuFjModel pod() const { return pod_; }

    // False when `FjWorker` would refuse the model at its first attempt
    // (`FjColumns::legal`), and always in a `HIGHSINT64` build, whose
    // indices the 32-bit model cannot hold, where `pod()` is empty.
    // Otherwise `pod()` is well formed either way.
    [[nodiscard]] bool legal_bounds() const { return legal_bounds_; }

private:
    FjColumns cols_;
    std::vector<std::int32_t> con_row_;
    std::vector<double> con_rhs_;
    std::vector<ConSense> con_sense_;
    std::vector<std::int32_t> row_con_start_;
    GpuFjModel pod_;
    bool legal_bounds_ = true;
};

// The grid climber's host model (#389): `FjColumns`, the binary mask and
// the binary and non-binary column lists; every other array `data()` names
// is the `ProblemView`'s own.
class GridHostModel {
public:
    // `problem` must outlive this, and the `GridModelData` it hands out.
    explicit GridHostModel(const ProblemView& problem);
    GridHostModel(const GridHostModel&) = delete;
    GridHostModel& operator=(const GridHostModel&) = delete;
    GridHostModel(GridHostModel&&) = delete;
    GridHostModel& operator=(GridHostModel&&) = delete;

    [[nodiscard]] GridModelData data() const { return data_; }
    // As `HostModel::legal_bounds`.
    [[nodiscard]] bool legal_bounds() const { return legal_bounds_; }

private:
    FjColumns cols_;
    std::vector<std::uint8_t> is_bin_;
    std::vector<std::int32_t> bin_cols_;
    std::vector<std::int32_t> nonbin_cols_;
    GridModelData data_;
    bool legal_bounds_ = true;
};

}  // namespace gpu_fj
