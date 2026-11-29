#pragma once

// What the GPU feasibility jump's test files share: the bundled instances
// they run on and the start points they seed climbers with.

#include "fj_personas.h"
#include "Highs.h"
#include "test_paths.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gpu_test {

// Between them: negative coefficients, general integers, equality and
// ranged rows (a `[gpu]` case in `test_gpu_fj.cpp` checks the first two
// are present).
inline constexpr std::array<const char*, 6> kInstances = {"egout.mps", "flugpl.mps", "bell5.mps",
                                                          "p0548.mps", "gt2.mps",    "gesa2.mps"};

inline void read(Highs& highs, const char* instance) {
    highs.setOptionValue("output_flag", false);
    REQUIRE(highs.readModel(instances_dir() + "/" + instance) == HighsStatus::kOk);
}

// FJ's own start, `FjWorker`'s with no point to take.  `Model` is either
// GPU model (`GpuFjModel`, `GridModelData`): both name the bounds alike.
template <typename Model>
std::vector<double> bound_start(const Model& m) {
    std::vector<double> x(static_cast<size_t>(m.ncol));
    for (std::int32_t j = 0; j < m.ncol; ++j) {
        x[j] = fj_bound_start(m.col_lower[j], m.col_upper[j]);
    }
    return x;
}

// A point with no special structure: inside each column's bounds, off
// their midpoint, integral on integer columns.
template <typename Model>
std::vector<double> interior_start(const Model& m) {
    std::vector<double> x(static_cast<size_t>(m.ncol));
    for (std::int32_t j = 0; j < m.ncol; ++j) {
        const double up = m.col_upper[j];
        double lo = -10.0;
        if (std::isfinite(m.col_lower[j])) {
            lo = m.col_lower[j];
        } else if (std::isfinite(up)) {
            lo = up - 10.0;
        }
        const double hi = std::isfinite(up) ? up : lo + 10.0;
        const double frac = 0.3 + (0.4 * static_cast<double>((std::int64_t{j} * 7919) % 13) / 13.0);
        const double v = lo + ((hi - lo) * frac);
        x[j] = m.col_is_int[j] != 0 ? std::clamp(std::round(v), lo, hi) : v;
    }
    return x;
}

}  // namespace gpu_test
