#include "grid_climber.h"

// The grid climber's stub (#317): `create` refuses every model until the
// kernels land (#318, #320, #322), so no member needing an instance is
// reachable and none is defined.

namespace gpu_fj {

struct GridClimber::Impl {};

GridClimber::~GridClimber() = default;

// The design note's formula on #315, in bytes: the model without the
// related-variable table, 48.5 z + 20 m + 58 n, and per climber
// 28 z + 33 m + 140 n.  #318 keeps it in step with the arrays it allocates.
std::uint64_t GridClimber::device_bytes(std::int64_t ncol, std::int64_t nrow, std::int64_t nnz,
                                        const Options& options) {
    const auto n = static_cast<std::uint64_t>(ncol);
    const auto m = static_cast<std::uint64_t>(nrow);
    const auto z = static_cast<std::uint64_t>(nnz);
    const auto c = static_cast<std::uint64_t>(options.climbers);
    const std::uint64_t model = (97 * z + 1) / 2 + 20 * m + 58 * n;
    const std::uint64_t climber = 28 * z + 33 * m + 140 * n;
    return model + c * climber;
}

std::unique_ptr<GridClimber> GridClimber::create(const GridModel& /*model*/,
                                                 const Options& /*options*/, std::string& error) {
    error = kGridNotImplemented;
    return nullptr;
}

}  // namespace gpu_fj
