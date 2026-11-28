#include "grid_climber.h"

// The grid climber's stub (#317): `create` refuses every model until the
// kernels land (#318, #320, #322), so no member needing an instance is
// reachable and none is defined (`device_bytes` is inline in the header).

namespace gpu_fj {

struct GridClimber::Impl {};

GridClimber::~GridClimber() = default;

std::unique_ptr<GridClimber> GridClimber::create(const GridModel& /*model*/,
                                                 const Options& /*options*/, std::string& error) {
    error = kGridNotImplemented;
    return nullptr;
}

}  // namespace gpu_fj
