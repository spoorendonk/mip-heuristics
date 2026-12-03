#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

// The weights a CPU FJ lane raced against the GPU climber starts from
// (#376): per model row its left (lower side) and right (upper side)
// constraint weight, and the objective weight.  Empty `left` means none.
// cuOpt's `do_fj_solve` (`local_search.cu`, v26.08) builds its CPU climbers
// from the GPU FJ's `cstr_weights`, on both sides, and its `objective_weight`
// in place of the per-lane one.
struct FjStartWeights {
    std::vector<std::int32_t> left;
    std::vector<std::int32_t> right;
    std::int32_t objective = 0;
};

// The GPU climber's latest weights, published by the race's thread after
// each launch and copied by any FJ slot's thread when it builds or resets a
// worker.  Empty until the first publish and after a `clear`.  `reads` counts
// the copies that found weights since the last `clear`: the race's `[Heur]`
// line reports it as `weights_read`.
class SharedFjWeights {
public:
    void publish(std::span<const std::int32_t> left, std::span<const std::int32_t> right,
                 std::int32_t objective) {
        std::scoped_lock lock(mtx_);
        weights_.left.assign(left.begin(), left.end());
        weights_.right.assign(right.begin(), right.end());
        weights_.objective = objective;
    }

    // Into `out`, reusing its buffers; false, `out` emptied, when nothing is
    // published.
    bool copy(FjStartWeights& out) const {
        std::scoped_lock lock(mtx_);
        out.left.assign(weights_.left.begin(), weights_.left.end());
        out.right.assign(weights_.right.begin(), weights_.right.end());
        out.objective = weights_.objective;
        if (out.left.empty()) {
            return false;
        }
        ++reads_;
        return true;
    }

    [[nodiscard]] std::size_t reads() const {
        std::scoped_lock lock(mtx_);
        return reads_;
    }

    void clear() {
        std::scoped_lock lock(mtx_);
        weights_.left.clear();
        weights_.right.clear();
        weights_.objective = 0;
        reads_ = 0;
    }

private:
    mutable std::mutex mtx_;
    FjStartWeights weights_;
    mutable std::size_t reads_ = 0;
};
