#include "solution_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <random>
#include <utility>

SolutionPool::SolutionPool(int capacity)
    : capacity_(capacity), integer_mask_(std::make_shared<const IntegerColumns>()) {
    entries_.reserve(capacity_ > 0 ? capacity_ : 0);
}

void SolutionPool::set_integer_mask(std::vector<bool> mask) {
    std::vector<int> index;
    index.reserve(mask.size());
    for (int j = 0; std::cmp_less(j, mask.size()); ++j) {
        if (mask[j]) {
            index.push_back(j);
        }
    }
    auto next = std::make_shared<const IntegerColumns>(
        IntegerColumns{.mask = std::move(mask), .index = std::move(index)});
    std::scoped_lock lock(mtx_);
    integer_mask_.swap(next);  // the old mask is released after the lock
    ++generation_;
}

namespace {

// `std::round`, exactly, inlined: half away from zero, and the same value
// for every finite `x` (both sides compare equal; a zero's sign may differ,
// which `==` ignores).  The libm call was most of the Hamming scan's cost,
// about 11 ns per column (#195).  At or above 2^52 every double is an
// integer already; below it the conversion truncates exactly and `x - t`,
// the fractional part, is exact too.
double round_half_away(double x) {
    constexpr double kTwoPow52 = 4503599627370496.0;
    if (!(std::abs(x) < kTwoPow52)) {
        return x;
    }
    const auto t = static_cast<double>(static_cast<std::int64_t>(x));
    const double frac = x - t;
    return t + static_cast<double>(frac >= 0.5) - static_cast<double>(frac <= -0.5);
}

}  // namespace

bool clears_margin(double obj, double than) {
    // An infinite `than` has no margin to subtract: inf - inf is NaN.
    const double margin =
        std::isinf(than) ? 0.0 : kImprovementObjMargin * std::max(1.0, std::abs(than));
    return obj < than - margin;
}

int SolutionPool::hamming_distance(const std::vector<int>& index, const std::vector<double>& a,
                                   const std::vector<double>& b) {
    const auto n = std::min(a.size(), b.size());
    int dist = 0;
    for (const int j : index) {
        if (std::cmp_greater_equal(j, n)) {
            break;  // ascending, so no later column is in both vectors
        }
        dist += static_cast<int>(round_half_away(a[j]) != round_half_away(b[j]));
    }
    return dist;
}

namespace {

// Whether `a` and `b` round alike on every integer column `index` lists:
// Hamming distance zero, without counting past the first difference.
bool same_integer_part(const std::vector<int>& index, const std::vector<double>& a,
                       const std::vector<double>& b) {
    const auto n = std::min(a.size(), b.size());
    for (const int j : index) {
        if (std::cmp_greater_equal(j, n)) {
            break;  // ascending, as in `hamming_distance`
        }
        if (round_half_away(a[j]) != round_half_away(b[j])) {
            return false;
        }
    }
    return true;
}

// A twin scan's stand-in for a distance it did not count: the offer
// differs from the entry somewhere, by how much nobody measured.
constexpr int kNonzeroUnmeasured = -1;

// Whether an offer at Hamming distance `dist` from an entry is diverse
// enough from it.  One spelling, for the verdict and for the scan that stops
// at the first entry failing it.
bool far_enough(int dist, int num_integers) {
    return static_cast<double>(dist) / static_cast<double>(num_integers) >=
           kDiversityMinHammingFrac;
}

// The diversity path's verdict over one scan: `dists[i]` is the offer's
// Hamming distance to entry `i`, best first.  Two different questions, so
// two different reductions.
//
// *Diversity* is measured against every entry, the best
// included: an offer that duplicates the best solution adds
// nothing to a crossover pool however different it is from
// the rest.
//
// *Eviction* skips index 0.  This path only runs on an offer
// that does not even beat the worst entry, so letting it
// replace the best — which it could, whenever the best was
// also its nearest neighbour — discards the pool's most
// valuable solution to make room for a dominated one.  HiGHS
// keeps its own incumbent, so no solution left the solve, but
// `copy_best` and the crossover's better parent then work
// from something worse until the pool refills.  A diversity
// rule has no reason to discard the best solution it holds.
//
// Returns the index to evict, or -1 to refuse the offer.
int diversity_victim(const std::vector<int>& dists, int num_integers) {
    int min_dist = std::numeric_limits<int>::max();
    int evict_dist = std::numeric_limits<int>::max();
    int most_similar_idx = -1;
    for (int idx = 0; std::cmp_less(idx, dists.size()); ++idx) {
        const int dist = dists[idx];
        min_dist = std::min(min_dist, dist);
        if (idx > 0 && dist < evict_dist) {
            evict_dist = dist;
            most_similar_idx = idx;
        }
    }
    // `most_similar_idx < 0` means the best entry is the only one there
    // is, so nothing may be evicted.
    if (far_enough(min_dist, num_integers) && most_similar_idx > 0) {
        return most_similar_idx;
    }
    return -1;
}

}  // namespace

SolutionPool::AddResult SolutionPool::try_add(double obj, const std::vector<double>& sol,
                                              int source) {
    return try_add(obj, std::make_shared<const std::vector<double>>(sol), source);
}

// Cognitive complexity over the threshold.  Kept whole because capacity, dominance, twin
// and diversity replacement are one decision, taken at one hold of the pool spin-lock: the
// scan alone leaves the lock, and the loop around it exists to re-take that one
// decision when the pool moved during the scan.  Splitting the decision would thread the
// lock and the scan's state through helpers.  Not a hot path for the lock's sake: the
// argument is lock scope, not throughput.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
SolutionPool::AddResult SolutionPool::try_add(double obj, SolutionPtr sol, int source,
                                              Admission admission) {
    const bool always = admission == Admission::kAlways;
    // A non-finite objective or point is refused outright (#174): every
    // decision below orders by objective, and a NaN one would be admitted,
    // ranked and handed to crossover and every later comparison.  Checked
    // before the lock; a finite offer is decided exactly as before.
    if (!std::isfinite(obj) ||
        !std::ranges::all_of(*sol, [](double v) { return std::isfinite(v); })) {
        return {};
    }
    // Pointers whose last reference this call drops — an evicted entry, the
    // scan's snapshot — are destroyed at return, after the lock: freeing a
    // large vector is not work to do while peers spin.
    SolutionPtr evicted;
    // The scan's state across attempts.  `seen` keeps every entry a scan
    // has measured alive alongside its distance, so its address cannot be
    // reused by a new entry, and a rescan after the pool moved measures only
    // entries it has not seen.
    std::vector<EntryRef> scan;
    std::vector<std::pair<SolutionPtr, int>> seen;
    std::vector<int> dists;
    MaskPtr mask;
    MaskPtr stale_mask;  // a replaced mask, released after the unlock
    bool mask_changed = false;
    std::uint64_t scanned_generation = 0;
    bool scanned = false;
    bool diversity_scan = false;
    // Sized here so the snapshot taken under the lock never allocates.
    scan.reserve(capacity_ > 0 ? capacity_ : 0);
    dists.reserve(capacity_ > 0 ? capacity_ : 0);

    for (;;) {
        AddResult result;
        bool need_scan = false;
        {
            std::scoped_lock lock(mtx_);

            // The best objective offered so far, decided here rather than by
            // the caller because this is the one point where "the best before
            // this offer" is race-free: two workers offering concurrently would
            // otherwise both read the same "before" outside the lock and both
            // call themselves an improvement (#116).  No watermark yet means
            // the solve has no feasible solution at all — the sink seeds the
            // pool from the incumbent at construction — so any offer improves
            // on it.
            //
            // A *watermark* and not `entries_.front()`.  The diversity path
            // below never evicts the front entry (`victim > 0`), so the front
            // is monotone too, so `SolutionSink::best_objective` never
            // loosens.  The watermark keeps #116's gate independent of that
            // rule anyway, since a non-monotone best would call the next
            // offer to clear the degraded value an improvement, handing a
            // patience gate a free reset for a solution the incumbent
            // already dominates.  A monotone watermark is also exactly what
            // `improving_offers` in `bench/analyze_presolve_probe.py` tracks,
            // and that is where the shipped patience defaults were measured.
            //
            // The margin mirrors that same function; see `kImprovementObjMargin`.
            result.improved_best = !has_best_seen_ || clears_margin(obj, best_seen_);

            // Find insertion point (entries_ kept sorted, best first)
            // Heterogeneous (const EntryRef&, double) on purpose.  That is
            // fine for std::lower_bound but does not model
            // indirect_strict_weak_order, so std::ranges::lower_bound does
            // not accept it — hence the NOLINTs on the call sites below.
            auto cmp = [](const EntryRef& entry, double val) { return entry.objective < val; };
            auto insert_sorted = [&] {
                // NOLINTNEXTLINE(modernize-use-ranges)
                auto pos = std::lower_bound(entries_.begin(), entries_.end(), obj, cmp);
                entries_.insert(pos, EntryRef{obj, source, std::move(sol)});
                result.accepted = true;
            };
            // Evict entry `idx` for the offer.
            auto replace = [&](std::ptrdiff_t idx) {
                evicted = std::move(entries_[idx].solution);
                entries_.erase(entries_.begin() + idx);
                insert_sorted();
            };

            const bool full = !std::cmp_less(entries_.size(), capacity_);
            // Full and not beating the worst entry: only the diversity path
            // can admit it.
            const bool dominated = full && !(obj < entries_.back().objective);
            // Without a mask there are no integer columns to compare, so
            // neither the twin rule nor the diversity path applies.
            const bool masked = !integer_mask_->index.empty() && !entries_.empty();
            bool in_band = true;
            if (dominated) {
                // Diversity band around the best: a fraction of |best_obj|,
                // floored to avoid a discontinuous jump near zero.
                const double best_obj = entries_.front().objective;
                const double threshold = std::max(kDiversityObjTolerance * std::abs(best_obj),
                                                  kDiversityObjTolerance * 1e-6);
                in_band = std::abs(obj - best_obj) <= threshold;
            }

            if (!masked) {
                if (!full) {
                    insert_sorted();
                } else if (!dominated || always) {
                    // Standard path: improves on worst — replace worst.
                    replace(std::ssize(entries_) - 1);
                }
            } else if (dominated && !in_band && !always) {
                // Refused without a scan: no path below can admit it.
            } else if (scanned && scanned_generation == generation_) {
                // The scan describes these very entries: decide.
                //
                // The twin rule first (#204), on every path: an offer whose
                // integer part matches an entry's replaces that entry if it
                // is better by more than `kImprovementObjMargin`, and is
                // refused otherwise, so copies of one integer assignment
                // cannot fill the slots.  It only ever replaces an entry
                // with a better one, so the front stays monotone (see the
                // watermark).  A diversity scan's `dists` may be
                // a prefix ending at the first entry too close to the offer;
                // a twin past it cannot matter, since a dominated offer
                // never clears the margin against an entry it does not beat
                // and the diversity verdict refuses it anyway.
                const auto twin = std::ranges::find(dists, 0);
                if (twin != dists.end()) {
                    const auto idx = twin - dists.begin();
                    // An offer that moves the watermark replaces its twin
                    // too: an entry may sit below the watermark by less
                    // than the margin, so clearing the margin against the
                    // watermark need not clear it against the twin.
                    if (result.improved_best || clears_margin(obj, entries_[idx].objective)) {
                        replace(idx);
                    }
                } else if (!full) {
                    insert_sorted();
                } else if (!dominated || always) {
                    // The standard path; for an incumbent, also the one a
                    // dominated offer takes.  At a capacity of two or more
                    // the worst entry of a full pool is not the best.
                    replace(std::ssize(entries_) - 1);
                } else {
                    // Diversity-aware path: accept if the offer is
                    // sufficiently diverse from every entry.
                    const int victim =
                        diversity_victim(dists, static_cast<int>(integer_mask_->index.size()));
                    if (victim > 0) {
                        // Replace the most similar entry other than the best:
                        // the front must stay monotone (see the watermark).
                        replace(victim);
                    }
                }
            } else {
                // Measure outside the lock, then decide again.  A dominated
                // offer needs the diversity scan's distances; any other one
                // only whether it has a twin.
                scan.assign(entries_.begin(), entries_.end());
                if (mask != integer_mask_) {
                    // Distances measured under another mask do not
                    // stand: `seen` is emptied after the unlock.
                    stale_mask = std::exchange(mask, integer_mask_);
                    mask_changed = true;
                }
                // An incumbent is never judged on diversity: only its twin
                // matters.
                diversity_scan = dominated && !always;
                scanned_generation = generation_;
                need_scan = true;
            }

            if (result.accepted) {
                ++generation_;
                // Advance the watermark only on an offer the pool kept, so a
                // refused solution cannot raise the bar the next one is judged
                // against.  It never moves backwards, which is what makes it
                // track the solve's incumbent rather than the pool's contents.
                if (result.improved_best) {
                    best_seen_ = obj;
                    has_best_seen_ = true;
                }
            }
        }

        if (!need_scan) {
            // `improved_best` implies `accepted` in every branch above — an
            // offer that beats the best beats the worst too, so it takes the
            // standard replacement path, and it replaces any twin — but tie
            // them together rather than leaving that to a reader of the admission policy: a
            // staleness gate must never reset on a solution the pool did not keep.
            result.improved_best = result.improved_best && result.accepted;
            return result;
        }

        // The scan, outside the lock.  Entries are immutable, so a pointer
        // seen before is the same vector and its distance stands — under the
        // same mask, which is why a mask change empties the cache.
        if (seen.capacity() == 0) {
            seen.reserve(capacity_);  // here, so an offer that never scans never allocates it
        }
        if (mask_changed) {
            seen.clear();
            stale_mask.reset();
            mask_changed = false;
        }
        //
        // Two scans, by what the decision needs.  The diversity scan
        // counts every distance, and stops at the first entry the offer is
        // too close to: that entry refuses it whatever the others measure,
        // so `dists` ends with it and the verdict over that prefix is the
        // verdict over all of them.  The twin scan asks only whether a
        // distance is zero, so it stops counting an entry at the first
        // differing column (`kNonzeroUnmeasured`), and stops at the first
        // twin.  A cached unmeasured distance is counted if a later
        // diversity scan needs it.
        const int num_integers = static_cast<int>(mask->index.size());
        dists.clear();
        for (const EntryRef& ref : scan) {
            const auto& entry = ref.solution;
            auto hit = std::ranges::find(seen, entry, &std::pair<SolutionPtr, int>::first);
            if (hit == seen.end() || (diversity_scan && hit->second == kNonzeroUnmeasured)) {
                int dist = 0;
                if (diversity_scan) {
                    dist = hamming_distance(mask->index, *sol, *entry);
                } else if (!same_integer_part(mask->index, *sol, *entry)) {
                    dist = kNonzeroUnmeasured;
                }
                if (hit == seen.end()) {
                    seen.emplace_back(entry, dist);
                } else {
                    hit->second = dist;
                }
                dists.push_back(dist);
            } else {
                dists.push_back(hit->second);
            }
            if (diversity_scan ? !far_enough(dists.back(), num_integers) : dists.back() == 0) {
                break;
            }
        }
        scanned = true;
        if (scan_hook_) {
            scan_hook_();
        }
    }
}

SolutionPool::Snapshot SolutionPool::snapshot() {
    std::scoped_lock lock(mtx_);
    if (entries_.empty()) {
        return {false, std::numeric_limits<double>::infinity()};
    }
    return {true, entries_[0].objective};
}

bool SolutionPool::is_integer_col(const std::vector<bool>& mask, int j) {
    return std::cmp_less(j, mask.size()) && mask[j];
}

// Guided crossover: keep integer values the parents agree on, coin-flip
// everything else.
void SolutionPool::guided_crossover(const std::vector<bool>& mask, const std::vector<double>& sol_a,
                                    const std::vector<double>& sol_b, Rng& rng,
                                    std::vector<double>& out) {
    int ncol = static_cast<int>(sol_a.size());
    out.resize(ncol);
    for (int j = 0; j < ncol; ++j) {
        if (is_integer_col(mask, j) && std::round(sol_a[j]) == std::round(sol_b[j])) {
            out[j] = sol_a[j];
        } else {
            // Disagree or continuous — coin flip.
            out[j] = std::uniform_int_distribution<int>(0, 1)(rng) == 0 ? sol_a[j] : sol_b[j];
        }
    }
}

// Neighborhood crossover: the better parent provides the base and only
// disagreeing integer variables are coin-flipped.
void SolutionPool::neighborhood_crossover(const std::vector<bool>& mask,
                                          const std::vector<double>& sol_better,
                                          const std::vector<double>& sol_other, Rng& rng,
                                          std::vector<double>& out) {
    int ncol = static_cast<int>(sol_better.size());
    out.resize(ncol);
    for (int j = 0; j < ncol; ++j) {
        if (is_integer_col(mask, j) && std::round(sol_better[j]) != std::round(sol_other[j])) {
            out[j] =
                std::uniform_int_distribution<int>(0, 1)(rng) == 0 ? sol_better[j] : sol_other[j];
        } else {
            // Agree or continuous — keep the better parent's value.
            out[j] = sol_better[j];
        }
    }
}

// Biased copy: half the time draw from the better half of the pool, half the
// time from anywhere.
int SolutionPool::biased_index(Rng& rng, int pool_size) {
    if (pool_size > 1 && std::uniform_int_distribution<int>(0, 1)(rng) == 0) {
        return std::uniform_int_distribution<int>(0, ((pool_size + 1) / 2) - 1)(rng);
    }
    return std::uniform_int_distribution<int>(0, pool_size - 1)(rng);
}

bool SolutionPool::get_restart(Rng& rng, std::vector<double>& out, RestartPolicy policy) {
    if (policy == RestartPolicy::kBestOnly) {
        return copy_best(out);
    }
    enum class Strategy { kGuided, kNeighborhood, kCopy };
    Strategy strategy = Strategy::kCopy;
    SolutionPtr first;
    SolutionPtr second;
    MaskPtr mask;
    {
        // Every RNG draw that picks entries is made here, in the order the
        // strategies have always made them; the crossover's own coin flips
        // follow outside the lock, on the same stream.
        std::scoped_lock lock(mtx_);
        if (entries_.empty()) {
            return false;
        }

        int pool_size = static_cast<int>(entries_.size());
        double roll = std::uniform_real_distribution<double>(0.0, 1.0)(rng);

        // Two distinct parents, drawn uniformly.
        auto pick_two_parents = [&](int& a, int& b) {
            a = std::uniform_int_distribution<int>(0, pool_size - 1)(rng);
            b = std::uniform_int_distribution<int>(0, pool_size - 2)(rng);
            if (b >= a) {
                ++b;
            }
        };

        if (roll < 0.4 && pool_size >= 2) {
            int a = 0;
            int b = 0;
            pick_two_parents(a, b);
            strategy = Strategy::kGuided;
            first = entries_[a].solution;
            second = entries_[b].solution;
        } else if (roll < 0.7 && pool_size >= 2) {
            int a = 0;
            int b = 0;
            pick_two_parents(a, b);
            // Better parent = lower index (entries_ sorted best-first).
            strategy = Strategy::kNeighborhood;
            first = entries_[std::min(a, b)].solution;
            second = entries_[std::max(a, b)].solution;
        } else {
            first = entries_[biased_index(rng, pool_size)].solution;
        }
        mask = integer_mask_;
    }

    switch (strategy) {
        case Strategy::kGuided:
            guided_crossover(mask->mask, *first, *second, rng, out);
            break;
        case Strategy::kNeighborhood:
            neighborhood_crossover(mask->mask, *first, *second, rng, out);
            break;
        case Strategy::kCopy:
            out = *first;
            break;
    }
    return true;
}

void SolutionPool::entry_refs(std::vector<EntryRef>& out) {
    // Released and sized before the lock: dropping a stale reference can
    // free a vector, and growing `out` allocates.
    out.clear();
    out.reserve(capacity_ > 0 ? capacity_ : 0);
    std::scoped_lock lock(mtx_);
    out.assign(entries_.begin(), entries_.end());
}

std::vector<SolutionPool::Entry> SolutionPool::sorted_entries() {
    std::vector<EntryRef> refs;
    entry_refs(refs);
    std::vector<Entry> entries;
    entries.reserve(refs.size());
    for (const auto& ref : refs) {
        entries.push_back({ref.objective, *ref.solution, ref.source});
    }
    return entries;
}

bool SolutionPool::copy_best(std::vector<double>& out) {
    const SolutionPtr best = best_ref();
    if (!best) {
        return false;
    }
    out = *best;
    return true;
}

SolutionPool::SolutionPtr SolutionPool::best_ref() {
    std::scoped_lock lock(mtx_);
    if (entries_.empty()) {
        return nullptr;
    }
    return entries_[0].solution;  // best — entries_ kept sorted by try_add.
}

int SolutionPool::size() {
    std::scoped_lock lock(mtx_);
    return static_cast<int>(entries_.size());
}
