#include "solution_pool.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <random>
#include <utility>

SolutionPool::SolutionPool(int capacity, RadiusMode mode)
    : capacity_(capacity),
      integer_mask_(std::make_shared<const IntegerColumns>()),
      mode_(capacity > 0 ? mode : RadiusMode::kOff) {
    entries_.reserve(capacity_ > 0 ? capacity_ : 0);
    if (mode_ != RadiusMode::kOff) {
        const auto cap = static_cast<size_t>(capacity_);
        hashes_.resize(cap);
        distances_.resize(cap * cap);
        kept_.reserve(cap);
        free_slots_.reserve(cap);
        for (int slot = capacity_ - 1; slot >= 0; --slot) {
            free_slots_.push_back(slot);
        }
    }
}

namespace {

// Where the radius starts, and the floor it narrows back to: cuOpt's
// `get_max_var_threshold` as a distance.  At least one, so that a twin is
// always similar: at one integer column cuOpt's threshold of 1 would call
// nothing similar.
int start_radius(int num_integers) {
    if (num_integers < 50) {
        return 1;
    }
    if (num_integers < 80) {
        return 2;
    }
    if (num_integers < 200) {
        return 4;
    }
    if (num_integers < 1000) {
        return 8;
    }
    return 10;
}

}  // namespace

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
    // Hashes and distances were measured under the old mask.
    assert(mode_ == RadiusMode::kOff || entries_.empty());
    integer_mask_.swap(next);  // the old mask is released after the lock
    radius_ = start_radius(static_cast<int>(integer_mask_->index.size()));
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

// Whether `obj` is close enough to `best` for the diversity path: a fraction
// of |best|, floored to avoid a discontinuous jump near zero.
bool in_diversity_band(double obj, double best) {
    return std::abs(obj - best) <=
           std::max(kDiversityObjTolerance * std::abs(best), kDiversityObjTolerance * 1e-6);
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

bool all_finite(const std::vector<double>& x) {
    return std::ranges::all_of(x, [](double v) { return std::isfinite(v); });
}

// A 64-bit hash of the rounded integer columns.  Two points whose integer
// parts differ hash alike with probability about 2^-64, when the second is
// refused as if it were a twin.
std::uint64_t hash_integers(const std::vector<int>& index, const std::vector<double>& x) {
    std::uint64_t h = 0;
    for (const int j : index) {
        if (std::cmp_greater_equal(j, x.size())) {
            break;  // ascending, as in `hamming_distance`
        }
        // `+ 0.0` takes a negative zero to a positive one.
        h = (h ^ std::bit_cast<std::uint64_t>(round_half_away(x[j]) + 0.0)) * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 32;
    }
    return h;
}

}  // namespace

// An offer's scan across its attempts, outside the lock: the entries it was
// taken over, and their distances.  `seen` keeps every entry measured alive
// alongside its distance, so its address cannot be reused by a new entry, and
// a rescan after the pool moved measures only entries it has not seen.
struct SolutionPool::Scan {
    // What the decision needs: only whether the offer has a twin, the diversity
    // rule's distances, or the radius rule's.
    enum class Kind { kTwin, kDiversity, kRadius };

    std::vector<EntryRef> entries;
    std::vector<std::pair<SolutionPtr, int>> seen;
    std::vector<int> dists;
    MaskPtr mask;
    MaskPtr stale_mask;  // a replaced mask, released after the unlock
    bool mask_changed = false;
    std::uint64_t generation = 0;
    bool scanned = false;
    Kind kind = Kind::kTwin;
    int radius = 0;              // kRadius
    bool unconditional = false;  // kRadius: no entry refuses the offer

    // Whether the entry just measured ends the scan: it decides the offer
    // whatever the rest measure.
    [[nodiscard]] bool ends_at(double obj, const EntryRef& ref, int num_integers) const {
        switch (kind) {
            case Kind::kTwin:
                return dists.back() == 0;
            case Kind::kDiversity:
                return !far_enough(dists.back(), num_integers);
            case Kind::kRadius:
                return dists.back() < radius && !unconditional &&
                       !clears_margin(obj, ref.objective);
        }
        return false;
    }

    // Entries are immutable, so a pointer seen before is the same vector and
    // its distance stands, under the same mask: a mask change empties `seen`.
    //
    // A twin scan asks only whether a distance is zero, so it stops counting
    // an entry at the first differing column (`kNonzeroUnmeasured`); a cached
    // unmeasured distance is counted if a later scan needs it.  A diversity
    // scan stops at the first entry the offer is too close to, and a radius
    // scan at the first similar entry it does not beat, so `dists` ends with
    // the entry that refuses the offer.
    void measure(double obj, const std::vector<double>& sol) {
        if (mask_changed) {
            seen.clear();
            stale_mask.reset();
            mask_changed = false;
        }
        const bool counted = kind != Kind::kTwin;
        const int num_integers = static_cast<int>(mask->index.size());
        dists.clear();
        for (const EntryRef& ref : entries) {
            auto hit = std::ranges::find(seen, ref.solution, &std::pair<SolutionPtr, int>::first);
            if (hit == seen.end() || (counted && hit->second == kNonzeroUnmeasured)) {
                int dist = 0;
                if (counted) {
                    dist = hamming_distance(mask->index, sol, *ref.solution);
                } else if (!same_integer_part(mask->index, sol, *ref.solution)) {
                    dist = kNonzeroUnmeasured;
                }
                if (hit == seen.end()) {
                    seen.emplace_back(ref.solution, dist);
                } else {
                    hit->second = dist;
                }
                dists.push_back(dist);
            } else {
                dists.push_back(hit->second);
            }
            if (ends_at(obj, ref, num_integers)) {
                break;
            }
        }
        scanned = true;
    }
};

SolutionPool::AddResult SolutionPool::try_add(double obj, const std::vector<double>& sol,
                                              int source) {
    MaskPtr mask;
    std::uint64_t hash = 0;
    if (refused_outright(obj, Admission::kPolicy, mask) || !all_finite(sol) ||
        refused_as_twin(obj, *mask, sol, hash)) {
        return {};
    }
    return decide(obj, std::make_shared<const std::vector<double>>(sol), source, Admission::kPolicy,
                  hash);
}

SolutionPool::AddResult SolutionPool::try_add(double obj, SolutionPtr sol, int source,
                                              Admission admission) {
    MaskPtr mask;
    std::uint64_t hash = 0;
    if (refused_outright(obj, admission, mask) || !all_finite(*sol) ||
        refused_as_twin(obj, *mask, *sol, hash)) {
        return {};
    }
    return decide(obj, std::move(sol), source, admission, hash);
}

// The refusals that need nothing of the point (#328): a non-finite objective
// (#174), and a full pool's dominated offer that no path below can admit.
// Everything else is decided under one later hold of the lock, so a pool that
// moves in between changes no verdict that matters: a refusal here is the one
// the pool would have given at this moment.
bool SolutionPool::refused_outright(double obj, Admission admission, MaskPtr& mask) {
    if (!std::isfinite(obj)) {
        return true;
    }
    std::scoped_lock lock(mtx_);
    mask = integer_mask_;
    if (admission == Admission::kAlways || entries_.empty() ||
        std::cmp_less(entries_.size(), capacity_) || obj < entries_.back().objective) {
        return false;
    }
    if (mode_ != RadiusMode::kOff) {
        return true;
    }
    // Without a mask a dominated offer has no diversity path to take.
    const double best = entries_.front().objective;
    return integer_mask_->index.empty() || !in_diversity_band(obj, best);
}

bool SolutionPool::hash_refuses(double obj, std::uint64_t hash) const {
    if (integer_mask_->index.empty() || !has_best_seen_ || clears_margin(obj, best_seen_)) {
        return false;
    }
    return std::ranges::any_of(entries_, [&](const EntryRef& e) {
        return hashes_[e.slot] == hash && !clears_margin(obj, e.objective);
    });
}

bool SolutionPool::same_integers(const std::vector<double>& a, const std::vector<double>& b) const {
    MaskPtr mask;
    {
        std::scoped_lock lock(mtx_);
        mask = integer_mask_;
    }
    return same_integer_part(mask->index, a, b);
}

bool SolutionPool::refused_as_twin(double obj, const IntegerColumns& mask,
                                   const std::vector<double>& sol, std::uint64_t& hash) {
    if (mode_ == RadiusMode::kOff) {
        return false;
    }
    hash = hash_integers(mask.index, sol);
    std::scoped_lock lock(mtx_);
    return hash_refuses(obj, hash);
}

int SolutionPool::take_slot(std::uint64_t hash, const Scan& scan) {
    const int slot = free_slots_.back();
    free_slots_.pop_back();
    const auto s = static_cast<size_t>(slot);
    const auto cap = static_cast<size_t>(capacity_);
    hashes_[s] = hash;
    // The scan's entries as they were before any eviction: a freed slot's row
    // is overwritten when it is next taken.
    for (size_t i = 0; i < scan.dists.size(); ++i) {
        const auto other = static_cast<size_t>(scan.entries[i].slot);
        distances_[(s * cap) + other] = scan.dists[i];
        distances_[(other * cap) + s] = scan.dists[i];
    }
    return slot;
}

bool SolutionPool::make_room(const std::vector<int>& dists, double obj, bool unconditional,
                             std::vector<SolutionPtr>& evicted) {
    const auto first = std::ranges::find_if(dists, [this](int d) { return d < radius_; });
    if (first != dists.end() && !unconditional &&
        !clears_margin(obj, entries_[first - dists.begin()].objective)) {
        return false;
    }
    // The best entry goes only to an offer that beats it.
    const std::ptrdiff_t keep = obj < entries_.front().objective ? 0 : 1;
    for (std::ptrdiff_t idx = std::ssize(entries_) - 1; idx >= keep; --idx) {
        if (dists[idx] < radius_) {
            drop(idx, evicted);
        }
    }
    if (!std::cmp_less(entries_.size(), capacity_)) {
        drop(std::ssize(entries_) - 1, evicted);
    }
    return true;
}

void SolutionPool::adapt_radius(int keep_slot, std::vector<SolutionPtr>& evicted) {
    const auto cap = static_cast<size_t>(capacity_);
    const int num_integers = static_cast<int>(integer_mask_->index.size());
    const int keep = std::max(kRadiusKeepMin, capacity_ / 4);
    if (!evicted.empty() && std::cmp_less(entries_.size(), keep)) {
        const int narrower = std::max(start_radius(num_integers), radius_ / kRadiusStep);
        narrowed_ += static_cast<int>(narrower < radius_);
        radius_ = narrower;
        return;
    }
    const int wider = std::min(radius_ * kRadiusStep, num_integers / 2);
    if (wider <= radius_ ||
        static_cast<double>(entries_.size()) <= kRadiusWidenFill * static_cast<double>(cap)) {
        return;
    }
    // The members `wider` leaves, by slot: best first, the kept incumbent
    // right after the best.
    kept_.assign(1, entries_.front().slot);
    if (keep_slot >= 0 && keep_slot != kept_.front()) {
        kept_.push_back(keep_slot);
    }
    for (const EntryRef& entry : entries_) {
        const auto row = static_cast<size_t>(entry.slot) * cap;
        if (std::ranges::none_of(kept_, [&](int k) {
                return k == entry.slot || distances_[row + static_cast<size_t>(k)] < wider;
            })) {
            kept_.push_back(entry.slot);
        }
    }
    if (std::cmp_less(kept_.size(), keep)) {
        return;
    }
    radius_ = wider;
    ++widened_;
    for (std::ptrdiff_t idx = std::ssize(entries_) - 1; idx >= 0; --idx) {
        if (!std::ranges::contains(kept_, entries_[idx].slot)) {
            drop(idx, evicted);
        }
    }
}

void SolutionPool::drop(std::ptrdiff_t idx, std::vector<SolutionPtr>& evicted) {
    if (mode_ != RadiusMode::kOff) {
        free_slots_.push_back(entries_[idx].slot);
    }
    evicted.push_back(std::move(entries_[idx].solution));
    entries_.erase(entries_.begin() + idx);
}

// Cognitive complexity over the threshold.  Kept whole because capacity, dominance, twin
// and diversity replacement are one decision, taken at one hold of the pool spin-lock: the
// scan alone leaves the lock, and the loop around it exists to re-take that one
// decision when the pool moved during the scan.  Splitting the decision would thread the
// lock and the scan's state through helpers.  Not a hot path for the lock's sake: the
// argument is lock scope, not throughput.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
SolutionPool::AddResult SolutionPool::decide(double obj, SolutionPtr sol, int source,
                                             Admission admission, std::uint64_t hash) {
    const bool always = admission == Admission::kAlways;
    // Pointers whose last reference this call drops (evicted entries, the
    // scan's snapshot) are destroyed at return, after the lock: freeing a
    // large vector is not work to do while peers spin.  Sized here so nothing
    // under the lock allocates.
    const auto cap = static_cast<size_t>(std::max(capacity_, 0));
    std::vector<SolutionPtr> evicted;
    evicted.reserve(mode_ != RadiusMode::kOff ? cap + 1 : 1);
    Scan scan;
    scan.entries.reserve(cap);
    scan.dists.reserve(cap);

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
            // A *watermark* and not `entries_.front()`.  Neither admission
            // rule evicts the front entry for a point that does not beat it,
            // so the front is monotone too and `SolutionSink::best_objective`
            // never loosens.  The watermark keeps #116's gate independent of
            // that anyway, since a non-monotone best would call the next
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
            int slot = -1;
            auto insert_sorted = [&] {
                if (mode_ != RadiusMode::kOff) {
                    slot = take_slot(hash, scan);
                }
                // NOLINTNEXTLINE(modernize-use-ranges)
                auto pos = std::lower_bound(entries_.begin(), entries_.end(), obj, cmp);
                entries_.insert(pos, EntryRef{obj, source, std::move(sol), slot});
                result.accepted = true;
            };
            // Evict entry `idx` for the offer.
            auto replace = [&](std::ptrdiff_t idx) {
                drop(idx, evicted);
                insert_sorted();
            };

            const bool full = !std::cmp_less(entries_.size(), capacity_);
            // Full and not beating the worst entry: only the diversity path
            // can admit it.
            const bool dominated = full && !entries_.empty() && !(obj < entries_.back().objective);
            // Without a mask there are no integer columns to compare, so
            // neither the twin rule nor the diversity path applies.
            const bool masked = !integer_mask_->index.empty() && !entries_.empty();
            const bool in_band = !dominated || (mode_ == RadiusMode::kOff &&
                                                in_diversity_band(obj, entries_.front().objective));

            if (!masked) {
                if (!full) {
                    insert_sorted();
                } else if (!dominated || always) {
                    // Standard path: improves on worst — replace worst.
                    replace(std::ssize(entries_) - 1);
                }
            } else if ((dominated && !in_band && !always) ||
                       (mode_ != RadiusMode::kOff && hash_refuses(obj, hash))) {
                // Refused without a scan: no path below can admit it (a twin
                // by hash only if a peer added it after `refused_as_twin`).
            } else if (scan.scanned && scan.generation == generation_) {
                // The scan describes these very entries: decide.
                if (mode_ != RadiusMode::kOff) {
                    if (make_room(scan.dists, obj, always || result.improved_best, evicted)) {
                        insert_sorted();
                    } else {
                        result.crowded = true;
                    }
                } else if (const auto twin = std::ranges::find(scan.dists, 0);
                           twin != scan.dists.end()) {
                    // The twin rule (#204), on every path: an offer whose
                    // integer part matches an entry's replaces that entry if
                    // it is better by more than `kImprovementObjMargin`, and
                    // is refused otherwise, so copies of one integer
                    // assignment cannot fill the slots.  It only ever
                    // replaces an entry with a better one, so the front stays
                    // monotone (see the watermark).  A diversity scan's
                    // `dists` may be a prefix ending at the first entry too
                    // close to the offer; a twin past it cannot matter, since
                    // a dominated offer never clears the margin against an
                    // entry it does not beat and the diversity verdict
                    // refuses it anyway.
                    const auto idx = twin - scan.dists.begin();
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
                        diversity_victim(scan.dists, static_cast<int>(integer_mask_->index.size()));
                    if (victim > 0) {
                        // Replace the most similar entry other than the best:
                        // the front must stay monotone (see the watermark).
                        replace(victim);
                    }
                }
            } else {
                // Measure outside the lock, then decide again.  The radius
                // rule and a dominated offer's diversity rule need distances;
                // any other offer only whether it has a twin.
                scan.entries.assign(entries_.begin(), entries_.end());
                if (scan.mask != integer_mask_) {
                    // Distances measured under another mask do not
                    // stand: `seen` is emptied after the unlock.
                    scan.stale_mask = std::exchange(scan.mask, integer_mask_);
                    scan.mask_changed = true;
                }
                // An incumbent is never judged on diversity: only its twin
                // matters there.
                if (mode_ != RadiusMode::kOff) {
                    scan.kind = Scan::Kind::kRadius;
                } else {
                    scan.kind = dominated && !always ? Scan::Kind::kDiversity : Scan::Kind::kTwin;
                }
                scan.radius = radius_;
                scan.unconditional = always || result.improved_best;
                scan.generation = generation_;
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
                if (mode_ == RadiusMode::kAdaptive && masked) {
                    // An incumbent survives the radius it triggers.
                    adapt_radius(always || result.improved_best ? slot : -1, evicted);
                    result.accepted = std::ranges::contains(entries_, slot, &EntryRef::slot);
                    result.crowded = !result.accepted;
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

        if (scan.seen.capacity() == 0) {
            scan.seen.reserve(cap);  // here, so an offer that never scans never allocates it
        }
        scan.measure(obj, *sol);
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

SolutionPool::Diversity SolutionPool::diversity() {
    std::vector<EntryRef> refs;
    refs.reserve(static_cast<size_t>(std::max(capacity_, 0)));
    MaskPtr mask;
    Diversity spread{.capacity = capacity_, .mode = mode_};
    long long total = 0;
    long long pairs = 0;
    bool stored = false;
    {
        std::scoped_lock lock(mtx_);
        refs.assign(entries_.begin(), entries_.end());
        mask = integer_mask_;
        spread.num_integers = static_cast<int>(mask->index.size());
        if (mode_ != RadiusMode::kOff) {
            spread.radius = radius_;
            spread.widened = widened_;
            spread.narrowed = narrowed_;
        }
        // With a radius every pair's distance is on record.  Without an
        // integer column none is measured, and all are zero.
        stored = mode_ != RadiusMode::kOff && spread.num_integers > 0;
        const auto cap = static_cast<size_t>(std::max(capacity_, 0));
        for (size_t i = 0; stored && i < refs.size(); ++i) {
            for (size_t j = i + 1; j < refs.size(); ++j) {
                total += distances_[(static_cast<size_t>(refs[i].slot) * cap) +
                                    static_cast<size_t>(refs[j].slot)];
                ++pairs;
            }
        }
    }
    spread.members = static_cast<int>(refs.size());
    for (size_t i = 0; !stored && i < refs.size(); ++i) {
        for (size_t j = i + 1; j < refs.size(); ++j) {
            total += hamming_distance(mask->index, *refs[i].solution, *refs[j].solution);
            ++pairs;
        }
    }
    if (pairs > 0) {
        spread.mean_distance = static_cast<double>(total) / static_cast<double>(pairs);
    }
    return spread;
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
