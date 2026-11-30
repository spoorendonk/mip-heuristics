// SolutionPool's pointer entries (#180): the overload equivalence, the
// lifetime of a handed-out pointer, and concurrent use.  Needs nothing of
// HiGHS but the spin-lock header, so `mip_heuristics_pool_tsan_tests` builds
// this file alone with `src/solution_pool.cpp` under ThreadSanitizer.

#include "rng.h"
#include "solution_pool.h"

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ios>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <thread>
#include <utility>
#include <vector>

// Source tags.  Any ints do: the pool stores them and compares nothing.
constexpr int kSourceA = 1;
constexpr int kSourceB = 2;
constexpr int kSourceC = 3;

namespace {

// A random offer stream built to exercise every admission path: a small
// pool, objectives in a narrow band so the diversity tolerance admits
// dominated offers, and binary columns so their Hamming distances vary.
struct Offer {
    double obj;
    std::vector<double> sol;
};

std::vector<Offer> make_offers(int count, int ncol, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<Offer> offers;
    offers.reserve(count);
    for (int i = 0; i < count; ++i) {
        Offer offer{std::uniform_real_distribution<double>(100.0, 108.0)(rng),
                    std::vector<double>(ncol)};
        for (auto& v : offer.sol) {
            v = static_cast<double>(std::uniform_int_distribution<int>(0, 1)(rng));
        }
        offers.push_back(std::move(offer));
    }
    return offers;
}

}  // namespace

TEST_CASE("SolutionPool: the pointer try_add decides every offer as the vector one does",
          "[pool]") {
    constexpr int kNcol = 40;
    const auto offers = make_offers(/*count=*/400, kNcol, /*seed=*/7);

    SolutionPool by_ref(/*capacity=*/4);
    SolutionPool by_ptr(/*capacity=*/4);
    by_ref.set_integer_mask(std::vector<bool>(kNcol, true));
    by_ptr.set_integer_mask(std::vector<bool>(kNcol, true));

    int diversity_admissions = 0;
    for (const auto& offer : offers) {
        const double worst_before = by_ref.size() == 4 ? by_ref.sorted_entries().back().objective
                                                       : std::numeric_limits<double>::infinity();
        const auto a = by_ref.try_add(offer.obj, offer.sol, kSourceA);
        const auto b = by_ptr.try_add(
            offer.obj, std::make_shared<const std::vector<double>>(offer.sol), kSourceA);
        REQUIRE(a.accepted == b.accepted);
        REQUIRE(a.improved_best == b.improved_best);
        if (a.accepted && offer.obj >= worst_before) {
            ++diversity_admissions;
        }
    }
    // The stream must actually reach the path the scan outside the lock
    // changed, or the comparison above proves nothing about it.
    REQUIRE(diversity_admissions > 0);

    const auto ea = by_ref.sorted_entries();
    const auto eb = by_ptr.sorted_entries();
    REQUIRE(ea.size() == eb.size());
    for (size_t i = 0; i < ea.size(); ++i) {
        REQUIRE(ea[i].objective == eb[i].objective);
        REQUIRE(ea[i].source == eb[i].source);
        REQUIRE(ea[i].solution == eb[i].solution);
    }

    // Same entries and the same RNG state give the same restart draws.
    Rng ra(11);
    Rng rb(11);
    std::vector<double> out_a;
    std::vector<double> out_b;
    for (int i = 0; i < 200; ++i) {
        REQUIRE(by_ref.get_restart(ra, out_a));
        REQUIRE(by_ptr.get_restart(rb, out_b));
        REQUIRE(out_a == out_b);
    }
}

TEST_CASE("SolutionPool: an entry_refs pointer outlives the entry's eviction", "[pool]") {
    SolutionPool pool(/*capacity=*/2);
    REQUIRE(pool.try_add(10.0, {1.0, 2.0}, kSourceA).accepted);
    REQUIRE(pool.try_add(20.0, {3.0, 4.0}, kSourceB).accepted);

    std::vector<SolutionPool::EntryRef> refs;
    pool.entry_refs(refs);
    REQUIRE(refs.size() == 2);
    REQUIRE(refs[0].objective == 10.0);
    REQUIRE(refs[1].objective == 20.0);
    REQUIRE(refs[1].source == kSourceB);
    const SolutionPool::SolutionPtr held = refs[1].solution;

    // Both better than 20: the obj-20 entry is evicted on the first.
    REQUIRE(pool.try_add(5.0, {5.0, 6.0}, kSourceC).accepted);
    REQUIRE(pool.try_add(1.0, {7.0, 8.0}, kSourceC).accepted);
    for (const auto& entry : pool.sorted_entries()) {
        REQUIRE(entry.objective != 20.0);
    }
    REQUIRE(*held == std::vector<double>{3.0, 4.0});

    // A refill reuses `refs`' capacity and replaces its contents.
    const auto* storage = refs.data();
    pool.entry_refs(refs);
    REQUIRE(refs.data() == storage);
    REQUIRE(refs.size() == 2);
    REQUIRE(refs[0].objective == 1.0);
    REQUIRE(*refs[0].solution == std::vector<double>{7.0, 8.0});
}

TEST_CASE("SolutionPool: a non-finite objective or point is refused", "[pool]") {
    // #174: a NaN objective used to be admitted and ranked like any other.
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    SolutionPool pool(/*capacity=*/4);
    for (const double obj : {kNan, kInf, -kInf}) {
        const auto r = pool.try_add(obj, {1.0, 2.0}, kSourceA);
        REQUIRE_FALSE(r.accepted);
        REQUIRE_FALSE(r.improved_best);
    }
    for (const double v : {kNan, kInf, -kInf}) {
        const auto r = pool.try_add(1.0, {v, 2.0}, kSourceA);
        REQUIRE_FALSE(r.accepted);
        REQUIRE_FALSE(r.improved_best);
    }
    REQUIRE(pool.sorted_entries().empty());
    REQUIRE_FALSE(pool.snapshot().has_solution);

    // A finite offer after them is the pool's first.
    const auto r = pool.try_add(3.0, {1.0, 2.0}, kSourceA);
    REQUIRE(r.accepted);
    REQUIRE(r.improved_best);
}

// Also run under ThreadSanitizer by `mip_heuristics_pool_tsan_tests`.
TEST_CASE("SolutionPool: concurrent offers, reads and restarts on pointer entries",
          "[pool][thread-safety]") {
    constexpr int kNcol = 32;
    const RadiusMode mode = GENERATE(RadiusMode::kOff, RadiusMode::kAdaptive);
    SolutionPool pool(/*capacity=*/6, mode);
    pool.set_integer_mask(std::vector<bool>(kNcol, true));

    constexpr int kNumThreads = 4;
    constexpr int kOpsPerThread = 300;
    // Catch2 assertions are not thread-safe: workers count what they see,
    // and the test asserts on the count after the join.
    std::atomic<int> violations{0};
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
        threads.emplace_back([&pool, &violations, t]() {
            auto check = [&](bool ok) {
                if (!ok) {
                    violations.fetch_add(1, std::memory_order_relaxed);
                }
            };
            const auto offers = make_offers(kOpsPerThread, kNcol, 100 + t);
            Rng rng(42 + t);
            std::vector<SolutionPool::EntryRef> refs;
            std::vector<double> buf;
            for (const auto& offer : offers) {
                if (t % 2 == 0) {
                    static_cast<void>(pool.try_add(offer.obj, offer.sol, kSourceA));
                } else {
                    static_cast<void>(pool.try_add(
                        offer.obj, std::make_shared<const std::vector<double>>(offer.sol),
                        kSourceB));
                }
                pool.entry_refs(refs);
                for (size_t i = 1; i < refs.size(); ++i) {
                    check(refs[i - 1].objective <= refs[i].objective);
                }
                for (const auto& ref : refs) {
                    check(ref.solution->size() == static_cast<size_t>(kNcol));
                }
                if (pool.copy_best(buf)) {
                    check(buf.size() == static_cast<size_t>(kNcol));
                }
                if (pool.get_restart(rng, buf)) {
                    check(buf.size() == static_cast<size_t>(kNcol));
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    REQUIRE(violations.load() == 0);

    const auto entries = pool.sorted_entries();
    REQUIRE((mode == RadiusMode::kOff ? entries.size() == 6 : !entries.empty()));
    for (size_t i = 1; i < entries.size(); ++i) {
        REQUIRE(entries[i - 1].objective <= entries[i].objective);
    }
}

// ── The scan outside the lock, re-decided when the pool moved under it ──

namespace {

constexpr int kRedecideNcol = 20;

// Three entries and an offer built so the offer is dominated (it ties the
// worst), sits within the diversity tolerance of the best, and is two
// columns from the best and far from the rest: under an all-integer mask it
// is diverse enough to be admitted.
void seed_three(SolutionPool& pool) {
    std::vector<double> best(kRedecideNcol, 0.0);
    std::vector<double> mid(kRedecideNcol, 1.0);
    std::vector<double> worst(kRedecideNcol, 1.0);
    // Off `mid` in a column every mask in these tests marks integer, so the
    // two are never twins (#204).
    worst[kRedecideNcol - 1] = 0.0;
    REQUIRE(pool.try_add(100.0, best, kSourceA).accepted);
    REQUIRE(pool.try_add(101.0, mid, kSourceA).accepted);
    REQUIRE(pool.try_add(102.0, worst, kSourceA).accepted);
}

std::vector<double> near_best_offer() {
    std::vector<double> offer(kRedecideNcol, 0.0);
    offer[0] = 1.0;
    offer[1] = 1.0;
    return offer;
}

void require_same_pool(SolutionPool& a, SolutionPool& b) {
    const auto ea = a.sorted_entries();
    const auto eb = b.sorted_entries();
    REQUIRE(ea.size() == eb.size());
    for (size_t i = 0; i < ea.size(); ++i) {
        REQUIRE(ea[i].objective == eb[i].objective);
        REQUIRE(ea[i].source == eb[i].source);
        REQUIRE(ea[i].solution == eb[i].solution);
    }
}

}  // namespace

TEST_CASE("SolutionPool: a mask changed mid-scan is decided under the new mask", "[pool]") {
    // The mask the offer ends up judged under marks only the columns where
    // it agrees with the best entry, so it is no longer diverse.  Distances
    // measured under the old mask must not be reused against the new one.
    std::vector<bool> narrow(kRedecideNcol, true);
    narrow[0] = false;
    narrow[1] = false;

    SolutionPool pool(/*capacity=*/3);
    pool.set_integer_mask(std::vector<bool>(kRedecideNcol, true));
    seed_three(pool);
    int hook_calls = 0;
    pool.set_scan_hook_for_test([&] {
        if (hook_calls++ == 0) {
            pool.set_integer_mask(narrow);
        }
    });
    const auto moved = pool.try_add(102.0, near_best_offer(), kSourceB);
    REQUIRE(hook_calls == 2);  // scanned, then rescanned under the new mask

    // One hold of the lock in the final state decides it this way.
    SolutionPool reference(/*capacity=*/3);
    reference.set_integer_mask(narrow);
    seed_three(reference);
    const auto direct = reference.try_add(102.0, near_best_offer(), kSourceB);

    REQUIRE_FALSE(direct.accepted);
    REQUIRE(moved.accepted == direct.accepted);
    REQUIRE(moved.improved_best == direct.improved_best);
    require_same_pool(pool, reference);
}

TEST_CASE("SolutionPool: entries changed mid-scan are rescanned before the decision", "[pool]") {
    // A peer's solution lands during the scan: the offer's own vector, at
    // an objective inside the diversity band.  The decision must then go
    // through a rescan against the entries as they now stand, where the
    // offer duplicates the new best and is refused.  Applying the first
    // scan's distances to the new entries instead admits it (they say it is
    // two columns from its nearest entry) and evicts by a stale index.
    SolutionPool pool(/*capacity=*/3);
    pool.set_integer_mask(std::vector<bool>(kRedecideNcol, true));
    seed_three(pool);
    int hook_calls = 0;
    pool.set_scan_hook_for_test([&] {
        if (hook_calls++ == 0) {
            REQUIRE(pool.try_add(99.5, near_best_offer(), kSourceC).accepted);
        }
    });
    const auto moved = pool.try_add(102.0, near_best_offer(), kSourceB);
    // Scanned; the peer's own twin scan; rescanned against the new entries.
    REQUIRE(hook_calls == 3);

    SolutionPool reference(/*capacity=*/3);
    reference.set_integer_mask(std::vector<bool>(kRedecideNcol, true));
    seed_three(reference);
    REQUIRE(reference.try_add(99.5, near_best_offer(), kSourceC).accepted);
    const auto direct = reference.try_add(102.0, near_best_offer(), kSourceB);

    REQUIRE_FALSE(direct.accepted);
    REQUIRE(moved.accepted == direct.accepted);
    REQUIRE(moved.improved_best == direct.improved_best);
    require_same_pool(pool, reference);

    // Without the move, the same offer is admitted: the first scan's verdict.
    SolutionPool unmoved(/*capacity=*/3);
    unmoved.set_integer_mask(std::vector<bool>(kRedecideNcol, true));
    seed_three(unmoved);
    REQUIRE(unmoved.try_add(102.0, near_best_offer(), kSourceB).accepted);
}

TEST_CASE("SolutionPool: a best-only restart is the best entry, drawing nothing", "[pool]") {
    SolutionPool pool(/*capacity=*/4);
    std::vector<double> out;
    Rng rng(7);
    REQUIRE_FALSE(pool.get_restart(rng, out, SolutionPool::RestartPolicy::kBestOnly));
    REQUIRE(pool.try_add(20.0, {0.0, 1.0, 0.0}, kSourceA).accepted);
    REQUIRE(pool.try_add(10.0, {1.0, 1.0, 0.0}, kSourceB).accepted);
    REQUIRE(pool.try_add(30.0, {0.0, 0.0, 1.0}, kSourceC).accepted);

    Rng untouched = rng;
    for (int i = 0; i < 50; ++i) {
        REQUIRE(pool.get_restart(rng, out, SolutionPool::RestartPolicy::kBestOnly));
        REQUIRE(out == std::vector<double>{1.0, 1.0, 0.0});
    }
    REQUIRE(rng() == untouched());  // the same stream: nothing was drawn
    // A new best is what the next restart draws.
    REQUIRE(pool.try_add(5.0, {1.0, 0.0, 1.0}, kSourceA).accepted);
    REQUIRE(pool.get_restart(rng, out, SolutionPool::RestartPolicy::kBestOnly));
    REQUIRE(out == std::vector<double>{1.0, 0.0, 1.0});
}

namespace {

// The diversity rule as it stood before #195 made the scan fast, kept here
// as the reference the pool is held to: every entry measured, `std::round`
// on every column the flag array marks.  The twin rule (#204) the same way,
// ahead of every other path: the first entry at distance zero decides, and
// an offer moving the best-ever watermark replaces it.
class ReferencePool {
public:
    ReferencePool(int capacity, std::vector<bool> mask)
        : capacity_(capacity), mask_(std::move(mask)) {
        for (const bool b : mask_) {
            num_integers_ += b ? 1 : 0;
        }
    }

    bool try_add(double obj, const std::vector<double>& sol) {
        if (num_integers_ > 0) {
            for (int idx = 0; std::cmp_less(idx, entries_.size()); ++idx) {
                if (distance(sol, entries_[idx].second) != 0) {
                    continue;
                }
                const double twin = entries_[idx].first;
                if (obj < twin - (kImprovementObjMargin * std::max(1.0, std::abs(twin))) ||
                    improves_best(obj)) {
                    ++twin_replaces_;
                    entries_.erase(entries_.begin() + idx);
                    insert(obj, sol);
                    return true;
                }
                ++twin_refusals_;
                return false;
            }
        }
        if (std::cmp_less(entries_.size(), capacity_)) {
            insert(obj, sol);
            return true;
        }
        if (obj < entries_.back().first) {
            entries_.pop_back();
            insert(obj, sol);
            return true;
        }
        const double best = entries_.front().first;
        if (num_integers_ == 0 ||
            std::abs(obj - best) >
                std::max(kDiversityObjTolerance * std::abs(best), kDiversityObjTolerance * 1e-6)) {
            return false;
        }
        ++diversity_offers_;
        int min_dist = std::numeric_limits<int>::max();
        int evict_dist = std::numeric_limits<int>::max();
        int victim = -1;
        for (int idx = 0; std::cmp_less(idx, entries_.size()); ++idx) {
            const int dist = distance(sol, entries_[idx].second);
            min_dist = std::min(min_dist, dist);
            if (idx > 0 && dist < evict_dist) {
                evict_dist = dist;
                victim = idx;
            }
        }
        if (static_cast<double>(min_dist) / num_integers_ < kDiversityMinHammingFrac ||
            victim <= 0) {
            return false;
        }
        ++diversity_accepts_;
        entries_.erase(entries_.begin() + victim);
        insert(obj, sol);
        return true;
    }

    [[nodiscard]] int diversity_offers() const { return diversity_offers_; }
    [[nodiscard]] int diversity_accepts() const { return diversity_accepts_; }
    [[nodiscard]] int twin_replaces() const { return twin_replaces_; }
    [[nodiscard]] int twin_refusals() const { return twin_refusals_; }

    [[nodiscard]] const std::vector<std::pair<double, std::vector<double>>>& entries() const {
        return entries_;
    }

private:
    [[nodiscard]] int distance(const std::vector<double>& a, const std::vector<double>& b) const {
        int dist = 0;
        for (int j = 0; std::cmp_less(j, a.size()); ++j) {
            if (mask_[j] && std::round(a[j]) != std::round(b[j])) {
                ++dist;
            }
        }
        return dist;
    }

    [[nodiscard]] bool improves_best(double obj) const {
        return best_seen_ == std::numeric_limits<double>::infinity() ||
               obj < best_seen_ - (kImprovementObjMargin * std::max(1.0, std::abs(best_seen_)));
    }

    void insert(double obj, const std::vector<double>& sol) {
        if (improves_best(obj)) {
            best_seen_ = obj;
        }
        // NOLINTNEXTLINE(modernize-use-ranges)
        auto pos = std::lower_bound(entries_.begin(), entries_.end(), obj,
                                    [](const auto& e, double v) { return e.first < v; });
        entries_.insert(pos, {obj, sol});
    }

    int capacity_;
    std::vector<bool> mask_;
    int num_integers_ = 0;
    int diversity_offers_ = 0;
    int diversity_accepts_ = 0;
    int twin_replaces_ = 0;
    double best_seen_ = std::numeric_limits<double>::infinity();
    int twin_refusals_ = 0;
    std::vector<std::pair<double, std::vector<double>>> entries_;
};

}  // namespace

TEST_CASE("SolutionPool: the diversity scan decides every offer as the full std::round scan does",
          "[pool]") {
    // Mixed columns, a third continuous, and values on and off the rounding
    // ties, negative ones included, so the distances depend on how a value
    // rounds and on which columns count; objectives in a band narrow enough
    // that most offers take the diversity path, where the scan stops at the
    // first entry too close to the offer.  Sixty integer columns, so the
    // diversity threshold is three: an offer one or two columns from an
    // entry is refused by the diversity rule, not by the twin rule (#204).
    constexpr int kNcol = 90;
    constexpr int kOffers = 3000;
    std::vector<bool> mask(kNcol);
    for (int j = 0; j < kNcol; ++j) {
        mask[j] = j % 3 != 1;
    }
    const std::vector<double> values = {
        -2.5, -1.5, -1.0, -0.5, -0.49999999999999994, -0.0, 0.0, 0.3, 0.5,
        0.7,  1.0,  1.5,  2.5,  0.49999999999999994};
    Rng rng(11);
    auto pick_value = [&] {
        return values[std::uniform_int_distribution<size_t>(0, values.size() - 1)(rng)];
    };
    // Offers are a few bank vectors with a column or two redrawn, so they
    // sit near the entries and the scan refuses as well as admits.
    std::vector<std::vector<double>> bank(4, std::vector<double>(kNcol));
    for (auto& base : bank) {
        std::ranges::generate(base, pick_value);
    }
    SolutionPool pool(/*capacity=*/5);
    pool.set_integer_mask(mask);
    ReferencePool reference(/*capacity=*/5, mask);
    for (int i = 0; i < kOffers; ++i) {
        const double obj = std::uniform_real_distribution<double>(100.0, 104.0)(rng);
        std::vector<double> sol =
            bank[std::uniform_int_distribution<size_t>(0, bank.size() - 1)(rng)];
        for (auto& v : sol) {
            if (std::uniform_int_distribution<int>(0, kNcol - 1)(rng) == 0) {
                v = pick_value();
            }
        }
        const bool expected = reference.try_add(obj, sol);
        REQUIRE(pool.try_add(obj, sol, kSourceA).accepted == expected);
    }
    // Both diversity verdicts were reached, many times over.
    REQUIRE(reference.diversity_accepts() > 50);
    REQUIRE(reference.diversity_offers() - reference.diversity_accepts() > 50);
    INFO("twin replaces " << reference.twin_replaces() << ", refusals "
                          << reference.twin_refusals());
    REQUIRE(reference.twin_replaces() > 20);
    REQUIRE(reference.twin_refusals() > 20);
    const auto entries = pool.sorted_entries();
    REQUIRE(entries.size() == reference.entries().size());
    for (size_t i = 0; i < entries.size(); ++i) {
        REQUIRE(entries[i].objective == reference.entries()[i].first);
        REQUIRE(entries[i].solution == reference.entries()[i].second);
    }
}

TEST_CASE("SolutionPool: a column's Hamming term is std::round's verdict at every rounding edge",
          "[pool]") {
    // Twenty integer columns, so one differing column is exactly the 5%
    // diversity threshold.  The best entry and the offer agree everywhere
    // but column 0, where they hold `y` and `x`; the worst entry also
    // differs in column 19, so it is never the offer's nearest.  The offer,
    // inside the diversity band and not beating the worst, is admitted
    // exactly when `x` and `y` round apart.
    constexpr int kNcol = 21;  // the last column continuous
    std::vector<bool> mask(kNcol, true);
    mask.back() = false;
    const double big = 4503599627370496.0;  // 2^52
    const std::vector<double> values = {0.0,
                                        -0.0,
                                        0.49999999999999994,
                                        0.5,
                                        0.5000000000000001,
                                        -0.49999999999999994,
                                        -0.5,
                                        1.5,
                                        2.5,
                                        -2.5,
                                        1e-300,
                                        big - 0.5,
                                        big - 1.0,
                                        big,
                                        big + 2.0,
                                        -(big - 0.5),
                                        1e300,
                                        -1e300};
    for (const double x : values) {
        for (const double y : values) {
            SolutionPool pool(/*capacity=*/2);
            pool.set_integer_mask(mask);
            std::vector<double> best(kNcol, 0.0);
            best[0] = y;
            std::vector<double> worst = best;
            worst[19] = 7.0;
            REQUIRE(pool.try_add(1.0, best, kSourceA).accepted);
            REQUIRE(pool.try_add(1.05, worst, kSourceB).accepted);
            std::vector<double> offer = best;
            offer[0] = x;
            offer.back() = 3.25;  // continuous: never counted
            INFO("x = " << std::hexfloat << x << ", y = " << y);
            REQUIRE(pool.try_add(1.05, offer, kSourceC).accepted ==
                    (std::round(x) != std::round(y)));
        }
    }
}

// ── Twins: an offer matching an entry's integer part (#204) ──

namespace {

// Four integer columns and a continuous one.  `twin_of(k, c)` rounds to
// entry `k`'s integer part with continuous value `c`, so it differs from the
// entry's own vector and the pool can tell which one it holds.
constexpr int kTwinNcol = 5;

std::vector<double> integer_part(int k) {
    std::vector<double> sol(kTwinNcol, 0.0);
    for (int j = 0; j < kTwinNcol - 1; ++j) {
        sol[j] = static_cast<double>((k >> j) & 1);
    }
    return sol;
}

std::vector<double> twin_of(int k, double continuous) {
    auto sol = integer_part(k);
    sol[0] += 0.25;  // rounds to the same value
    sol.back() = continuous;
    return sol;
}

// Four integer columns, the last one continuous.
std::vector<bool> twin_mask() {
    std::vector<bool> mask(kTwinNcol, true);
    mask.back() = false;
    return mask;
}

}  // namespace

TEST_CASE("SolutionPool: a twin replaces its entry only if better by the margin, filling or full",
          "[pool]") {
    // Capacity 4: three entries is the filling path, four the full one.
    for (const int seeded : {3, 4}) {
        INFO("entries before the offer: " << seeded);
        // Entry k has objective 10 + k; the offers twin entry 1 (objective 11).
        auto seed = [&](SolutionPool& pool) {
            for (int k = 0; k < seeded; ++k) {
                REQUIRE(pool.try_add(10.0 + k, integer_part(k), kSourceA).accepted);
            }
        };

        SECTION("better by more than the margin: replaces the twin, not the worst") {
            SolutionPool pool(/*capacity=*/4);
            pool.set_integer_mask(twin_mask());
            seed(pool);
            const auto r = pool.try_add(10.5, twin_of(1, 7.0), kSourceB);
            REQUIRE(r.accepted);
            REQUIRE_FALSE(r.improved_best);
            const auto e = pool.sorted_entries();
            REQUIRE(std::cmp_equal(e.size(), seeded));
            REQUIRE(e[1].objective == 10.5);
            REQUIRE(e[1].source == kSourceB);
            REQUIRE(e[1].solution == twin_of(1, 7.0));
            for (const auto& entry : e) {
                REQUIRE(entry.objective != 11.0);  // the twin is gone
            }
            REQUIRE(e.back().objective == 10.0 + (seeded - 1));  // the worst stays
        }
        SECTION("a twin of the best that improves on it is a new best") {
            SolutionPool pool(/*capacity=*/4);
            pool.set_integer_mask(twin_mask());
            seed(pool);
            const auto r = pool.try_add(9.0, twin_of(0, 7.0), kSourceB);
            REQUIRE(r.accepted);
            REQUIRE(r.improved_best);
            const auto e = pool.sorted_entries();
            REQUIRE(std::cmp_equal(e.size(), seeded));
            REQUIRE(e[0].objective == 9.0);
            REQUIRE(e[1].objective == 11.0);
        }
        SECTION("equal, worse, within the margin or an ulp lower: refused") {
            SolutionPool pool(/*capacity=*/4);
            pool.set_integer_mask(twin_mask());
            seed(pool);
            const double within = 11.0 - (0.5 * kImprovementObjMargin * 11.0);
            for (const double obj :
                 {11.0, 11.5, within,
                  std::nextafter(11.0, -std::numeric_limits<double>::infinity())}) {
                INFO("obj = " << std::hexfloat << obj);
                const auto r = pool.try_add(obj, twin_of(1, 7.0), kSourceB);
                REQUIRE_FALSE(r.accepted);
                REQUIRE_FALSE(r.improved_best);
            }
            // Its own vector again, too.
            REQUIRE_FALSE(pool.try_add(11.0, integer_part(1), kSourceB).accepted);
            const auto e = pool.sorted_entries();
            REQUIRE(std::cmp_equal(e.size(), seeded));
            REQUIRE(e[1].objective == 11.0);
            REQUIRE(e[1].solution == integer_part(1));
        }
        SECTION("room in the pool, or beating its worst, does not admit a worse twin") {
            SolutionPool pool(/*capacity=*/4);
            pool.set_integer_mask(twin_mask());
            seed(pool);
            // 11.5 is worse than its twin (11) but better than the worst
            // entry of a full pool (13), and the filling pool has a slot.
            REQUIRE_FALSE(pool.try_add(11.5, twin_of(1, 7.0), kSourceB).accepted);
            const auto e = pool.sorted_entries();
            REQUIRE(std::cmp_equal(e.size(), seeded));
            REQUIRE(e.back().objective == 10.0 + (seeded - 1));
        }
    }
}

TEST_CASE("SolutionPool: a twin that moves the watermark replaces its entry", "[pool]") {
    // The watermark is 100; entry 1 sits below it by less than the margin
    // (1e-7 here), so it was kept without moving the watermark.  Its twin
    // at 100 - 1.2e-7 clears the margin against the watermark but not
    // against entry 1: it is an improvement, so it must be kept.
    SolutionPool pool(/*capacity=*/4);
    pool.set_integer_mask(twin_mask());
    REQUIRE(pool.try_add(100.0, integer_part(0), kSourceA).improved_best);
    const auto near = pool.try_add(100.0 - 5e-8, integer_part(1), kSourceA);
    REQUIRE(near.accepted);
    REQUIRE_FALSE(near.improved_best);
    const auto twin = pool.try_add(100.0 - 1.2e-7, twin_of(1, 7.0), kSourceB);
    REQUIRE(twin.accepted);
    REQUIRE(twin.improved_best);
    const auto e = pool.sorted_entries();
    REQUIRE(e.size() == 2);
    REQUIRE(e[0].solution == twin_of(1, 7.0));
}

TEST_CASE("SolutionPool: a pool without a mask keeps twins", "[pool]") {
    // No integer columns to compare: the twin rule does not apply.
    SolutionPool pool(/*capacity=*/3);
    REQUIRE(pool.try_add(10.0, integer_part(1), kSourceA).accepted);
    REQUIRE(pool.try_add(10.0, integer_part(1), kSourceA).accepted);
    REQUIRE(pool.try_add(11.0, integer_part(1), kSourceA).accepted);
    REQUIRE(pool.size() == 3);
}

// ── The diversity radius (#313) ──

namespace {

// 100 integer columns, so the radius starts at 4 and its ceiling is 50.
constexpr int kRadiusNcol = 100;

// Ones in the columns [first, first + count) of each block, zeros elsewhere.
struct Block {
    int first;
    int count;
};

std::vector<double> ones(const std::vector<Block>& blocks) {
    std::vector<double> x(kRadiusNcol, 0.0);
    for (const Block& b : blocks) {
        std::fill_n(x.begin() + b.first, b.count, 1.0);
    }
    return x;
}

SolutionPool::AddResult offer_incumbent(SolutionPool& pool, double obj,
                                        const std::vector<double>& x) {
    return pool.try_add(obj, std::make_shared<const std::vector<double>>(x), kSourceB,
                        SolutionPool::Admission::kAlways);
}

std::vector<double> objectives(SolutionPool& pool) {
    std::vector<double> objs;
    for (const auto& e : pool.sorted_entries()) {
        objs.push_back(e.objective);
    }
    return objs;
}

// Four bases 20 columns apart at objectives 100 to 103: cluster `c` holds
// ones in columns 20c to 20c + 9.
void add_bases(SolutionPool& pool) {
    for (int c = 0; c < 4; ++c) {
        REQUIRE(pool.try_add(100.0 + c, ones({{20 * c, 10}}), kSourceA).accepted);
    }
}

// Cluster `c`'s base with `extra` more ones: `extra` columns from its base.
std::vector<double> near_base(int c, int extra) {
    return ones({{20 * c, 10 + extra}});
}

}  // namespace

TEST_CASE("SolutionPool radius: a point within it of several members evicts all or is refused",
          "[pool][radius]") {
    SolutionPool pool(/*capacity=*/8, RadiusMode::kFixed);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    REQUIRE(pool.diversity().radius == 4);
    REQUIRE(pool.try_add(50.0, ones({{50, 20}}), kSourceA).accepted);
    // Six columns apart, and three from the zero vector each.
    REQUIRE(pool.try_add(100.0, ones({{0, 3}}), kSourceA).accepted);
    REQUIRE(pool.try_add(102.0, ones({{3, 3}}), kSourceA).accepted);
    // Better than one of the two only: the better one refuses it.
    REQUIRE_FALSE(pool.try_add(101.0, ones({}), kSourceA).accepted);
    // Better than the better one by less than the margin: refused as well.
    REQUIRE_FALSE(pool.try_add(100.0 - 5e-8, ones({}), kSourceA).accepted);
    REQUIRE(objectives(pool) == std::vector<double>{50.0, 100.0, 102.0});
    REQUIRE(pool.try_add(99.0, ones({}), kSourceA).accepted);
    REQUIRE(objectives(pool) == std::vector<double>{50.0, 99.0});
    // Exactly the radius away is not similar.
    REQUIRE(pool.try_add(98.0, ones({{0, 4}}), kSourceA).accepted);
    REQUIRE(objectives(pool) == std::vector<double>{50.0, 98.0, 99.0});
}

TEST_CASE("SolutionPool radius: an incumbent is admitted inside it and the best is kept",
          "[pool][radius]") {
    const RadiusMode mode = GENERATE(RadiusMode::kFixed, RadiusMode::kAdaptive);
    SolutionPool pool(/*capacity=*/8, mode);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    REQUIRE(pool.try_add(50.0, ones({{50, 20}}), kSourceA).accepted);
    REQUIRE(pool.try_add(100.0, ones({{0, 10}}), kSourceA).accepted);
    // One column from the member at 100, and worse.
    const auto near = ones({{0, 11}});
    REQUIRE_FALSE(pool.try_add(120.0, near, kSourceA).accepted);
    const auto added = offer_incumbent(pool, 120.0, near);
    REQUIRE(added.accepted);
    REQUIRE_FALSE(added.improved_best);
    REQUIRE(objectives(pool) == std::vector<double>{50.0, 120.0});
    // Its own twin is refused: the pool holds that point.
    REQUIRE_FALSE(offer_incumbent(pool, 120.0, near).accepted);
    // Near the best and worse than it: both stay.
    REQUIRE(offer_incumbent(pool, 60.0, ones({{50, 21}})).accepted);
    REQUIRE(objectives(pool) == std::vector<double>{50.0, 60.0, 120.0});
    // A point that moves the watermark evicts every similar member, the old
    // best among them.
    const auto better = pool.try_add(49.0, ones({{50, 22}}), kSourceA);
    REQUIRE(better.accepted);
    REQUIRE(better.improved_best);
    REQUIRE(objectives(pool) == std::vector<double>{49.0, 120.0});
    // A twin that moves it replaces its match.
    REQUIRE(pool.try_add(48.0, ones({{50, 22}}), kSourceA).improved_best);
    REQUIRE(objectives(pool) == std::vector<double>{48.0, 120.0});
}

TEST_CASE("SolutionPool radius: the best survives a full pool's always-admitted points",
          "[pool][radius]") {
    SolutionPool pool(/*capacity=*/4, RadiusMode::kFixed);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    add_bases(pool);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(offer_incumbent(pool, 200.0 + i, ones({{5 * i, 30}})).accepted);
        REQUIRE(pool.size() == 4);
        REQUIRE(pool.snapshot().best_objective == 100.0);
    }
    // A policy offer no better than the worst is refused.
    REQUIRE_FALSE(pool.try_add(500.0, ones({{90, 10}}), kSourceA).accepted);
}

TEST_CASE("SolutionPool radius: it widens, narrows and returns to its start", "[pool][radius]") {
    // Capacity 8: it widens at 7 members or more, and 4 must survive.
    SolutionPool pool(/*capacity=*/8, RadiusMode::kAdaptive);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    add_bases(pool);
    REQUIRE(pool.try_add(104.0, near_base(0, 5), kSourceA).accepted);
    REQUIRE(pool.try_add(105.0, near_base(1, 5), kSourceA).accepted);
    REQUIRE(pool.diversity().radius == 4);
    // The seventh: at radius 8 each cluster keeps its better member, so the
    // pool does not hold the offer that widened it.
    REQUIRE_FALSE(pool.try_add(106.0, near_base(2, 5), kSourceA).accepted);
    REQUIRE(pool.diversity().radius == 8);
    REQUIRE(objectives(pool) == std::vector<double>{100.0, 101.0, 102.0, 103.0});
    // Again, with members ten columns from their bases: 8 to 16.
    REQUIRE(pool.try_add(107.0, near_base(0, 10), kSourceA).accepted);
    REQUIRE(pool.try_add(108.0, near_base(1, 10), kSourceA).accepted);
    REQUIRE_FALSE(pool.try_add(109.0, near_base(2, 10), kSourceA).accepted);
    REQUIRE(pool.diversity().radius == 16);
    REQUIRE(objectives(pool) == std::vector<double>{100.0, 101.0, 102.0, 103.0});
    // The zero vector is ten columns from every base and better: it evicts
    // all four, and one member is fewer than four, so the radius halves.
    REQUIRE(pool.try_add(99.0, ones({}), kSourceA).accepted);
    REQUIRE(pool.size() == 1);
    REQUIRE(pool.diversity().radius == 8);
    REQUIRE(pool.try_add(98.0, ones({{0, 1}}), kSourceA).accepted);
    REQUIRE(pool.diversity().radius == 4);
    // At its start it narrows no further.
    REQUIRE(pool.try_add(97.0, ones({{0, 2}}), kSourceA).accepted);
    const auto spread = pool.diversity();
    REQUIRE(spread.radius == 4);
    REQUIRE(spread.widened == 2);
    REQUIRE(spread.narrowed == 2);
    REQUIRE(spread.members == 1);
}

// #432: what `crowded` says, and what it does not.
TEST_CASE("SolutionPool radius: crowded marks the radius's refusals alone", "[pool][radius]") {
    const auto unlimited = [] {
        auto pool = std::make_unique<SolutionPool>(/*capacity=*/8, RadiusMode::kFixed);
        pool->set_integer_mask(std::vector<bool>(kRadiusNcol, true));
        add_bases(*pool);
        return pool;
    };
    SECTION("a similar member it does not beat") {
        auto pool = unlimited();
        const auto added = pool->try_add(105.0, near_base(0, 2), kSourceA);
        REQUIRE_FALSE(added.accepted);
        REQUIRE(added.crowded);
    }
    SECTION("the widening it triggered") {
        SolutionPool pool(/*capacity=*/8, RadiusMode::kAdaptive);
        pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
        add_bases(pool);
        REQUIRE(pool.try_add(104.0, near_base(0, 5), kSourceA).accepted);
        REQUIRE(pool.try_add(105.0, near_base(1, 5), kSourceA).accepted);
        const auto added = pool.try_add(106.0, near_base(2, 5), kSourceA);
        REQUIRE(pool.diversity().radius == 8);
        REQUIRE_FALSE(added.accepted);
        REQUIRE(added.crowded);
    }
    SECTION("not a twin, not a non-finite point, not an admission") {
        auto pool = unlimited();
        REQUIRE_FALSE(pool->try_add(100.0, ones({{0, 10}}), kSourceA).crowded);
        auto x = near_base(0, 1);
        x[0] = std::numeric_limits<double>::quiet_NaN();
        REQUIRE_FALSE(pool->try_add(105.0, x, kSourceA).crowded);
        const auto added = pool->try_add(105.0, near_base(0, 5), kSourceA);
        REQUIRE(added.accepted);
        REQUIRE_FALSE(added.crowded);
    }
    SECTION("not a full pool's refusal on the objective") {
        auto pool = unlimited();
        for (int c = 0; c < 4; ++c) {
            REQUIRE(pool->try_add(200.0 + c, near_base(c, 5), kSourceA).accepted);
        }
        REQUIRE(pool->size() == 8);
        const auto added = pool->try_add(300.0, near_base(0, 2), kSourceA);
        REQUIRE_FALSE(added.accepted);
        REQUIRE_FALSE(added.crowded);
    }
    SECTION("not without a radius") {
        SolutionPool pool(/*capacity=*/8);
        pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
        REQUIRE(pool.try_add(100.0, ones({{0, 10}}), kSourceA).accepted);
        REQUIRE_FALSE(pool.try_add(110.0, ones({{0, 10}}), kSourceA).crowded);
        REQUIRE_FALSE(pool.try_add(105.0, near_base(0, 2), kSourceA).crowded);
    }
}

TEST_CASE("SolutionPool radius: a widening that would leave too few members is refused",
          "[pool][radius]") {
    const RadiusMode mode = GENERATE(RadiusMode::kFixed, RadiusMode::kAdaptive);
    SolutionPool pool(/*capacity=*/8, mode);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    // Pairwise six columns apart: at radius 8 only the best would survive.
    for (int i = 0; i < 8; ++i) {
        REQUIRE(pool.try_add(100.0 + i, ones({{3 * i, 3}}), kSourceA).accepted);
        const auto spread = pool.diversity();
        REQUIRE(spread.members == i + 1);
        REQUIRE(spread.radius == 4);
        REQUIRE(spread.mean_distance == (i > 0 ? 6.0 : 0.0));
    }
    REQUIRE(pool.diversity().widened == 0);
    // The normal rule goes on: a better point takes the worst one's place.
    REQUIRE(pool.try_add(90.0, ones({{24, 3}}), kSourceA).accepted);
    REQUIRE(pool.size() == 8);
    REQUIRE(pool.sorted_entries().back().objective == 106.0);
}

TEST_CASE("SolutionPool radius: an incumbent survives the widening it triggers", "[pool][radius]") {
    SolutionPool pool(/*capacity=*/8, RadiusMode::kAdaptive);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    add_bases(pool);
    REQUIRE(pool.try_add(104.0, near_base(0, 5), kSourceA).accepted);
    REQUIRE(pool.try_add(105.0, near_base(1, 5), kSourceA).accepted);
    // The worst point of the pool, similar to the base at 102 under the wider
    // radius: the base goes, not the incumbent.
    const auto added = offer_incumbent(pool, 106.0, near_base(2, 5));
    REQUIRE(added.accepted);
    REQUIRE_FALSE(added.improved_best);
    REQUIRE(pool.diversity().radius == 8);
    REQUIRE(objectives(pool) == std::vector<double>{100.0, 101.0, 103.0, 106.0});
}

TEST_CASE("SolutionPool radius: the ceiling is half the integer columns", "[pool][radius]") {
    // Six integer columns: the radius starts at 1 and stops at 3.  Continuous
    // columns count for nothing.
    SolutionPool pool(/*capacity=*/4, RadiusMode::kAdaptive);
    std::vector<bool> mask(20, false);
    std::fill_n(mask.begin(), 6, true);
    pool.set_integer_mask(mask);
    auto bits = [](unsigned value, double continuous) {
        std::vector<double> x(20, continuous);
        for (unsigned j = 0; j < 6; ++j) {
            x[j] = static_cast<double>((value >> j) & 1U);
        }
        return x;
    };
    // Pairwise four columns apart.
    REQUIRE(pool.try_add(1.0, bits(0b000000, 0.0), kSourceA).accepted);
    REQUIRE(pool.try_add(2.0, bits(0b001111, 1.0), kSourceA).accepted);
    REQUIRE(pool.try_add(3.0, bits(0b110011, 2.0), kSourceA).accepted);
    REQUIRE(pool.diversity().radius == 1);
    REQUIRE(pool.try_add(4.0, bits(0b111100, 3.0), kSourceA).accepted);
    REQUIRE(pool.diversity().radius == 2);
    REQUIRE_FALSE(offer_incumbent(pool, 5.0, bits(0b111100, 4.0)).accepted);
    // Each later admission is a step: 2 to 3, and then no further.
    for (const double obj : {3.5, 3.4, 3.3}) {
        REQUIRE(pool.try_add(obj, bits(0b111100, obj), kSourceA).accepted);
    }
    REQUIRE(pool.diversity().radius == 3);
    REQUIRE(pool.size() == 4);
    // A new mask starts over.
    SolutionPool fresh(/*capacity=*/4, RadiusMode::kAdaptive);
    fresh.set_integer_mask(std::vector<bool>(1000, true));
    REQUIRE(fresh.diversity().radius == 10);
    fresh.set_integer_mask(mask);
    REQUIRE(fresh.diversity().radius == 1);
}

TEST_CASE("SolutionPool radius: the same offers give the same members and radius",
          "[pool][radius]") {
    constexpr int kNcol = 60;
    const auto offers = make_offers(/*count=*/600, kNcol, /*seed=*/23);
    SolutionPool a(/*capacity=*/8, RadiusMode::kAdaptive);
    SolutionPool b(/*capacity=*/8, RadiusMode::kAdaptive);
    a.set_integer_mask(std::vector<bool>(kNcol, true));
    b.set_integer_mask(std::vector<bool>(kNcol, true));
    for (const auto& offer : offers) {
        const auto ra = a.try_add(offer.obj, offer.sol, kSourceA);
        const auto rb =
            b.try_add(offer.obj, std::make_shared<const std::vector<double>>(offer.sol), kSourceA);
        REQUIRE(ra.accepted == rb.accepted);
        REQUIRE(ra.improved_best == rb.improved_best);
        REQUIRE(ra.crowded == rb.crowded);
        REQUIRE(a.diversity().radius == b.diversity().radius);
    }
    require_same_pool(a, b);
    // The stream widened, and every pair of members is outside the radius.
    const auto spread = a.diversity();
    REQUIRE(spread.widened > 0);
    const auto entries = a.sorted_entries();
    REQUIRE(entries.size() >= 2);
    for (size_t i = 0; i < entries.size(); ++i) {
        for (size_t j = i + 1; j < entries.size(); ++j) {
            int dist = 0;
            for (int c = 0; c < kNcol; ++c) {
                dist += static_cast<int>(entries[i].solution[c] != entries[j].solution[c]);
            }
            REQUIRE(dist >= spread.radius);
        }
    }
}

TEST_CASE("SolutionPool radius: a twin is refused by its hash, without a scan", "[pool][radius]") {
    SolutionPool pool(/*capacity=*/8, RadiusMode::kFixed);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    add_bases(pool);
    int scans = 0;
    pool.set_scan_hook_for_test([&] { ++scans; });
    auto twin = ones({{20, 10}});
    REQUIRE_FALSE(pool.try_add(101.0, twin, kSourceA).accepted);
    // Within the rounding, and the sign of a zero, it is still the twin.
    twin[0] = -0.0;
    twin[20] = 1.0 - 1e-7;
    REQUIRE_FALSE(pool.try_add(101.5, twin, kSourceA).accepted);
    REQUIRE(scans == 0);
    // A better one is scanned, and replaces its match.
    REQUIRE(pool.try_add(100.5, twin, kSourceA).accepted);
    REQUIRE(scans == 1);
    REQUIRE(objectives(pool) == std::vector<double>{100.0, 100.5, 102.0, 103.0});
}

TEST_CASE("SolutionPool radius: an offer is decided under the radius as it stands",
          "[pool][radius]") {
    // A peer's admission widens the radius between the offer's scan and its
    // verdict: the offer, five columns from a base, was clear of it at 4.
    SolutionPool pool(/*capacity=*/8, RadiusMode::kAdaptive);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    add_bases(pool);
    REQUIRE(pool.try_add(104.0, near_base(0, 5), kSourceA).accepted);
    REQUIRE(pool.try_add(105.0, near_base(1, 5), kSourceA).accepted);
    bool moved = false;
    pool.set_scan_hook_for_test([&] {
        if (!std::exchange(moved, true)) {
            // Its own widening drops it: see the widening test.
            REQUIRE_FALSE(pool.try_add(106.0, near_base(2, 5), kSourceB).accepted);
        }
    });
    REQUIRE_FALSE(pool.try_add(107.0, near_base(3, 5), kSourceA).accepted);
    REQUIRE(moved);
    REQUIRE(pool.diversity().radius == 8);
    REQUIRE(objectives(pool) == std::vector<double>{100.0, 101.0, 102.0, 103.0});
}

// ── Refusals that read and allocate nothing (#328) ──

namespace {

// Allocations on this thread, counted by the replaced `operator new` below.
thread_local std::int64_t t_allocations = 0;

}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory)
void* operator new(std::size_t size) {
    ++t_allocations;
    if (void* p = std::malloc(size > 0 ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, std::size_t /*size*/) noexcept {
    std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory)

TEST_CASE("SolutionPool: a dominated offer out of band allocates nothing and is not read",
          "[pool]") {
    const RadiusMode mode = GENERATE(RadiusMode::kOff, RadiusMode::kFixed, RadiusMode::kAdaptive);
    SolutionPool pool(/*capacity=*/4, mode);
    pool.set_integer_mask(std::vector<bool>(kRadiusNcol, true));
    add_bases(pool);
    const auto point = ones({{80, 20}});
    const SolutionPool::SolutionPtr unread;  // reading it would crash

    const std::int64_t before = t_allocations;
    const bool by_ref = pool.try_add(1000.0, point, kSourceA).accepted;
    const bool by_ptr = pool.try_add(1000.0, unread, kSourceA).accepted;
    const bool inf =
        pool.try_add(std::numeric_limits<double>::infinity(), point, kSourceA).accepted;
    const std::int64_t after = t_allocations;

    REQUIRE(after == before);
    REQUIRE_FALSE(by_ref);
    REQUIRE_FALSE(by_ptr);
    REQUIRE_FALSE(inf);
    // With a radius a twin is refused by its hash, after a read of the point
    // but before a copy.
    if (mode != RadiusMode::kOff) {
        const auto twin = ones({{20, 10}});
        const std::int64_t twin_before = t_allocations;
        const bool twin_by_ref = pool.try_add(101.0, twin, kSourceA).accepted;
        const std::int64_t twin_after = t_allocations;
        REQUIRE(twin_after == twin_before);
        REQUIRE_FALSE(twin_by_ref);
    }
    // The counter counts: an offer the pool admits copies its point.
    REQUIRE(pool.try_add(99.0, point, kSourceA).accepted);
    REQUIRE(t_allocations > after);
}

// #328's micro-benchmark, hidden: run `[.perf]` alone, on an idle machine.
// It uses only what the pool had before the radius, so that it also builds
// against an older tree, for the before.
TEST_CASE("SolutionPool: the cost of a refused and of an admitted offer", "[.perf]") {
    using Clock = std::chrono::steady_clock;
    constexpr int kPoints = 10;
    for (const int ncol : {1000, 100000, 1000000}) {
        SolutionPool pool(/*capacity=*/kPoints);
        pool.set_integer_mask(std::vector<bool>(ncol, true));
        // Distinct points, so that none is another's twin.
        std::vector<std::vector<double>> points(kPoints, std::vector<double>(ncol, 0.0));
        double obj = 100.0;
        const std::ptrdiff_t width = ncol / kPoints;
        for (int k = 0; k < kPoints; ++k) {
            std::fill_n(points[k].begin() + (k * width), width, 1.0);
            REQUIRE(pool.try_add(obj + k, points[k], kSourceA).accepted);
        }
        const int offers = std::max(20, 10000000 / ncol);
        const auto ns_per_offer = [&](auto&& offer) {
            int wrong = 0;
            const auto t0 = Clock::now();
            for (int i = 0; i < offers; ++i) {
                wrong += offer(points[i % kPoints]) ? 0 : 1;
            }
            const double ns =
                std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / offers;
            REQUIRE(wrong == 0);
            return ns;
        };
        // Dominated and outside the diversity band.
        const double refused = ns_per_offer([&](const std::vector<double>& x) {
            return !pool.try_add(1000.0, x, kSourceA).accepted;
        });
        const double admitted = ns_per_offer([&](const std::vector<double>& x) {
            obj -= 1.0;
            return pool.try_add(obj, x, kSourceA).accepted;
        });
        WARN("ncol=" << ncol << " refused_ns=" << refused << " admitted_ns=" << admitted);
    }
}
