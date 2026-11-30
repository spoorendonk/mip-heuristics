#include "lp_data/HConst.h"
#include "mip/HighsMipSolverData.h"  // for kSolutionSource* constants
#include "rng.h"
#include "solution_pool.h"
#include "solution_sink.h"
#include "worker_base.h"

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <vector>

TEST_CASE("SolutionPool: basic operations", "[pool]") {
    SolutionPool pool(3);  // capacity 3

    // Empty pool
    auto snap = pool.snapshot();
    REQUIRE_FALSE(snap.has_solution);
    REQUIRE(pool.size() == 0);

    // Add solutions
    REQUIRE(pool.try_add(10.0, {1.0, 2.0}, kSolutionSourceFPR).accepted);
    REQUIRE(pool.try_add(5.0, {3.0, 4.0}, kSolutionSourceFJ).accepted);
    REQUIRE(pool.try_add(8.0, {5.0, 6.0}, kSolutionSourceLocalMIP).accepted);

    snap = pool.snapshot();
    REQUIRE(snap.has_solution);
    REQUIRE(snap.best_objective == Catch::Approx(5.0));
    REQUIRE(pool.size() == 3);

    // Adding worse solution when full should fail
    REQUIRE_FALSE(pool.try_add(15.0, {7.0, 8.0}, kSolutionSourceScylla).accepted);

    // Adding better solution when full should replace worst
    REQUIRE(pool.try_add(3.0, {9.0, 10.0}, kSolutionSourceScylla).accepted);
    snap = pool.snapshot();
    REQUIRE(snap.best_objective == Catch::Approx(3.0));

    // Sorted entries should be best-first
    auto entries = pool.sorted_entries();
    REQUIRE(entries.size() == 3);
    REQUIRE(entries[0].objective <= entries[1].objective);
    REQUIRE(entries[1].objective <= entries[2].objective);

    // Per-entry source tags must be preserved across inserts.  Best (obj=3)
    // was the Scylla replacement; second-best (obj=5) came in tagged FJ;
    // third (obj=8) came in tagged LocalMIP.  obj=10 was dropped when the
    // better obj=3 entry replaced the worst.
    REQUIRE(entries[0].source == kSolutionSourceScylla);
    REQUIRE(entries[1].source == kSolutionSourceFJ);
    REQUIRE(entries[2].source == kSolutionSourceLocalMIP);
}

TEST_CASE("SolutionPool: diversity replacement preserves source tag", "[pool]") {
    // Regression guard for #73's "source round-trips through diversity
    // replacements" claim.  Under the shared-pool model from #72, one
    // heuristic can diversity-replace another's entry; the replacement's
    // source tag must be the new entry's (not the evicted entry's).
    //
    // Triggering the *diversity-replacement* branch (not worst-replacement)
    // requires: pool full, new obj does not improve on worst, new obj within
    // kDiversityObjTolerance * |best_obj| of best, and new solution Hamming-
    // distant from the most similar existing entry by at least
    // kDiversityMinHammingFrac of the integer-var count.
    SolutionPool pool(kPoolCapacity);

    // 20 integer vars: 1 flip = 5% Hamming fraction exactly, which satisfies
    // the `min_frac < kDiversityMinHammingFrac` rejection (strict <).  Use
    // 2+ flips for a comfortable margin.
    constexpr int kNumIntVars = 20;
    std::vector<bool> mask(kNumIntVars, true);
    pool.set_integer_mask(mask);

    // Fill to capacity with FJ-tagged entries.  Each entry is the zero
    // vector with a single distinct bit set (positions 0..kPoolCapacity-1),
    // so any two existing entries differ by Hamming distance 2.  All share
    // the same objective so best == worst; this guarantees the new entry's
    // obj can be made to (a) not improve on worst yet (b) stay within the
    // diversity objective tolerance of best.
    constexpr double kObj = 10.0;
    for (int i = 0; i < kPoolCapacity; ++i) {
        std::vector<double> sol(kNumIntVars, 0.0);
        sol[i] = 1.0;
        REQUIRE(pool.try_add(kObj, sol, kSolutionSourceFJ).accepted);
    }
    REQUIRE(pool.size() == kPoolCapacity);

    // Build the challenger:
    //   - obj slightly worse than worst (so standard worst-replacement path
    //     is skipped: `obj >= worst.objective` -> dominated)
    //   - obj within kDiversityObjTolerance * |best_obj| (= 1.0) of best
    //   - solution flips bits at positions kPoolCapacity (=10) and 11, so
    //     Hamming distance to every existing entry is 3 (differ at entry's
    //     set bit + positions 10 and 11) = 15% > 5% threshold
    //   - tagged kSolutionSourceFPR -- the round-trip probe
    const double new_obj = kObj + 0.5;  // gap 0.5, threshold = 0.10*10 = 1.0
    std::vector<double> new_sol(kNumIntVars, 0.0);
    new_sol[kPoolCapacity] = 1.0;
    new_sol[kPoolCapacity + 1] = 1.0;

    REQUIRE(pool.try_add(new_obj, new_sol, kSolutionSourceFPR).accepted);

    // The new entry must land in the pool with its own source tag intact.
    auto entries = pool.sorted_entries();
    REQUIRE(entries.size() == kPoolCapacity);

    bool found_fpr = false;
    for (const auto& e : entries) {
        if (e.objective == Catch::Approx(new_obj)) {
            REQUIRE(e.source == kSolutionSourceFPR);
            found_fpr = true;
        } else {
            // Surviving pre-existing entries keep their original FJ tag.
            REQUIRE(e.source == kSolutionSourceFJ);
        }
    }
    REQUIRE(found_fpr);
}

TEST_CASE("SolutionPool: restart strategies", "[pool]") {
    SolutionPool pool(5);
    static_cast<void>(pool.try_add(10.0, {0.0, 1.0, 0.0}, kSolutionSourceFPR));
    static_cast<void>(pool.try_add(5.0, {1.0, 0.0, 1.0}, kSolutionSourceFPR));
    static_cast<void>(pool.try_add(7.0, {0.0, 0.0, 1.0}, kSolutionSourceFPR));

    Rng rng(42);
    std::vector<double> restart;

    // Simple restart (crossover or copy)
    REQUIRE(pool.get_restart(rng, restart));
    REQUIRE(restart.size() == 3);

    // Multiple restarts should not crash
    for (int i = 0; i < 50; ++i) {
        REQUIRE(pool.get_restart(rng, restart));
    }
}

// ── SolutionPool: thread-safety stress test ──

TEST_CASE("SolutionPool: concurrent try_add and get_restart", "[pool][thread-safety]") {
    SolutionPool pool(10);
    static_cast<void>(pool.try_add(100.0, {1.0, 2.0, 3.0}, kSolutionSourceFPR));

    constexpr int kNumThreads = 4;
    constexpr int kOpsPerThread = 200;
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);

    for (int t = 0; t < kNumThreads; ++t) {
        threads.emplace_back([&pool, t]() {
            Rng rng(42 + t);
            for (int i = 0; i < kOpsPerThread; ++i) {
                double obj = std::uniform_real_distribution<double>(1.0, 200.0)(rng);
                static_cast<void>(
                    pool.try_add(obj, {obj, obj + 1.0, obj + 2.0}, kSolutionSourceFPR));

                std::vector<double> restart;
                pool.get_restart(rng, restart);

                pool.snapshot();
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    // Pool should be internally consistent
    auto entries = pool.sorted_entries();
    REQUIRE(entries.size() <= 10);
    REQUIRE(!entries.empty());
    for (size_t i = 1; i < entries.size(); ++i) {
        REQUIRE(entries[i - 1].objective <= entries[i].objective);
    }
}

// ── SolutionSink: on_accept ──

namespace {

// One continuous column: enough for a sink, and no integer column, so the
// pool's diversity path never admits a dominated offer and "accepted" is
// exactly "beats the worst entry of a full pool".
const std::vector<HighsVarType> kOneContinuousColumn{HighsVarType::kContinuous};

// Records every `on_accept`, under its own mutex: taking it while the
// pool's spin-lock is held would be the lock inversion the hook's
// "outside the pool lock" contract rules out.
class RecordingSink : public SolutionSink {
public:
    using SolutionSink::SolutionSink;

    std::mutex mtx;
    std::vector<std::pair<std::vector<double>, int>> fired;

private:
    void on_accept(double /*objective*/, const std::vector<double>& solution, int source,
                   const WorkerTrace& /*trace*/, size_t /*effort_at*/) override {
        std::scoped_lock guard(mtx);
        fired.emplace_back(solution, source);
    }
};

}  // namespace

TEST_CASE("SolutionSink: on_accept fires for accepted offers only", "[pool]") {
    RecordingSink sink(kOneContinuousColumn, kSolutionSourceFPR);

    // Fill the pool — every offer into a non-full pool is accepted.
    for (int k = 0; k < kPoolCapacity; ++k) {
        const auto obj = static_cast<double>(100 - k);
        REQUIRE(sink.offer(obj, {obj}, WorkerTrace{}, 0).accepted);
    }
    REQUIRE(sink.fired.size() == static_cast<size_t>(kPoolCapacity));
    REQUIRE(sink.fired.back().second == kSolutionSourceFPR);
    REQUIRE(sink.fired.back().first == std::vector<double>{100.0 - (kPoolCapacity - 1)});

    // Full pool: a dominated offer is refused and must not fire.
    REQUIRE_FALSE(sink.offer(999.0, {999.0}, WorkerTrace{}, 0).accepted);
    REQUIRE(sink.fired.size() == static_cast<size_t>(kPoolCapacity));
    REQUIRE(sink.accepted() == static_cast<size_t>(kPoolCapacity));

    // An improving offer fires.
    REQUIRE(sink.offer(4.0, {4.0}, WorkerTrace{}, 0).accepted);
    REQUIRE(sink.fired.size() == static_cast<size_t>(kPoolCapacity) + 1);
    REQUIRE(sink.fired.back().first == std::vector<double>{4.0});
}

TEST_CASE("SolutionSink: on_accept under concurrent offers", "[pool][thread-safety]") {
    RecordingSink sink(kOneContinuousColumn, kSolutionSourceFPR);

    constexpr int kNumThreads = 4;
    constexpr int kOpsPerThread = 50;
    std::atomic<int> accepted_count{0};
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kOpsPerThread; ++i) {
                // Decreasing objectives, so plenty of offers are accepted
                // after the pool has filled.
                const auto obj = static_cast<double>(1000 - (t * kOpsPerThread) - i);
                if (sink.offer(obj, {obj}, WorkerTrace{t, 0}, 0).accepted) {
                    accepted_count.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& thr : threads) {
        thr.join();
    }

    // Every accepted offer triggered exactly one `on_accept`, and the
    // sink's own counter agrees.
    REQUIRE(sink.fired.size() == static_cast<size_t>(accepted_count.load()));
    REQUIRE(sink.accepted() == static_cast<size_t>(accepted_count.load()));
}

TEST_CASE("SolutionSink: best_objective follows accepts", "[pool]") {
    const std::vector<HighsVarType> integrality{HighsVarType::kInteger};
    SolutionSink sink(integrality, kSolutionSourceFPR);
    REQUIRE(sink.best_objective() == kHighsInf);
    REQUIRE(sink.offer(5.0, {5.0}, WorkerTrace{}, 0).improved_incumbent);
    REQUIRE(sink.best_objective() == 5.0);
    REQUIRE(sink.offer(3.0, {3.0}, WorkerTrace{}, 0).improved_incumbent);
    REQUIRE(sink.best_objective() == 3.0);
    // A worse offer, accepted or not, leaves the best where it is.
    static_cast<void>(sink.offer(4.0, {4.0}, WorkerTrace{}, 0));
    REQUIRE(sink.best_objective() == 3.0);
}

TEST_CASE("SolutionPool: empty pool restart returns false", "[pool][edge]") {
    SolutionPool pool(5);
    Rng rng(42);
    std::vector<double> out;
    REQUIRE_FALSE(pool.get_restart(rng, out));
    REQUIRE(out.empty());
}

// ── SolutionPool: single-entry pool always returns copy ──

TEST_CASE("SolutionPool: single-entry restart is always copy", "[pool][edge]") {
    SolutionPool pool(5);
    static_cast<void>(pool.try_add(10.0, {1.0, 2.0, 3.0}, kSolutionSourceFPR));

    Rng rng(42);
    for (int i = 0; i < 20; ++i) {
        std::vector<double> out;
        REQUIRE(pool.get_restart(rng, out));
        REQUIRE(out.size() == 3);
        // With only 1 entry, crossover can't pick 2 different entries,
        // so it falls through to copy
        REQUIRE(out[0] == Catch::Approx(1.0));
        REQUIRE(out[1] == Catch::Approx(2.0));
        REQUIRE(out[2] == Catch::Approx(3.0));
    }
}

TEST_CASE("SolutionPool: the diversity path never evicts the best entry", "[pool]") {
    // The diversity path only runs on an offer that does not beat the worst
    // entry.  Letting such an offer replace the *best* entry — which the
    // "most similar" rule did whenever the best was also the offer's nearest
    // neighbour — spends the pool's most valuable solution on a dominated
    // one.  HiGHS keeps its own incumbent, so nothing leaves the solve, but
    // `copy_best` and the crossover's better parent degrade until the pool
    // refills.
    //
    // The offer below is built to be maximally tempting to the old rule: it
    // is nearest to the best entry and far from everything else.
    constexpr int kNumIntVars = 20;
    SolutionPool pool(/*capacity=*/3);
    pool.set_integer_mask(std::vector<bool>(kNumIntVars, true));

    std::vector<double> best(kNumIntVars, 0.0);
    std::vector<double> mid(kNumIntVars, 1.0);
    std::vector<double> worst(kNumIntVars, 1.0);
    worst[0] = 0.0;

    REQUIRE(pool.try_add(100.0, best, kSolutionSourceFPR).accepted);
    REQUIRE(pool.try_add(101.0, mid, kSolutionSourceFPR).accepted);
    REQUIRE(pool.try_add(102.0, worst, kSolutionSourceFPR).accepted);

    // Hamming 2 from `best` (10% of 20, over the 5% bar) and 18 from the
    // other two, so `best` is the nearest neighbour.  Objective ties the
    // worst, so the standard replacement path is skipped, and it sits within
    // `kDiversityObjTolerance` of best, so the diversity path admits it.
    std::vector<double> challenger(kNumIntVars, 0.0);
    challenger[0] = 1.0;
    challenger[1] = 1.0;

    REQUIRE(pool.try_add(102.0, challenger, kSolutionSourceFJ).accepted);

    // The best entry is still there, unchanged, and still the best.
    REQUIRE(pool.snapshot().best_objective == 100.0);
    std::vector<double> retained;
    REQUIRE(pool.copy_best(retained));
    REQUIRE(retained == best);

    // Something else made room, so the pool did not simply refuse the offer.
    const auto entries = pool.sorted_entries();
    REQUIRE(entries.size() == 3);
    REQUIRE(entries.front().source == kSolutionSourceFPR);
}

TEST_CASE("SolutionPool radius: a pool over no integer column is the radius-less one",
          "[pool][radius]") {
    const std::vector<HighsVarType> continuous(5, HighsVarType::kContinuous);
    std::vector<HighsVarType> mixed = continuous;
    mixed[3] = HighsVarType::kInteger;
    for (const RadiusMode mode : {RadiusMode::kOff, RadiusMode::kFixed, RadiusMode::kAdaptive}) {
        const auto none = make_solution_pool(continuous, mode)->diversity();
        REQUIRE(none.mode == RadiusMode::kOff);
        REQUIRE(none.capacity == kPoolCapacity);
        const auto some = make_solution_pool(mixed, mode)->diversity();
        REQUIRE(some.mode == mode);
        REQUIRE(some.capacity == (mode == RadiusMode::kOff ? kPoolCapacity : kRadiusPoolCapacity));
    }
}
