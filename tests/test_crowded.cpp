// #432: a point the pool's radius refuses, while HiGHS's bound says it would
// improve, still reaches `trySolution`.
#include "Highs.h"
#include "incumbent_sink.h"
#include "long_lived_owner.h"
#include "lp_data/HighsCallback.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "parallel/HighsParallel.h"
#include "solution_pool.h"
#include "test_common.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using heuristics::LongLivedOwner;
using heuristics::LongLivedSink;

namespace {

// 50 to 79 integer columns, so the radius starts at 2 and the points below,
// one column apart, are similar without being twins.
constexpr int kNcol = 60;

// Binaries, and one row asking for ten of all but `kNcol - 1`.  Unit cost,
// except that the last costs 2, 10 earns 0.5, and 11 and 12 are free.  So a
// point with nine of the row's columns is infeasible but may rank better than
// a feasible one near it.
struct Cover {
    Highs highs;
    HighsCallback cb{&highs};
    std::unique_ptr<HighsMipSolver> mipsolver;

    explicit Cover(int radius_mode = 1) {
        highs::parallel::initialize_scheduler(1);
        highs.setOptionValue("output_flag", false);
        std::vector<HighsInt> index;
        std::vector<double> value;
        for (HighsInt j = 0; j < kNcol; ++j) {
            highs.addVar(0.0, 1.0);
            highs.changeColIntegrality(j, HighsVarType::kInteger);
            highs.changeColCost(j, 1.0);
            if (j < kNcol - 1) {
                index.push_back(j);
                value.push_back(1.0);
            }
        }
        highs.addRow(10.0, kHighsInf, static_cast<HighsInt>(index.size()), index.data(),
                     value.data());
        highs.changeColCost(kNcol - 1, 2.0);
        highs.changeColCost(10, -0.5);
        highs.changeColCost(11, 0.0);
        highs.changeColCost(12, 0.0);
        // `addRow` leaves the matrix row-wise (`build_bare_mipsolver`).
        REQUIRE(highs.passModel(highs.getLp()) == HighsStatus::kOk);
        require_option(highs, "mip_heuristic_pool_radius", radius_mode);
        highs.setOptionValue("presolve", "off");
        mipsolver = setup_bare_mipsolver(highs, cb);
    }

    [[nodiscard]] const std::vector<double>& incumbent() const {
        return mipsolver->mipdata_->incumbent;
    }
};

std::vector<double> ones(int first, int count) {
    std::vector<double> x(kNcol, 0.0);
    std::fill_n(x.begin() + first, count, 1.0);
    return x;
}

// Objective 9, infeasible: nine of the ten.
std::vector<double> rejected() {
    return ones(0, 9);
}

// Objective 10, feasible, one column from `rejected`.
std::vector<double> feasible() {
    return ones(0, 10);
}

// Objective 11, infeasible, one column from `rejected`: the last column does
// not help the row.
std::vector<double> decoy() {
    auto x = rejected();
    x[kNcol - 1] = 1.0;
    return x;
}

// Objective 11, feasible, far from the others.
std::vector<double> other_feasible() {
    return ones(20, 11);
}

// Objective 9.5, feasible: `feasible` and column 10, so one column from it and
// two from `rejected`.
std::vector<double> better_feasible() {
    return ones(0, 11);
}

// The tag `x` is in the pool (or the sink's) under, or `kSolutionSourceNone`.
template <typename Members>
int member_tag(Members& pool, const std::vector<double>& x) {
    std::vector<SolutionPool::EntryRef> members;
    pool.entry_refs(members);
    const auto it = std::ranges::find_if(
        members, [&](const SolutionPool::EntryRef& m) { return *m.solution == x; });
    return it == members.end() ? kSolutionSourceNone : it->source;
}

SolutionSink::OfferResult offer(SolutionSink& sink, double objective,
                                const std::vector<double>& x) {
    return sink.offer(objective, x, WorkerTrace{.worker = 0}, 0);
}

}  // namespace

TEST_CASE("crowded: a point near a pool best HiGHS refused reaches trySolution", "[pool][radius]") {
    const Cover cover;
    IncumbentSink sink(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    REQUIRE(cover.incumbent().empty());

    const auto result = offer(sink, 10.0, feasible());
    REQUIRE(result.accepted);
    REQUIRE_FALSE(result.improved_incumbent);
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(sink.accepted() == 2);
    std::vector<SolutionPool::EntryRef> members;
    sink.entry_refs(members);
    REQUIRE(members.size() == 2);
    REQUIRE(members.front().objective == 9.0);
    REQUIRE(*members.back().solution == feasible());
    REQUIRE(members.back().source == kSolutionSourceFPR);
}

TEST_CASE("crowded: failed tries are bounded until the bound falls or the next dispatch",
          "[pool][radius]") {
    const Cover cover;
    IncumbentSink sink(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);

    SECTION("spent: no point is tried until the next dispatch") {
        for (int i = 0; i < kMaxCrowdedTries; ++i) {
            REQUIRE_FALSE(offer(sink, 11.0, decoy()).accepted);
        }
        REQUIRE_FALSE(offer(sink, 10.0, feasible()).accepted);
        REQUIRE(cover.incumbent().empty());
        sink.set_source(kSolutionSourceLocalMIP);
        REQUIRE(offer(sink, 10.0, feasible()).accepted);
        REQUIRE(cover.incumbent() == feasible());
    }
    SECTION("spent: or until the bound falls") {
        for (int i = 0; i < kMaxCrowdedTries; ++i) {
            REQUIRE_FALSE(offer(sink, 11.0, decoy()).accepted);
        }
        REQUIRE(offer(sink, 11.0, other_feasible()).accepted);
        REQUIRE(cover.incumbent() == other_feasible());
        REQUIRE(offer(sink, 10.0, feasible()).accepted);
        REQUIRE(cover.incumbent() == feasible());
    }
    SECTION("a tie with the bound spends no try") {
        REQUIRE(offer(sink, 11.0, other_feasible()).accepted);
        for (int i = 0; i < 2 * kMaxCrowdedTries; ++i) {
            REQUIRE_FALSE(offer(sink, 11.0, decoy()).accepted);
        }
        REQUIRE(offer(sink, 10.0, feasible()).accepted);
        REQUIRE(cover.incumbent() == feasible());
    }
}

TEST_CASE("crowded: a held crowded offer is tried at its release", "[pool][radius]") {
    const Cover cover;
    IncumbentSink sink(*cover.mipsolver, kSolutionSourceFJ);
    std::vector<SolutionSink::Held> held;
    const WorkerTrace trace{.worker = 0};
    REQUIRE(sink.offer_held(9.0, rejected(), trace, 0, held).accepted);
    REQUIRE_FALSE(sink.offer_held(10.0, feasible(), trace, 0, held).accepted);
    REQUIRE(held.size() == 2);
    REQUIRE_FALSE(held.front().crowded);
    REQUIRE(held.back().crowded);
    REQUIRE(cover.incumbent().empty());
    for (const auto& find : held) {
        sink.release(find);
    }
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(sink.accepted() == 2);
}

// #433: the admission of a crowded point may evict a better one that reaches
// HiGHS only afterwards; that one's install puts it back.  Held offers stand in for the
// two threads: the pool has judged them all before the first is submitted.
TEST_CASE("crowded: an install feeds back a point an earlier one evicted", "[pool][radius]") {
    const Cover cover;
    IncumbentSink sink(*cover.mipsolver, kSolutionSourceFJ);
    const WorkerTrace trace{.worker = 0};
    std::vector<SolutionSink::Held> held;
    REQUIRE(sink.offer_held(9.0, rejected(), trace, 0, held).accepted);
    REQUIRE_FALSE(sink.offer_held(10.0, feasible(), trace, 0, held).accepted);
    REQUIRE(sink.offer_held(9.5, better_feasible(), trace, 0, held).accepted);
    REQUIRE(held.size() == 3);
    sink.set_source(kSolutionSourceFPR);  // a fed point keeps its finder's tag
    sink.release(held[0]);
    sink.release(held[1]);
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(member_tag(sink, feasible()) == kSolutionSourceFJ);
    REQUIRE(member_tag(sink, better_feasible()) == kSolutionSourceNone);

    sink.release(held[2]);
    REQUIRE(cover.incumbent() == better_feasible());
    REQUIRE(member_tag(sink, better_feasible()) == kSolutionSourceFJ);
}

// What an install puts back is only what the pool's rule takes: a point a
// better one replaced before HiGHS saw either stays out, and evicts nothing.
TEST_CASE("crowded: an install feeds back no point a better one replaced", "[pool][radius]") {
    const Cover cover;
    IncumbentSink sink(*cover.mipsolver, kSolutionSourceFJ);
    const WorkerTrace trace{.worker = 0};
    std::vector<SolutionSink::Held> held;
    // Objective 11, feasible, one column from `feasible`; which is far from
    // `other`, objective 9.5.
    std::vector<double> worse = feasible();
    worse[20] = 1.0;
    std::vector<double> other = ones(30, 10);
    other[10] = 1.0;
    REQUIRE(sink.offer_held(11.0, worse, trace, 0, held).accepted);
    REQUIRE(sink.offer_held(10.0, feasible(), trace, 0, held).accepted);
    REQUIRE(sink.offer_held(9.5, other, trace, 0, held).accepted);
    REQUIRE(member_tag(sink, worse) == kSolutionSourceNone);
    sink.release(held[0]);
    REQUIRE(cover.incumbent() == worse);
    REQUIRE(member_tag(sink, worse) == kSolutionSourceNone);
    REQUIRE(member_tag(sink, feasible()) == kSolutionSourceFJ);
    sink.release(held[2]);
    sink.release(held[1]);
    REQUIRE(cover.incumbent() == other);
    REQUIRE(member_tag(sink, other) == kSolutionSourceFJ);
    REQUIRE(member_tag(sink, feasible()) == kSolutionSourceFJ);
    REQUIRE(member_tag(sink, worse) == kSolutionSourceNone);
}

// The same, where the widening the admission triggers is what drops the better
// one.
TEST_CASE("crowded: an install feeds back a point an earlier one's widening dropped",
          "[pool][radius]") {
    const Cover cover(2);
    IncumbentSink sink(*cover.mipsolver, kSolutionSourceFJ);
    const WorkerTrace trace{.worker = 0};
    // Objective 9.5, feasible, three columns from `feasible` and four from
    // `rejected`: not similar to either at radius 2, similar to the first at 4.
    const std::vector<double> better = ones(0, 13);
    std::vector<SolutionSink::Held> held;
    std::vector<SolutionSink::Held> fillers;
    REQUIRE(sink.offer_held(9.0, rejected(), trace, 0, held).accepted);
    REQUIRE_FALSE(sink.offer_held(10.0, feasible(), trace, 0, held).accepted);
    REQUIRE(sink.offer_held(9.5, better, trace, 0, held).accepted);
    // Up to the widening's threshold, four columns from each other and more
    // from the rest.  Never submitted, so their objectives are only ranks.
    const int count = static_cast<int>(kRadiusWidenFill * kRadiusPoolCapacity) - 2;
    for (int i = 0; i < count; ++i) {
        REQUIRE(sink.offer_held(20.0 + i, ones(13 + (2 * i), 2), trace, 0, fillers).accepted);
    }
    sink.release(held[0]);
    sink.release(held[1]);
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(member_tag(sink, better) == kSolutionSourceNone);

    sink.release(held[2]);
    REQUIRE(cover.incumbent() == better);
    REQUIRE(member_tag(sink, better) == kSolutionSourceFJ);
}

TEST_CASE("crowded: two threads' installs leave HiGHS's incumbent in the pool", "[pool][radius]") {
    Cover cover;
    IncumbentSink* sink = nullptr;
    std::thread peer;
    bool offered = false;
    bool entered = false;
    // The better point enters the pool while the crowded one is inside
    // `trySolution`, and waits for the lock that one holds.
    cover.cb.user_callback = [&](int callback_type, const std::string& /*message*/,
                                 const HighsCallbackOutput* /*out*/, HighsCallbackInput* /*in*/,
                                 void* /*data*/) {
        if (callback_type != kCallbackMipSolution || offered) {
            return;
        }
        offered = true;
        peer = std::thread([&] { static_cast<void>(offer(*sink, 9.5, better_feasible())); });
        // Bounded so a pool that refuses the point fails the case rather than
        // hangs it: the peer's retry waits for the lock this thread holds.
        for (int i = 0; i < 1'000'000 && !entered; ++i) {
            entered = member_tag(*sink, better_feasible()) != kSolutionSourceNone;
            std::this_thread::yield();
        }
    };
    cover.cb.active[kCallbackMipSolution] = 1;
    IncumbentSink owned(*cover.mipsolver, kSolutionSourceFJ);
    sink = &owned;
    REQUIRE(offer(owned, 9.0, rejected()).accepted);
    const bool accepted = offer(owned, 10.0, feasible()).accepted;
    if (peer.joinable()) {
        peer.join();
    }
    REQUIRE(entered);
    REQUIRE(accepted);
    REQUIRE(cover.incumbent() == better_feasible());
    REQUIRE(member_tag(owned, better_feasible()) == kSolutionSourceFJ);
}

TEST_CASE("crowded: the long-lived drain tries the crowded point after the queue",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    REQUIRE_FALSE(offer(sink, 10.0, feasible()).accepted);
    REQUIRE(cover.incumbent().empty());
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(owner.submitted() == 2);
    std::vector<SolutionPool::EntryRef> members;
    owner.pool()->entry_refs(members);
    const auto installed = std::ranges::find_if(
        members, [](const SolutionPool::EntryRef& m) { return *m.solution == feasible(); });
    REQUIRE(installed != members.end());
    REQUIRE(installed->source == kSolutionSourceFJ);
    owner.stop();
}

namespace {

// Feasible, objective 44, four columns from each other and more from the rest:
// with `rejected`, one short of passing the widening's threshold.
std::vector<std::vector<double>> fillers() {
    std::vector<std::vector<double>> out;
    const int count = static_cast<int>(kRadiusWidenFill * kRadiusPoolCapacity) - 1;
    for (int i = 0; i < count; ++i) {
        auto x = ones(13, 46);
        x[13 + (2 * i)] = 0.0;
        x[14 + (2 * i)] = 0.0;
        out.push_back(std::move(x));
    }
    return out;
}

// Objective 10, feasible, three columns from `rejected`: not similar to it at
// radius 2, similar at 4.
std::vector<double> widened_out() {
    auto x = feasible();
    x[11] = 1.0;
    x[12] = 1.0;
    return x;
}

}  // namespace

// #434: a pool rebuilt from another's members refuses the crowded incumbent,
// or drops it as it widens, and the feed then puts it back; the finder's tag
// must survive that.
TEST_CASE("crowded: seed keeps the tag of an incumbent the pool refuses", "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(offer(chain, 9.0, rejected()).accepted);
    REQUIRE(offer(chain, 10.0, feasible()).accepted);
    REQUIRE(cover.incumbent() == feasible());
    owner.seed(chain);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFPR);
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceFPR);
}

TEST_CASE("crowded: seed keeps the tag of an incumbent the widening drops",
          "[long-lived][radius]") {
    const Cover cover(2);
    LongLivedOwner owner(*cover.mipsolver);
    IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(offer(chain, 9.0, rejected()).accepted);
    const WorkerTrace trace{.worker = 0};
    std::vector<SolutionSink::Held> held;
    for (const auto& x : fillers()) {
        REQUIRE(chain.offer_held(44.0, x, trace, 0, held).accepted);
    }
    REQUIRE(offer(chain, 10.0, widened_out()).accepted);
    REQUIRE(cover.incumbent() == widened_out());
    owner.seed(chain);
    REQUIRE(owner.pool()->diversity().widened == 1);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFPR);
    REQUIRE(member_tag(*owner.pool(), widened_out()) == kSolutionSourceFPR);
}

TEST_CASE("crowded: resume keeps the tag of an incumbent the pool refuses",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    REQUIRE_FALSE(offer(sink, 10.0, feasible()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    owner.stop();
    owner.carry_pool();
    // The new presolve's row lets the point HiGHS refused through the crush.
    cover.mipsolver->mipdata_->presolvedModel.row_lower_[0] = 9.0;
    owner.resume();
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFJ);
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceFJ);
}

TEST_CASE("crowded: resume keeps the tag of an incumbent the widening drops",
          "[long-lived][radius]") {
    const Cover cover(2);
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    for (const auto& x : fillers()) {
        REQUIRE(offer(sink, 44.0, x).accepted);
        owner.drain();
    }
    REQUIRE_FALSE(offer(sink, 10.0, widened_out()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == widened_out());
    owner.stop();
    owner.carry_pool();
    cover.mipsolver->mipdata_->presolvedModel.row_lower_[0] = 9.0;
    owner.resume();
    REQUIRE(owner.pool()->diversity().widened == 1);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFJ);
    REQUIRE(member_tag(*owner.pool(), widened_out()) == kSolutionSourceFJ);
}

// The new presolve may make another member the incumbent's twin, a worse one
// here: the feed goes by the remembered tag, not by what matches.
TEST_CASE("crowded: resume takes no tag from a worse member made the incumbent's twin",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    LongLivedSink other(*cover.mipsolver, owner, kSolutionSourceFPR);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    REQUIRE_FALSE(offer(sink, 10.0, feasible()).accepted);
    owner.drain();
    // Objective 12, two columns from the incumbent.
    auto collapsing = feasible();
    collapsing[20] = 1.0;
    collapsing[21] = 1.0;
    REQUIRE(offer(other, 12.0, collapsing).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    owner.stop();
    owner.carry_pool();
    // Stands in for a presolve that fixes the two columns.
    HighsLp& model = cover.mipsolver->mipdata_->presolvedModel;
    model.row_lower_[0] = 9.0;
    for (const int j : {20, 21}) {
        model.integrality_[j] = HighsVarType::kContinuous;
        model.col_cost_[j] = 0.0;
    }
    owner.resume();
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFJ);
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceFJ);
}

// And a better one, which HiGHS refused, here.
TEST_CASE("crowded: resume takes no tag from a better member HiGHS refused",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    // Objective 7.5, infeasible: nine of the ten.
    auto best = ones(0, 11);
    best[7] = 0.0;
    best[8] = 0.0;
    // Objective 10, feasible, two columns from `rejected`.
    auto incumbent = feasible();
    incumbent[11] = 1.0;
    REQUIRE(offer(sink, 7.5, best).accepted);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent().empty());
    // HiGHS's own find.
    cover.mipsolver->mipdata_->trySolution(incumbent, kSolutionSourceHeuristic);
    owner.drain();
    REQUIRE(cover.incumbent() == incumbent);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFJ);
    owner.stop();
    owner.carry_pool();
    // Stands in for a presolve that makes `rejected` the incumbent's twin, and
    // `best` similar to both.
    HighsLp& model = cover.mipsolver->mipdata_->presolvedModel;
    model.row_lower_[0] = 9.0;
    for (const int j : {7, 9, 10, 11}) {
        model.integrality_[j] = HighsVarType::kContinuous;
    }
    owner.resume();
    REQUIRE(member_tag(*owner.pool(), best) == kSolutionSourceFJ);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceNone);
    REQUIRE(member_tag(*owner.pool(), incumbent) == kSolutionSourceHeuristic);
}

// Nothing crowds that better member out here, so it is the one the pool keeps:
// under the incumbent's tag (#444).
TEST_CASE("crowded: resume tags a better member made the incumbent's twin as the incumbent",
          "[long-lived][radius]") {
    const int mode = GENERATE(0, 1);
    CAPTURE(mode);
    const Cover cover(mode);
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    LongLivedSink other(*cover.mipsolver, owner, kSolutionSourceLocalMIP);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent().empty());
    static_cast<void>(offer(other, 10.0, feasible()));
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceLocalMIP);
    owner.stop();
    owner.carry_pool();
    int origin = kSolutionSourceLocalMIP;
    SECTION("the same incumbent") {}
    SECTION("one HiGHS found during the restart") {
        cover.mipsolver->mipdata_->trySolution(better_feasible(), kSolutionSourceHeuristic);
        REQUIRE(cover.incumbent() == better_feasible());
        origin = kSolutionSourceHeuristic;
    }
    // Stands in for a presolve that fixes the columns they differ in.
    HighsLp& model = cover.mipsolver->mipdata_->presolvedModel;
    model.row_lower_[0] = 9.0;
    for (const int j : {9, 10}) {
        model.integrality_[j] = HighsVarType::kContinuous;
        model.col_cost_[j] = 0.0;
    }
    owner.resume();
    REQUIRE(member_tag(*owner.pool(), cover.incumbent()) == kSolutionSourceNone);
    // At 0 the member keeps its own, as before the option.
    REQUIRE(member_tag(*owner.pool(), rejected()) == (mode == 0 ? kSolutionSourceFJ : origin));
}

// And queues it under that tag too, or its install would remember the other.
TEST_CASE("crowded: resume queues a member made the incumbent's twin under the incumbent's tag",
          "[long-lived][radius]") {
    const int mode = GENERATE(0, 1);
    CAPTURE(mode);
    Cover cover(mode);
    require_option(cover.highs, "mip_heuristic_long_lived", true);
    require_option(cover.highs, "mip_heuristic_long_lived_threads", 1);
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    LongLivedSink other(*cover.mipsolver, owner, kSolutionSourceLocalMIP);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    static_cast<void>(offer(other, 10.0, feasible()));
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    owner.stop();
    owner.carry_pool();
    // Column 9 is all they differ in; column 0 makes both cheaper.
    HighsLp& model = cover.mipsolver->mipdata_->presolvedModel;
    model.row_lower_[0] = 9.0;
    model.integrality_[9] = HighsVarType::kContinuous;
    model.col_cost_[9] = 0.0;
    model.col_cost_[0] = 0.0;
    owner.resume();
    std::vector<heuristics::SolutionQueue::Entry> queued;
    heuristics::SolutionQueue::Entry crowded;
    REQUIRE_FALSE(owner.queue().take(queued, crowded));
    const auto it = std::ranges::find(queued, rejected(), &heuristics::SolutionQueue::Entry::x);
    REQUIRE(it != queued.end());
    const int tag = mode == 0 ? kSolutionSourceFJ : kSolutionSourceLocalMIP;
    REQUIRE(it->source == tag);
    REQUIRE(member_tag(*owner.pool(), rejected()) == tag);
}

// A twin better by the margin is another point: the pool keeps it, tag and all.
TEST_CASE("crowded: resume leaves the tag of a twin better than the incumbent",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    LongLivedSink other(*cover.mipsolver, owner, kSolutionSourceLocalMIP);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    static_cast<void>(offer(other, 10.0, feasible()));
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    owner.stop();
    owner.carry_pool();
    HighsLp& model = cover.mipsolver->mipdata_->presolvedModel;
    model.row_lower_[0] = 9.0;
    model.integrality_[9] = HighsVarType::kContinuous;
    owner.resume();
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFJ);
}

// After a restart HiGHS may hold a point it refused as its incumbent, without
// a bound: never fed, it has no tag to give (#444).
TEST_CASE("crowded: an incumbent without a bound gives no tag", "[long-lived][radius]") {
    const Cover cover;
    HighsMipSolver& mipsolver = *cover.mipsolver;
    LongLivedOwner owner(mipsolver);
    SECTION("resume") {
        LongLivedSink sink(mipsolver, owner, kSolutionSourceFJ);
        REQUIRE(offer(sink, 9.0, rejected()).accepted);
        owner.drain();
        mipsolver.solution_objective_ = 9.0;
        owner.stop();
        owner.carry_pool();
        mipsolver.mipdata_->incumbent = rejected();
        mipsolver.mipdata_->presolvedModel.row_lower_[0] = 9.0;
        owner.resume();
    }
    SECTION("seed") {
        IncumbentSink chain(mipsolver, kSolutionSourceFJ);
        REQUIRE(offer(chain, 9.0, rejected()).accepted);
        mipsolver.mipdata_->incumbent = rejected();
        owner.seed(chain);
    }
    REQUIRE(mipsolver.mipdata_->upper_bound == kHighsInf);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFJ);
}

// Nor does `seed` put it in the pool itself, under the generic tag (#445): not
// after its finder's copy was evicted, and not from the chain's pool, which
// with a radius does not start from it, when the crush dropped that copy.
TEST_CASE("crowded: seed feeds no incumbent without a bound", "[long-lived][radius]") {
    const int mode = GENERATE(0, 1, 2);
    CAPTURE(mode);
    const Cover cover(mode);
    HighsMipSolver& mipsolver = *cover.mipsolver;
    LongLivedOwner owner(mipsolver);
    LongLivedSink sink(mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    owner.drain();
    owner.stop();
    owner.carry_pool();
    mipsolver.solution_objective_ = 9.0;
    mipsolver.mipdata_->incumbent = rejected();
    SECTION("whose finder's copy was evicted") {
        mipsolver.mipdata_->presolvedModel.row_lower_[0] = 9.0;
        owner.resume();
        IncumbentSink chain(mipsolver, kSolutionSourceFPR);
        // Objective 8, infeasible: one column from `rejected`.
        REQUIRE(offer(chain, 8.0, ones(0, 8)).accepted);
        owner.seed(chain);
        REQUIRE(member_tag(*owner.pool(), ones(0, 8)) == kSolutionSourceFPR);
        // At 0 nothing evicts, so the finder's copy stays.
        REQUIRE(member_tag(*owner.pool(), rejected()) ==
                (mode == 0 ? kSolutionSourceFJ : kSolutionSourceNone));
    }
    SECTION("which the crush dropped") {
        owner.resume();
        IncumbentSink chain(mipsolver, kSolutionSourceFPR);
        // At 0 the chain's pool starts from it, as before the option.
        REQUIRE(member_tag(chain, rejected()) ==
                (mode == 0 ? kSolutionSourceHeuristic : kSolutionSourceNone));
        SECTION("and nothing found again") {
            owner.seed(chain);
            REQUIRE(member_tag(*owner.pool(), rejected()) ==
                    (mode == 0 ? kSolutionSourceHeuristic : kSolutionSourceNone));
        }
        SECTION("and the chain found again") {
            REQUIRE(offer(chain, 9.0, rejected()).accepted == (mode != 0));
            owner.seed(chain);
            REQUIRE(member_tag(*owner.pool(), rejected()) ==
                    (mode == 0 ? kSolutionSourceHeuristic : kSolutionSourceFPR));
        }
        SECTION("before the chain found a feasible point") {
            REQUIRE(offer(chain, 11.0, other_feasible()).accepted);
            REQUIRE(cover.incumbent() == other_feasible());
            owner.seed(chain);
            REQUIRE(member_tag(*owner.pool(), other_feasible()) == kSolutionSourceFPR);
            REQUIRE(member_tag(*owner.pool(), rejected()) ==
                    (mode == 0 ? kSolutionSourceHeuristic : kSolutionSourceNone));
        }
    }
}

// A restart that ends the solve runs no `resume`: the pool is swapped at the
// next poll, the last drain or the `[LongLivedPool]` line (#444).
TEST_CASE("crowded: a restart that ends the solve keeps the incumbent's tag",
          "[long-lived][radius]") {
    const int mode = GENERATE(0, 1);
    CAPTURE(mode);
    const Cover cover(mode);
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 10.0, feasible()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    owner.stop();
    owner.carry_pool();
    ++cover.mipsolver->mipdata_->numRestarts;
    SECTION("the same incumbent") {
        REQUIRE(member_tag(*owner.pool(), feasible()) ==
                (mode == 0 ? kSolutionSourceHeuristic : kSolutionSourceFJ));
    }
    SECTION("one HiGHS found during the restart has none to keep") {
        cover.mipsolver->mipdata_->trySolution(better_feasible(), kSolutionSourceHeuristic);
        REQUIRE(cover.incumbent() == better_feasible());
        REQUIRE(member_tag(*owner.pool(), better_feasible()) == kSolutionSourceHeuristic);
    }
}

// The chain's copy of the incumbent has the generic tag, the shared pool's its
// finder's: the remembered tag, the finder's, counts.
TEST_CASE("crowded: seed after a resume takes no tag from the chain's generic copy",
          "[long-lived][radius]") {
    const Cover cover(2);
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 10.0, widened_out()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == widened_out());
    // With `other_feasible`, the members widen the shared pool to 4.
    REQUIRE(offer(sink, 11.0, other_feasible()).accepted);
    for (const auto& x : fillers()) {
        REQUIRE(offer(sink, 44.0, x).accepted);
        owner.drain();
    }
    owner.stop();
    owner.carry_pool();
    owner.resume();
    REQUIRE(owner.pool()->diversity().radius == 4);
    REQUIRE(member_tag(*owner.pool(), widened_out()) == kSolutionSourceFJ);

    IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(offer(chain, 9.0, rejected()).accepted);
    REQUIRE(member_tag(chain, widened_out()) == kSolutionSourceHeuristic);
    owner.seed(chain);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFPR);
    REQUIRE(member_tag(*owner.pool(), widened_out()) == kSolutionSourceFJ);
}

// After a restart the chain runs again over a pool that starts from the
// incumbent, under the generic tag.  Its members may evict the one `resume`
// put in the shared pool.
TEST_CASE("crowded: seed after a resume keeps the incumbent and its tag", "[long-lived][radius]") {
    const int mode = GENERATE(1, 2);
    CAPTURE(mode);
    const Cover cover(mode);
    const std::vector<double> incumbent = mode == 1 ? feasible() : widened_out();
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 10.0, incumbent).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == incumbent);
    owner.stop();
    owner.carry_pool();
    owner.resume();
    REQUIRE(member_tag(*owner.pool(), incumbent) == kSolutionSourceFJ);

    IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(offer(chain, 9.0, rejected()).accepted);
    const WorkerTrace trace{.worker = 0};
    std::vector<SolutionSink::Held> held;
    if (mode == 2) {
        for (const auto& x : fillers()) {
            REQUIRE(chain.offer_held(44.0, x, trace, 0, held).accepted);
        }
    }
    REQUIRE(cover.incumbent() == incumbent);
    owner.seed(chain);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceFPR);
    REQUIRE(member_tag(*owner.pool(), incumbent) == kSolutionSourceFJ);
}

// #438: a better point HiGHS rejects evicts the incumbent before the pool is
// rebuilt, so no member has its tag; the install's is remembered.
TEST_CASE("crowded: seed keeps the tag of an incumbent evicted from the chain's pool",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(offer(chain, 10.0, feasible()).accepted);
    chain.set_source(kSolutionSourceLocalMIP);
    REQUIRE(offer(chain, 9.0, rejected()).accepted);
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(member_tag(chain, feasible()) == kSolutionSourceNone);
    owner.seed(chain);
    REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceLocalMIP);
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceFPR);
}

TEST_CASE("crowded: resume keeps the tag of an incumbent evicted before it",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    LongLivedSink other(*cover.mipsolver, owner, kSolutionSourceLocalMIP);
    REQUIRE(offer(sink, 10.0, feasible()).accepted);
    owner.drain();
    REQUIRE(offer(other, 9.0, rejected()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceNone);
    owner.stop();
    owner.carry_pool();
    SECTION("the same incumbent") {
        owner.resume();
        REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceFJ);
    }
    SECTION("one HiGHS found during the restart has none to keep") {
        cover.mipsolver->mipdata_->trySolution(better_feasible(), kSolutionSourceHeuristic);
        owner.resume();
        REQUIRE(member_tag(*owner.pool(), better_feasible()) == kSolutionSourceHeuristic);
    }
}

TEST_CASE("crowded: seed keeps the tag of an incumbent a slot's point evicted after a resume",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 10.0, feasible()).accepted);
    owner.drain();
    owner.stop();
    owner.carry_pool();
    owner.resume();
    IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
    REQUIRE(member_tag(chain, feasible()) == kSolutionSourceHeuristic);
    LongLivedSink slot(*cover.mipsolver, owner, kSolutionSourceLocalMIP);
    REQUIRE(offer(slot, 9.0, rejected()).accepted);
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceNone);
    SECTION("which still refuses the chain's copy") {
        owner.seed(chain);
        REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceLocalMIP);
    }
    SECTION("which the chain's best evicts in turn") {
        // Objective 8, infeasible: one column from `rejected`, two from the
        // incumbent, whose copy in the chain's pool it leaves.
        REQUIRE(offer(chain, 8.0, ones(0, 8)).accepted);
        REQUIRE(member_tag(chain, feasible()) == kSolutionSourceHeuristic);
        owner.seed(chain);
        REQUIRE(member_tag(*owner.pool(), rejected()) == kSolutionSourceNone);
    }
    REQUIRE(cover.incumbent() == feasible());
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceFJ);
}

TEST_CASE("crowded: seed gives an incumbent the chain did not find no chain tag",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    const auto install = [&] {
        cover.mipsolver->mipdata_->trySolution(feasible(), kSolutionSourceHeuristic);
    };
    SECTION("found before the chain") {
        install();
        IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
        owner.seed(chain);
    }
    SECTION("found before a dispatch") {
        IncumbentSink chain(*cover.mipsolver, kSolutionSourceFPR);
        install();
        chain.set_source(kSolutionSourceLocalMIP);
        owner.seed(chain);
    }
    REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceHeuristic);
}

// With the option at 0, the remembered tag is not used.
TEST_CASE("crowded: without a radius the incumbent's tag is not remembered",
          "[long-lived][radius]") {
    const Cover cover(0);
    LongLivedOwner owner(*cover.mipsolver);
    SECTION("seed copies the chain's member under its own tag") {
        IncumbentSink chain(*cover.mipsolver, kSolutionSourceFJ);
        std::vector<SolutionSink::Held> held;
        const WorkerTrace trace{.worker = 0};
        REQUIRE(chain.offer_held(10.0, feasible(), trace, 0, held).accepted);
        cover.mipsolver->mipdata_->trySolution(feasible(), kSolutionSourceHeuristic);
        chain.set_source(kSolutionSourceLocalMIP);
        owner.seed(chain);
        REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceFJ);
    }
    SECTION("resume feeds under the generic tag") {
        LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
        REQUIRE(offer(sink, 10.0, feasible()).accepted);
        owner.drain();
        REQUIRE(cover.incumbent() == feasible());
        owner.stop();
        owner.carry_pool();
        // Drops the carried copy, as a crush that breaks a row does.
        cover.mipsolver->mipdata_->presolvedModel.row_lower_[0] = 11.0;
        owner.resume();
        REQUIRE(member_tag(*owner.pool(), feasible()) == kSolutionSourceHeuristic);
    }
}

TEST_CASE("crowded: the long-lived drain bounds its failed tries", "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    owner.drain();
    const size_t before = owner.submitted();
    for (int i = 0; i < kMaxCrowdedTries + 2; ++i) {
        REQUIRE_FALSE(offer(sink, 11.0, decoy()).accepted);
        owner.drain();
    }
    REQUIRE(owner.submitted() - before == kMaxCrowdedTries);
    REQUIRE_FALSE(offer(sink, 10.0, feasible()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent().empty());
    // A bound fall refills it.
    REQUIRE(offer(sink, 11.0, other_feasible()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == other_feasible());
    REQUIRE_FALSE(offer(sink, 10.0, feasible()).accepted);
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    owner.stop();
}

TEST_CASE("crowded: a bound the drain's own entries lowered refills the tries at once",
          "[long-lived][radius]") {
    const Cover cover;
    LongLivedOwner owner(*cover.mipsolver);
    LongLivedSink sink(*cover.mipsolver, owner, kSolutionSourceFJ);
    REQUIRE(offer(sink, 9.0, rejected()).accepted);
    owner.drain();
    for (int i = 0; i < kMaxCrowdedTries; ++i) {
        REQUIRE_FALSE(offer(sink, 11.0, decoy()).accepted);
        owner.drain();
    }
    // A point queued between the last failed try and that drain's publish,
    // which a second publish stands in for; then one entry that installs.
    const double inf = std::numeric_limits<double>::infinity();
    owner.queue().publish(0, inf, false, true);
    const std::vector<double>& cost = cover.mipsolver->model_->col_cost_;
    REQUIRE(owner.queue().push_crowded(0, kSolutionSourceFPR, highs_objective(cost, feasible()),
                                       feasible()));
    REQUIRE(owner.queue().push(0, kSolutionSourceFJ, highs_objective(cost, other_feasible()),
                               other_feasible()));
    owner.drain();
    REQUIRE(cover.incumbent() == feasible());
    owner.stop();
}

TEST_CASE("crowded: the queue's crowded slot displaces nothing and keeps the best",
          "[long-lived][radius]") {
    heuristics::SolutionQueue queue;
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> x{1.0, 0.0};
    const HighsObjective entry{.value = 5.0, .magnitude = 1.0};
    for (size_t i = 0; i < heuristics::kLongLivedQueueCapacity; ++i) {
        REQUIRE(queue.push(0, kSolutionSourceFJ, entry, x));
    }
    const HighsObjective better{.value = 2.0, .magnitude = 1.0};
    const HighsObjective worse{.value = 3.0, .magnitude = 1.0};
    REQUIRE(queue.push_crowded(0, kSolutionSourceFJ, worse, x));
    REQUIRE(queue.push_crowded(0, kSolutionSourceFPR, better, x));
    REQUIRE_FALSE(queue.push_crowded(0, kSolutionSourceFJ, worse, x));
    std::vector<heuristics::SolutionQueue::Entry> taken;
    heuristics::SolutionQueue::Entry crowded;
    REQUIRE(queue.take(taken, crowded));
    REQUIRE(taken.size() == heuristics::kLongLivedQueueCapacity);
    REQUIRE(crowded.source == kSolutionSourceFPR);
    REQUIRE_FALSE(queue.take(taken, crowded));

    // Refused: another epoch, no tries left, not clear of the bound.
    REQUIRE_FALSE(queue.push_crowded(1, kSolutionSourceFJ, better, x));
    queue.publish(0, inf, true, false);
    REQUIRE_FALSE(queue.push_crowded(0, kSolutionSourceFJ, better, x));
    queue.publish(0, better.value, true, true);
    REQUIRE_FALSE(queue.push_crowded(0, kSolutionSourceFJ, better, x));
    // A pending one goes with its epoch.
    REQUIRE(queue.push_crowded(0, kSolutionSourceFJ, {.value = 1.0, .magnitude = 1.0}, x));
    REQUIRE(queue.publish(1, inf, true, true) == 1);
    REQUIRE_FALSE(queue.take(taken, crowded));
}
