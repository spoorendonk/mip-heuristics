// FJ's structural personas (#206): row classification, cuOpt's covering and
// exact-k starts, and which slot gets which persona.  Core only, on
// hand-built models small enough to check by eye.

#include "core_test_support.h"
#include "fj.h"
#include "fj_personas.h"
#include "fj_worker.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "Highs.h"
#include "parallel/HighsParallel.h"
#include "structure.h"
#include "test_paths.h"

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace core_test;

namespace {

struct Entry {
    HighsInt col;
    double value;
};

struct Row {
    double lower;
    double upper;
    std::vector<Entry> entries;
};

// A minimisation model with zero costs from its rows; `integrality` sizes
// the columns, binaries are `kInteger` on `[0, 1]`.
HighsLp model(const std::vector<HighsVarType>& integrality, const std::vector<double>& upper,
              const std::vector<Row>& rows) {
    HighsLp lp;
    lp.num_col_ = static_cast<HighsInt>(integrality.size());
    lp.num_row_ = static_cast<HighsInt>(rows.size());
    lp.col_cost_.assign(integrality.size(), 0.0);
    lp.col_lower_.assign(integrality.size(), 0.0);
    lp.col_upper_ = upper;
    lp.integrality_ = integrality;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_.assign(1, 0);
    for (HighsInt col = 0; col < lp.num_col_; ++col) {
        for (size_t r = 0; r < rows.size(); ++r) {
            for (const Entry& e : rows[r].entries) {
                if (e.col == col) {
                    lp.a_matrix_.index_.push_back(static_cast<HighsInt>(r));
                    lp.a_matrix_.value_.push_back(e.value);
                }
            }
        }
        lp.a_matrix_.start_.push_back(static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }
    for (const Row& row : rows) {
        lp.row_lower_.push_back(row.lower);
        lp.row_upper_.push_back(row.upper);
    }
    return lp;
}

HighsLp binary_model(HighsInt ncol, const std::vector<Row>& rows) {
    return model(std::vector<HighsVarType>(static_cast<size_t>(ncol), HighsVarType::kInteger),
                 std::vector<double>(static_cast<size_t>(ncol), 1.0), rows);
}

// x0 + x1 >= 1, x1 + x2 >= 1, x2 + x3 >= 1 over binaries.
HighsLp chain_cover() {
    return binary_model(4, {{1, kHighsInf, {{0, 1}, {1, 1}}},
                            {1, kHighsInf, {{1, 1}, {2, 1}}},
                            {1, kHighsInf, {{2, 1}, {3, 1}}}});
}

}  // namespace

TEST_CASE("personas: every row kind is detected", "[core][fj_personas]") {
    using V = HighsVarType;
    // b0..b5 binary, i6 integer in [0, 10], c7 continuous in [0, 10].
    const HighsLp lp =
        model({V::kInteger, V::kInteger, V::kInteger, V::kInteger, V::kInteger, V::kInteger,
               V::kInteger, V::kContinuous},
              {1, 1, 1, 1, 1, 1, 10, 10},
              {
                  {1, 1, {{0, 1}, {1, 1}, {2, 1}}},           // partitioning, exact-k 1
                  {-kHighsInf, 1, {{0, 1}, {1, 1}}},          // packing
                  {1, kHighsInf, {{2, 1}, {3, 1}}},           // covering
                  {4, 4, {{0, 2}, {1, 2}, {2, 2}, {3, 2}}},   // cardinality, exact-k 2
                  {-kHighsInf, 2, {{3, 1}, {4, 1}, {5, 1}}},  // cardinality (<= 2)
                  {-kHighsInf, 0, {{6, 1}, {7, -1}}},         // precedence
                  {0, 0, {{7, 1}, {6, -1}, {5, -1}}},         // flow conservation
                  {2, kHighsInf, {{6, 3}, {7, 1}}},           // general
                  {0, kHighsInf, {{4, 1}, {5, 1}}},           // binds nothing: general
                  {-kHighsInf, 5, {{0, 1}, {1, 1}}},          // binds nothing: general
                  {1, 1, {{0, 1}, {1, 0.5}}},                 // mixed coefficients: general
              });
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);

    CHECK(structure.count_of(RowKind::kPartitioning) == 1);
    CHECK(structure.count_of(RowKind::kPacking) == 1);
    CHECK(structure.count_of(RowKind::kCovering) == 1);
    CHECK(structure.count_of(RowKind::kCardinality) == 2);
    CHECK(structure.count_of(RowKind::kPrecedence) == 1);
    CHECK(structure.count_of(RowKind::kFlowConservation) == 1);
    CHECK(structure.count_of(RowKind::kGeneral) == 4);
    // Partitioning, covering and the `= 4` row bind from below; packing and
    // the `<= 2` row do not.
    CHECK(structure.lower_bound_rows == 3);
    REQUIRE(structure.exact_k.size() == 2);
    CHECK(structure.exact_k[0].row == 0);
    CHECK(structure.exact_k[0].k == 1);
    CHECK(structure.exact_k[1].row == 3);
    CHECK(structure.exact_k[1].k == 2);
}

TEST_CASE("personas: the covering start repairs a chain cover from all zeros",
          "[core][fj_personas]") {
    const HighsLp lp = chain_cover();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    std::vector<double> x(4, 0.0);
    StartBudget budget(s.exec);
    REQUIRE(count_violated_rows(s.problem, x, budget) == 3);
    REQUIRE(greedy_covering_start(s.problem, x, budget));
    CHECK(count_violated_rows(s.problem, x, budget) == 0);
    CHECK(is_feasible(lp, x));
}

TEST_CASE("personas: a start the covering step cannot improve comes back unchanged",
          "[core][fj_personas]") {
    const HighsLp lp = chain_cover();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const std::vector<double> feasible = {0, 1, 1, 0};
    std::vector<double> x = feasible;
    StartBudget budget(s.exec);
    CHECK_FALSE(greedy_covering_start(s.problem, x, budget));
    CHECK(x == feasible);
}

TEST_CASE("personas: the exact-k start fills narrow rows first, low degree first",
          "[core][fj_personas]") {
    // x0 + x1 + x2 = 1 and x2 + x3 = 1.  The width-2 row goes first and
    // takes x3 (degree 1) over x2 (degree 2), which leaves the wide row
    // x0; x1 and x2 are set to 0.
    const HighsLp lp =
        binary_model(4, {{1, 1, {{0, 1}, {1, 1}, {2, 1}}}, {1, 1, {{2, 1}, {3, 1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(structure.exact_k.size() == 2);
    std::vector<double> x(4, 0.0);
    StartBudget budget(s.exec);
    REQUIRE(exact_k_start(s.problem, structure.exact_k, x, budget));
    CHECK(x == std::vector<double>{1, 0, 0, 1});
}

TEST_CASE("personas: an exact-k start that leaves no fewer violated rows is dropped",
          "[core][fj_personas]") {
    // x0 + x1 = 1 from (0, 1), which satisfies it: the exact-k pick (1, 0)
    // leaves no fewer violated rows, so the start is kept as it was.
    const HighsLp lp = binary_model(2, {{1, 1, {{0, 1}, {1, 1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    std::vector<double> x = {0, 1};
    StartBudget budget(s.exec);
    CHECK_FALSE(exact_k_start(s.problem, structure.exact_k, x, budget));
    CHECK(x == std::vector<double>{0, 1});
}

TEST_CASE("personas: an empty start becomes the bound start, then the persona's",
          "[core][fj_personas]") {
    const HighsLp lp = chain_cover();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    std::vector<double> start;
    StartBudget budget(s.exec);
    apply_persona(FjPersona::kCovering, s.problem, structure, start, budget);
    REQUIRE(start.size() == 4);
    CHECK(is_feasible(lp, start));
}

// ── The start's charge and deadline (#326) ──

TEST_CASE("personas: a start on a bundled MIP is charged its passes over the rows",
          "[core][fj_personas]") {
    // issue-2095's `= 1` binary rows bind from below and are exact-k rows.
    Highs highs;
    highs.setOptionValue("output_flag", false);
    REQUIRE(highs.readModel(instances_dir() + "/issue-2095.mps") == HighsStatus::kOk);
    const HighsLp& lp = highs.getLp();
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(structure.lower_bound_rows > 0);
    for (const FjPersona persona : {FjPersona::kCovering, FjPersona::kExactK}) {
        std::vector<double> start;
        StartBudget budget(s.exec);
        apply_persona(persona, s.problem, structure, start, budget);
        CHECK_FALSE(budget.expired());
        // At least the covering step's two counts of every row.
        CHECK(budget.effort() >= 2 * s.problem.nnz);
    }
    // A seeded slot builds no start, so is charged nothing.
    std::vector<double> start;
    StartBudget seeded(s.exec);
    apply_persona(FjPersona::kSeeded, s.problem, structure, start, seeded);
    CHECK(seeded.effort() == 0);
}

TEST_CASE("personas: a start past the deadline returns at once, unchanged", "[core][fj_personas]") {
    const HighsLp lp = chain_cover();
    Highs highs;
    Setup s(lp, highs.getOptions().log_options);
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    const RowStructure structure = detect_structure(s.problem);
    const std::vector<double> zeros(4, 0.0);
    for (const FjPersona persona : {FjPersona::kCovering, FjPersona::kExactK}) {
        std::vector<double> start = zeros;
        StartBudget budget(s.exec);
        apply_persona(persona, s.problem, structure, start, budget);
        CHECK(budget.expired());
        CHECK(budget.effort() == 0);
        CHECK(start == zeros);
        std::vector<double> empty;
        StartBudget again(s.exec);
        apply_persona(persona, s.problem, structure, empty, again);
        CHECK(empty.empty());
    }
    // Each step keeps its input, never a result the deadline cut short.
    std::vector<double> x = zeros;
    StartBudget budget(s.exec);
    CHECK_FALSE(greedy_covering_start(s.problem, x, budget));
    CHECK(x == zeros);
    // chain_cover has no exact-k rows, so the exact-k step is cut on a model
    // that has them, or it would stop at its empty-rows exit instead.
    const HighsLp exact =
        binary_model(4, {{1, 1, {{0, 1}, {1, 1}, {2, 1}}}, {1, 1, {{2, 1}, {3, 1}}}});
    Setup e(exact, highs.getOptions().log_options);
    e.exec.stop = &stopped;
    const RowStructure exact_structure = detect_structure(e.problem);
    REQUIRE_FALSE(exact_structure.exact_k.empty());
    StartBudget exact_budget(e.exec);
    CHECK_FALSE(exact_k_start(e.problem, exact_structure.exact_k, x, exact_budget));
    CHECK(exact_budget.expired());
    CHECK(x == zeros);
}

namespace {

// Every worker start `fj` hands over while the guard lives.
struct StartLog {
    std::mutex mutex;
    std::vector<fj::WorkerStartForTest> starts;
    std::vector<std::vector<double>> points;
    // Raised once `stop_after` slots, if set, have each built a first worker.
    std::atomic<bool> stop{false};
    size_t stop_after = 0;
    size_t first_starts = 0;

    StartLog() {
        fj::set_start_observer_for_test([this](const fj::WorkerStartForTest& start) {
            const std::scoped_lock lock(mutex);
            starts.push_back(start);
            points.emplace_back(start.start.begin(), start.start.end());
            starts.back().start = {};
            first_starts += start.rebuild ? 0 : 1;
            if (stop_after > 0 && first_starts >= stop_after) {
                stop.store(true);
            }
        });
    }
    ~StartLog() { fj::set_start_observer_for_test({}); }
    StartLog(const StartLog&) = delete;
    StartLog& operator=(const StartLog&) = delete;
    StartLog(StartLog&&) = delete;
    StartLog& operator=(StartLog&&) = delete;

    // The first start of `slot`, which must have one.
    std::vector<double> first(int slot) {
        for (size_t i = 0; i < starts.size(); ++i) {
            if (starts[i].slot == slot && !starts[i].rebuild) {
                return points[i];
            }
        }
        FAIL("slot " << slot << " has no first start");
        return {};
    }
};

}  // namespace

TEST_CASE("personas: fj::run charges the structure pass and the start to the dispatch",
          "[core][fj_personas]") {
    // x0 + x1 >= 1 and x0 + x1 <= 0 over binaries: a covering row, and no
    // feasible point, so nothing reaches the pool and every slot's first
    // attempt is the same whatever the threads do.  Covering is lane 3, so
    // four slots.  A search total of one unit past the structure pass and
    // lane 3's read of the costs (#366) lets each slot that starts before the
    // first attempt ends build its worker and run that attempt alone, so the
    // dispatch's effort is that pass and that read plus the first
    // attempts of the slots that built one: slots 0 to 2's, computed here by
    // workers built as `fj::run` builds them, and slot 3's, its start's
    // charge alone, since that fills the one-unit cap.  This pins the pass
    // on every schedule and the start's charge when slot 3 runs, which it
    // may not when another ends first; the charge itself is pinned above.
    const HighsLp lp =
        binary_model(2, {{1, kHighsInf, {{0, 1}, {1, 1}}}, {-kHighsInf, 0, {{0, 1}, {1, 1}}}});
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs::parallel::initialize_scheduler();
    Setup s(lp, highs.getOptions().log_options);
    constexpr int kSlots = 4;
    s.exec.num_workers = kSlots;
    const RowStructure structure = detect_structure(s.problem);
    for (size_t slot = 0; slot + 1 < kSlots; ++slot) {
        REQUIRE(lane_persona(structure, s.problem.nnz, slot) == FjPersona::kSeeded);
    }
    REQUIRE(lane_persona(structure, s.problem.nnz, 3) == FjPersona::kCovering);

    constexpr size_t kLarge = size_t{1} << 40;
    const HeuristicBudget budget{.total = s.problem.nnz + static_cast<size_t>(s.problem.ncol) + 1,
                                 .per_worker = kLarge,
                                 .attempt_cap = kLarge,
                                 .stale = kLarge,
                                 .worker_stale = kLarge,
                                 .fj_personas = true};

    std::vector<double> persona_start;
    StartBudget start_budget(s.exec);
    apply_persona(FjPersona::kCovering, s.problem, structure, persona_start, start_budget);
    const size_t start_effort = start_budget.effort();
    REQUIRE(start_effort > 0);

    const uint32_t seed = s.exec.base_seed - kBaseSeedOffset;
    SolutionSink scratch(*s.problem.integrality, 0);
    // Each slot's first attempt as the dispatch books it, with its lane's
    // weight policy (#366).
    std::array<size_t, kSlots> booked{};
    for (int slot = 0; slot + 1 < kSlots; ++slot) {
        FjWorker worker(s.problem, s.exec, scratch, kLarge, kLarge,
                        seed + static_cast<uint32_t>(slot), {}, WorkerTrace{slot, 0});
        worker.set_weight_policy(lane_weight_policy(static_cast<size_t>(slot), false));
        booked[slot] = worker.run_attempt(1).effort;
    }
    booked[3] = start_effort;
    REQUIRE(scratch.accepted() == 0);

    SolutionSink sink(*s.problem.integrality, 0);
    StartLog log;
    const DispatchOutcome outcome = fj::run(s.problem, budget, s.exec, sink);
    // The structure pass, and lane 3's read of the costs.
    REQUIRE(lane_reads_objective(3));
    size_t expected = s.problem.nnz + static_cast<size_t>(s.problem.ncol);
    for (const fj::WorkerStartForTest& start : log.starts) {
        REQUIRE_FALSE(start.rebuild);
        expected += booked[static_cast<size_t>(start.slot)];
    }
    REQUIRE_FALSE(log.starts.empty());
    CHECK(outcome.effort == expected);
}

namespace {

// `lane_persona` for slots 0..31, so the wrap at 16 is covered too.
std::vector<FjPersona> lane_personas(const RowStructure& structure, size_t nnz) {
    std::vector<FjPersona> out;
    out.reserve(2 * kLanePeriod);
    for (size_t slot = 0; slot < 2 * kLanePeriod; ++slot) {
        out.push_back(lane_persona(structure, nnz, slot));
    }
    return out;
}

// What `lane_personas` gives when every lane in `lanes` takes `persona`
// and every other is seeded.
std::vector<FjPersona> on_lanes(std::initializer_list<std::pair<size_t, FjPersona>> lanes) {
    std::vector<FjPersona> out(2 * kLanePeriod, FjPersona::kSeeded);
    for (const auto& [lane, persona] : lanes) {
        out[lane] = out[lane + kLanePeriod] = persona;
    }
    return out;
}

}  // namespace

TEST_CASE("personas: each lane takes its persona as far as the structure supports it",
          "[core][fj_personas]") {
    using P = FjPersona;
    const RowStructure none;
    CHECK(lane_personas(none, 10) == on_lanes({}));

    // Packing and `<= k` rows hold at the bound start: no covering lane.
    RowStructure packing;
    packing.count[static_cast<size_t>(RowKind::kPacking)] = 3;
    packing.count[static_cast<size_t>(RowKind::kCardinality)] = 2;
    CHECK(lane_personas(packing, 10) == on_lanes({}));

    // cuOpt's covering lanes, and lane 8's exact-k falls back to covering.
    RowStructure cover;
    cover.count[static_cast<size_t>(RowKind::kCovering)] = 3;
    cover.lower_bound_rows = 3;
    const auto covering = on_lanes({{3, P::kCovering},
                                    {8, P::kCovering},
                                    {10, P::kCovering},
                                    {11, P::kCovering},
                                    {12, P::kCovering}});
    CHECK(lane_personas(cover, 10) == covering);

    // Only `= 0` exact-k rows: nothing for the exact-k start to set.
    RowStructure zero_k = cover;
    zero_k.exact_k.push_back({0, 0});
    CHECK(lane_personas(zero_k, 10) == covering);

    RowStructure both = cover;
    both.exact_k.push_back({0, 1});
    CHECK(lane_personas(both, 10) == on_lanes({{3, P::kCovering},
                                               {8, P::kExactK},
                                               {10, P::kCovering},
                                               {11, P::kCovering},
                                               {12, P::kCovering}}));
    // Exact-k rows alone: lane 8 only.
    RowStructure exact;
    exact.exact_k.push_back({0, 1});
    CHECK(lane_personas(exact, 10) == on_lanes({{8, P::kExactK}}));
    CHECK(lane_personas(both, kPersonaNnzLimit + 1) == on_lanes({}));
}

TEST_CASE("personas: with a point, lane 0 and odd lanes keep it, even lanes drop it",
          "[core][fj_personas]") {
    for (size_t slot = 0; slot < 2 * kLanePeriod; ++slot) {
        const size_t lane = slot % kLanePeriod;
        CHECK(lane_ignores_point(slot) == (lane != 0 && lane % 2 == 0));
        CHECK(is_exchange_slot(slot) == (lane == 1 || lane == 7 || lane == 11 || lane == 15));
    }

    const HighsLp lp = chain_cover();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    // All zeros violates every row, and is also the bound start: a lane
    // that drops it and is seeded starts empty, one that keeps it keeps it
    // even with a persona, and one that drops it and has a persona builds
    // the covering start from the bound start.
    const std::vector<double> zeros(4, 0.0);
    std::vector<double> covered;
    StartBudget cover_budget(s.exec);
    apply_persona(FjPersona::kCovering, s.problem, structure, covered, cover_budget);
    REQUIRE(covered != zeros);
    REQUIRE(is_feasible(lp, covered));
    const auto lane_start = [&](size_t slot, const std::vector<double>& point) {
        std::vector<double> start = point;
        StartBudget budget(s.exec);
        apply_lane_start(slot, lane_persona(structure, s.problem.nnz, slot), s.problem, structure,
                         start, budget);
        return start;
    };
    CHECK(lane_start(0, zeros) == zeros);
    CHECK(lane_start(1, zeros) == zeros);
    CHECK(lane_start(2, zeros).empty());
    CHECK(lane_start(3, zeros) == zeros);
    CHECK(lane_start(10, zeros) == covered);
    CHECK(lane_start(16, zeros) == zeros);
    // With no point, every lane with a persona applies it.
    CHECK(lane_start(3, {}) == covered);
    CHECK(lane_start(11, {}) == covered);
    CHECK(lane_start(1, {}).empty());
}

TEST_CASE("personas: fj::run seeds lanes from the pool's point by cuOpt's rule",
          "[core][fj_personas]") {
    // chain_cover, maximising the ones: all ones is its one optimum, so the
    // pool's best stays that point whatever the slots find.  Lane 1 keeps it
    // as slot 0 does; lane 2 drops it and has no persona.  The run stops
    // once every slot has built its first worker, not on a total the first
    // slots could spend before a late one starts; the total is only a fuse.
    // A slot without a thread waits for a peer to end, which is that stop:
    // so a thread per slot.  Lane 8, which needs nine, is checked on a
    // long-lived slot below.
    HighsLp lp = chain_cover();
    lp.col_cost_.assign(4, -1.0);
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs::parallel::initialize_scheduler();
    constexpr int kSlots = 3;
    if (highs::parallel::num_threads() < kSlots) {
        SKIP("a thread per slot is needed");
    }
    Setup s(lp, highs.getOptions().log_options);
    s.exec.num_workers = kSlots;
    const std::vector<double> ones(4, 1.0);
    SolutionSink sink(*s.problem.integrality, 0);
    REQUIRE(sink.offer(-4.0, ones, WorkerTrace{}, 0).accepted);

    constexpr size_t kLarge = size_t{1} << 40;
    const HeuristicBudget budget{.total = kLarge,
                                 .per_worker = kLarge,
                                 .attempt_cap = 1024,
                                 .stale = kLarge,
                                 .worker_stale = kLarge,
                                 .fj_personas = true};
    StartLog log;
    log.stop_after = kSlots;
    s.exec.stop = &log.stop;
    fj::run(s.problem, budget, s.exec, sink);

    CHECK(log.first(0) == ones);
    CHECK(log.first(1) == ones);
    CHECK(log.first(2).empty());
}

TEST_CASE("personas: a long-lived slot starts as its lane and keeps its exchange",
          "[core][fj_personas]") {
    // Two `= 1` rows over binaries: exact-k rows, so lane 8 takes the
    // exact-k start and lane 1 the exchange.  The source serves a feasible
    // point the exact-k start does not build, (0, 1, 0, 1); a patience of
    // one unit rebuilds the worker after every attempt that moves nothing.
    const HighsLp lp = binary_model(4, {{1, 1, {{0, 1}, {1, 1}}}, {1, 1, {{2, 1}, {3, 1}}}});
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const Setup s(lp, highs.getOptions().log_options);
    const std::vector<double> point{0, 1, 0, 1};
    const RestartSource source = [&](Rng& /*rng*/, std::vector<double>& out) {
        out = point;
        return true;
    };
    // FJ checks its cap only at a callback, every half million or so, so
    // the total allows a few dozen attempts.
    HeuristicBudget budget = make_until_stopped_budget(1024, 1);
    budget.total = size_t{1} << 24;
    budget.fj_personas = true;
    budget.fj_exchange = true;

    const auto run_slot = [&](int slot) {
        auto log = std::make_unique<StartLog>();
        SolutionSink sink(*s.problem.integrality, 0);
        REQUIRE(fj::run_until_stopped(s.problem, budget, s.exec, slot, source, sink) > 0);
        return log;
    };
    {
        const auto log = run_slot(1);
        CHECK(log->first(1) == point);
        size_t rebuilds = 0;
        for (const fj::WorkerStartForTest& start : log->starts) {
            CHECK(start.exchange);
            rebuilds += start.rebuild ? 1 : 0;
        }
        CHECK(rebuilds > 0);
    }
    {
        const auto log = run_slot(8);
        const std::vector<double> lane8 = log->first(8);
        CHECK(lane8 != point);
        CHECK(is_feasible(lp, lane8));
        for (const fj::WorkerStartForTest& start : log->starts) {
            CHECK_FALSE(start.exchange);
        }
    }
    CHECK(run_slot(2)->first(2).empty());
}

// cuOpt's LP start (#217).  i0 integer in [0, 10], c1 continuous in
// [0, 10], b2 binary; one row so the model has one.
TEST_CASE("personas: the LP start clamps, keeps integral values, rounds by fraction",
          "[core][fj_personas]") {
    using V = HighsVarType;
    const HighsLp lp = model({V::kInteger, V::kContinuous, V::kInteger}, {10, 10, 1},
                             {{-kHighsInf, 20, {{0, 1}, {1, 1}, {2, 1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    Rng rng(7);
    std::vector<double> x;
    // Clamped into the bounds; the integral value and the continuous one
    // pass through.
    REQUIRE(lp_rounded_start(s.problem, std::vector<double>{3.0, 12.5, -0.2}, rng, x));
    CHECK(x == std::vector<double>{3, 10, 0});
    // A fractional value rounds to one of its two neighbours, and over many
    // draws to both: up with probability its fractional part.
    int up = 0;
    constexpr int kDraws = 200;
    for (int i = 0; i < kDraws; ++i) {
        REQUIRE(lp_rounded_start(s.problem, std::vector<double>{2.25, 4.5, 0.5}, rng, x));
        REQUIRE((x[0] == 2.0 || x[0] == 3.0));
        CHECK(x[1] == 4.5);
        up += x[0] == 3.0 ? 1 : 0;
    }
    CHECK(up > 0);
    CHECK(up < kDraws / 2);
}

TEST_CASE("personas: the LP start gives up where cuOpt drops it", "[core][fj_personas]") {
    using V = HighsVarType;
    Highs highs;
    Rng rng(7);
    std::vector<double> x;
    // A continuous column with no finite bound and an infinite LP value.
    HighsLp free_col = model({V::kContinuous}, {kHighsInf}, {{-kHighsInf, 1, {{0, 1}}}});
    free_col.col_lower_ = {-kHighsInf};
    const Setup free_setup(free_col, highs.getOptions().log_options);
    CHECK_FALSE(lp_rounded_start(free_setup.problem, std::vector<double>{kHighsInf}, rng, x));
    // A NaN LP value on a bounded column: the clamp would land it on a bound.
    HighsLp boxed = model({V::kContinuous}, {kHighsInf}, {{-kHighsInf, 1, {{0, 1}}}});
    boxed.col_lower_ = {0.0};
    boxed.col_upper_ = {1.0};
    const Setup boxed_setup(boxed, highs.getOptions().log_options);
    CHECK_FALSE(lp_rounded_start(boxed_setup.problem,
                                 std::vector<double>{std::numeric_limits<double>::quiet_NaN()}, rng,
                                 x));
    // An integer column with no integral value in its bounds is cuOpt's
    // other give-up, but the core `make_problem` refuses such a model, so
    // no view reaches it here.
}
