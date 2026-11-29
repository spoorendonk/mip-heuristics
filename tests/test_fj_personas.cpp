// FJ's structural personas (#206): row classification, cuOpt's covering and
// exact-k starts, and which slot gets which persona.  Core only, on
// hand-built models small enough to check by eye.

#include "core_test_support.h"
#include "fj.h"
#include "fj_personas.h"
#include "fj_substitution.h"
#include "fj_worker.h"
#include "heuristic_common.h"
#include "heuristic_context.h"
#include "Highs.h"
#include "parallel/HighsParallel.h"
#include "structure.h"
#include "test_paths.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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
    // Column-wise by counting, each column's rows in row order.
    std::vector<HighsInt>& start = lp.a_matrix_.start_;
    start.assign(integrality.size() + 1, 0);
    for (const Row& row : rows) {
        for (const Entry& e : row.entries) {
            ++start[e.col + 1];
        }
    }
    for (size_t col = 0; col < integrality.size(); ++col) {
        start[col + 1] += start[col];
    }
    std::vector<HighsInt> next(start.begin(), start.end() - 1);
    lp.a_matrix_.index_.resize(static_cast<size_t>(start.back()));
    lp.a_matrix_.value_.resize(static_cast<size_t>(start.back()));
    for (size_t r = 0; r < rows.size(); ++r) {
        for (const Entry& e : rows[r].entries) {
            const HighsInt at = next[e.col]++;
            lp.a_matrix_.index_[at] = static_cast<HighsInt>(r);
            lp.a_matrix_.value_[at] = e.value;
        }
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

// Every persona that builds a start.
constexpr std::array kStartPersonas = {FjPersona::kCovering,           FjPersona::kExactK,
                                       FjPersona::kPrecedence,         FjPersona::kCompletion,
                                       FjPersona::kCoveringCompletion, FjPersona::kAmbiguousLock,
                                       FjPersona::kOrdinalMidpoint,    FjPersona::kAffine};

// A worker's effort for a start on a bundled MIP, so the affine start's
// share of it (`affine_effort_cap`) stays far below `kAffineEffortCap`.
constexpr size_t kBundledLaneEffort = 2'000'000;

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
    // Covering, the general `>= 2` row and the `>= 0` one have no upper side.
    CHECK(structure.lower_only_rows == 3);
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
    apply_persona(FjPersona::kCovering, false, s.problem, structure, 0, start, budget);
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
    REQUIRE(affine_start_applies(structure));
    for (const FjPersona persona : kStartPersonas) {
        std::vector<double> start;
        StartBudget budget(s.exec, kBundledLaneEffort);
        apply_persona(persona, false, s.problem, structure, 0, start, budget);
        CHECK_FALSE(budget.expired());
        // At least the covering step's two counts of every row.
        CHECK(budget.effort() >= 2 * s.problem.nnz);
    }
    // A seeded slot builds no start, so is charged nothing.
    std::vector<double> start;
    StartBudget seeded(s.exec);
    apply_persona(FjPersona::kSeeded, false, s.problem, structure, 0, start, seeded);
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
    for (const FjPersona persona : kStartPersonas) {
        std::vector<double> start = zeros;
        StartBudget budget(s.exec);
        apply_persona(persona, false, s.problem, structure, 0, start, budget);
        CHECK(budget.expired());
        CHECK(budget.effort() == 0);
        CHECK(start == zeros);
        std::vector<double> empty;
        StartBudget again(s.exec);
        apply_persona(persona, false, s.problem, structure, 0, empty, again);
        CHECK(empty.empty());
    }
    // Each step keeps its input, never a result the deadline cut short.
    std::vector<double> x = zeros;
    StartBudget budget(s.exec);
    CHECK_FALSE(greedy_covering_start(s.problem, x, budget));
    CHECK(x == zeros);
    // The unconditional steps too: a step the deadline cuts writes nothing.
    CHECK_FALSE(lock_weighted_start(s.problem, x, budget));
    Rng rng = ambiguous_lock_rng(0);
    CHECK_FALSE(ambiguous_lock_start(s.problem, rng, x, budget));
    CHECK_FALSE(anchor_repair(s.problem, x, budget));
    CHECK_FALSE(structural_completion_start(s.problem, structure, x, budget));
    // The chain cover's rows are all lower-only, so it passes the gate and
    // returns on the deadline (its own cut test is on a model it changes).
    REQUIRE(precedence_start_applies(structure));
    CHECK_FALSE(precedence_completion_start(s.problem, structure, x, budget));
    CHECK(x == zeros);
    // chain_cover has no exact-k rows, so the exact-k step is cut on a model
    // that has them, or it would stop at its empty-rows exit instead (the
    // ordinal midpoint's cut has its own test, on a model past its gate).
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
    std::vector<std::vector<double>> uppers;

    StartLog() {
        fj::set_start_observer_for_test([this](const fj::WorkerStartForTest& start) {
            const std::scoped_lock lock(mutex);
            starts.push_back(start);
            points.emplace_back(start.start.begin(), start.start.end());
            uppers.emplace_back(start.upper.begin(), start.upper.end());
            starts.back().start = {};
            starts.back().upper = {};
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
    // four slots; lane 1 is the completion (#369).  A search total of one
    // unit past the structure pass and lane 3's read of the costs (#366)
    // lets each slot that starts before the first attempt ends build its
    // worker and run that attempt alone, so the dispatch's effort is that
    // pass and that read plus the first attempts of the slots that built
    // one: seeded slot 0's, computed here by a worker built as `fj::run`
    // builds it, and persona slots 1 and 3's and slot 2's, which propagates
    // (#386), each its start's charge alone, since that fills the one-unit
    // cap.  This pins the pass on every schedule and a start's charge when
    // its slot runs, which it may not when another ends first; the charge
    // itself is pinned above.
    const HighsLp lp =
        binary_model(2, {{1, kHighsInf, {{0, 1}, {1, 1}}}, {-kHighsInf, 0, {{0, 1}, {1, 1}}}});
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs::parallel::initialize_scheduler();
    Setup s(lp, highs.getOptions().log_options);
    constexpr int kSlots = 4;
    s.exec.num_workers = kSlots;
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(lane_persona(structure, s.problem.nnz, 0) == FjPersona::kSeeded);
    REQUIRE(lane_persona(structure, s.problem.nnz, 1) == FjPersona::kCompletion);
    REQUIRE(lane_persona(structure, s.problem.nnz, 2) == FjPersona::kSeeded);
    REQUIRE(lane_persona(structure, s.problem.nnz, 3) == FjPersona::kCovering);

    constexpr size_t kLarge = size_t{1} << 40;
    const HeuristicBudget budget{.total = s.problem.nnz + static_cast<size_t>(s.problem.ncol) + 1,
                                 .per_worker = kLarge,
                                 .attempt_cap = kLarge,
                                 .stale = kLarge,
                                 .worker_stale = kLarge,
                                 .fj_personas = true};

    const uint32_t seed = s.exec.base_seed - kBaseSeedOffset;
    SolutionSink scratch(*s.problem.integrality, 0);
    // Each slot's first attempt as the dispatch books it, with its lane's
    // weight policy (#366) and move policy (#367; no slot is lane 9's, so
    // the hub is never read).
    std::array<size_t, kSlots> booked{};
    for (int slot = 0; slot < kSlots; ++slot) {
        const uint32_t slot_seed = seed + static_cast<uint32_t>(slot);
        const FjPersona persona = lane_persona(structure, s.problem.nnz, static_cast<size_t>(slot));
        // Slot 2 is seeded but propagates (#386): its start's charge is the
        // propagation's.
        const bool propagates = lane_propagates(static_cast<size_t>(slot));
        if (persona == FjPersona::kSeeded && !propagates) {
            FjWorker worker(s.problem, s.exec, scratch, kLarge, kLarge, slot_seed, {},
                            WorkerTrace{slot, 0});
            worker.set_weight_policy(lane_weight_policy(static_cast<size_t>(slot), false));
            worker.set_move_policy(
                lane_move_policy(static_cast<size_t>(slot), false, s.exec.base_seed));
            booked[slot] = worker.run_attempt(1).effort;
            continue;
        }
        std::vector<double> persona_start;
        StartBudget start_budget(s.exec);
        LaneDomains domains;
        apply_persona(persona, false, s.problem, structure, slot_seed, persona_start, start_budget,
                      propagates ? &domains : nullptr);
        booked[slot] = start_budget.effort();
        REQUIRE(booked[slot] > 0);
    }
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

// What `lane_personas` gives when every lane in `lanes` takes `persona`,
// the completion lanes (#369), lane 5's p-median start (#396) and lane 6's
// unit-commitment start (#397) take theirs, which need no structure, and
// every other is seeded.
std::vector<FjPersona> on_lanes(std::initializer_list<std::pair<size_t, FjPersona>> lanes) {
    std::vector<FjPersona> out(2 * kLanePeriod, FjPersona::kSeeded);
    const std::array<std::pair<size_t, FjPersona>, 7> completion = {{
        {1, FjPersona::kCompletion},
        {5, FjPersona::kPmedian},
        {6, FjPersona::kUnitCommitment},
        {9, FjPersona::kCompletion},
        {11, FjPersona::kCoveringCompletion},
        {12, FjPersona::kAmbiguousLock},
        {15, FjPersona::kOrdinalMidpoint},
    }};
    for (const auto& [lane, persona] : completion) {
        out[lane] = out[lane + kLanePeriod] = persona;
    }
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
    const auto covering = on_lanes({{3, P::kCovering}, {8, P::kCovering}, {10, P::kCovering}});
    CHECK(lane_personas(cover, 10) == covering);

    // Only `= 0` exact-k rows: nothing for the exact-k start to set.
    RowStructure zero_k = cover;
    zero_k.exact_k.push_back({0, 0});
    CHECK(lane_personas(zero_k, 10) == covering);

    RowStructure both = cover;
    both.exact_k.push_back({0, 1});
    CHECK(lane_personas(both, 10) ==
          on_lanes({{3, P::kCovering}, {8, P::kExactK}, {10, P::kCovering}}));
    // Exact-k rows alone: lane 8 only, beside the completion lanes.
    RowStructure exact;
    exact.exact_k.push_back({0, 1});
    CHECK(lane_personas(exact, 10) == on_lanes({{8, P::kExactK}}));

    // Nine rows in ten lower-only: lane 8 takes the precedence start (#370),
    // whatever else the model has; one fewer and it falls back.
    RowStructure precedence;
    precedence.count[static_cast<size_t>(RowKind::kGeneral)] = 10;
    precedence.lower_only_rows = 9;
    CHECK(lane_personas(precedence, 10) == on_lanes({{8, P::kPrecedence}}));
    RowStructure precedence_cover = cover;
    precedence_cover.count[static_cast<size_t>(RowKind::kGeneral)] = 7;
    precedence_cover.lower_only_rows = 9;
    CHECK(lane_personas(precedence_cover, 10) ==
          on_lanes({{3, P::kCovering}, {8, P::kPrecedence}, {10, P::kCovering}}));
    precedence.lower_only_rows = 8;
    CHECK(lane_personas(precedence, 10) == on_lanes({}));
    precedence_cover.lower_only_rows = 8;
    CHECK(lane_personas(precedence_cover, 10) == covering);
    // An equality row with an unfixed column: lanes 2 and 4 take the affine
    // start (#371), whatever else the model has; lane 11 runs it last.
    RowStructure affine;
    affine.affine_rows = 1;
    CHECK(lane_personas(affine, 10) == on_lanes({{2, P::kAffine}, {4, P::kAffine}}));
    RowStructure affine_cover = cover;
    affine_cover.affine_rows = 1;
    CHECK(lane_personas(affine_cover, 10) == on_lanes({{2, P::kAffine},
                                                       {3, P::kCovering},
                                                       {4, P::kAffine},
                                                       {8, P::kCovering},
                                                       {10, P::kCovering}}));
    CHECK(lane_personas(affine, kPersonaNnzLimit + 1) ==
          std::vector<FjPersona>(2 * kLanePeriod, P::kSeeded));
    // Above the limit every lane is seeded, the completion lanes too.
    CHECK(lane_personas(both, kPersonaNnzLimit + 1) ==
          std::vector<FjPersona>(2 * kLanePeriod, P::kSeeded));
    precedence.lower_only_rows = 10;
    CHECK(lane_personas(precedence, kPersonaNnzLimit + 1) ==
          std::vector<FjPersona>(2 * kLanePeriod, P::kSeeded));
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
    apply_persona(FjPersona::kCovering, false, s.problem, structure, 0, covered, cover_budget);
    REQUIRE(covered != zeros);
    REQUIRE(is_feasible(lp, covered));
    const auto lane_start = [&](size_t slot, const std::vector<double>& point) {
        std::vector<double> start = point;
        StartBudget budget(s.exec);
        apply_lane_start(slot, lane_persona(structure, s.problem.nnz, slot), s.problem, structure,
                         0, start, budget);
        return start;
    };
    CHECK(lane_start(0, zeros) == zeros);
    CHECK(lane_start(1, zeros) == zeros);
    CHECK(lane_start(2, zeros).empty());
    CHECK(lane_start(3, zeros) == zeros);
    CHECK(lane_start(10, zeros) == covered);
    CHECK(lane_start(16, zeros) == zeros);
    // With no point, every lane with a persona applies it: lane 11's
    // completion sends every column to the bound its `>= 1` rows prefer, up.
    CHECK(lane_start(3, {}) == covered);
    CHECK(lane_start(11, {}) == std::vector<double>(4, 1.0));
    CHECK(lane_start(1, {}) == std::vector<double>(4, 1.0));
    CHECK(lane_start(2, {}).empty());
}

TEST_CASE("personas: a slot seeds its lane from the pool's point by cuOpt's rule",
          "[core][fj_personas]") {
    // chain_cover, maximising the ones: all ones is its one optimum, so the
    // pool's best stays that point whatever the slot finds.  Lane 1 keeps it
    // as slot 0 does; lane 2 drops it, and has no persona, since chain_cover
    // has no equality row for its affine start (#371), but propagates its
    // bounds (#386), which proves nothing here, so it starts from the bound
    // start, all zeros, built by the propagation step.  With no source a
    // slot's first worker reads the pool, the path `fj::run`'s slots take
    // (`build_worker`); each slot runs alone on the caller's thread, so no
    // slot waits on the scheduler for a thread (#388).  Lane 8 is checked
    // on a long-lived slot below.
    HighsLp lp = chain_cover();
    lp.col_cost_.assign(4, -1.0);
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const Setup s(lp, highs.getOptions().log_options);
    const std::vector<double> ones(4, 1.0);
    HeuristicBudget budget = make_until_stopped_budget(1024, 1);
    budget.total = size_t{1} << 20;
    budget.fj_personas = true;

    const auto first_start = [&](int slot) {
        StartLog log;
        SolutionSink sink(*s.problem.integrality, 0);
        REQUIRE(sink.offer(-4.0, ones, WorkerTrace{}, 0).accepted);
        REQUIRE(fj::run_until_stopped(s.problem, budget, s.exec, slot, RestartSource{}, sink) > 0);
        return log.first(slot);
    };
    CHECK(first_start(0) == ones);
    CHECK(first_start(1) == ones);
    CHECK(first_start(2) == std::vector<double>(4, 0.0));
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
    // Lane 2's affine start (#371) solves the two rows; lane 6, seeded and
    // even, drops the point, and its propagation (#386), which proves
    // nothing here, builds the bound start.
    CHECK(is_feasible(lp, run_slot(2)->first(2)));
    CHECK(run_slot(6)->first(6) == std::vector<double>(4, 0.0));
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

// ── The completion starts (#369) ──

namespace {

// b0, b1, b2 binary, c3 continuous in [0, inf), c4 continuous fixed at 2.
// b0's one `>= 1` row locks it down only, so it goes up; b1 is locked up
// twice and down once, so it goes down; b2's locks tie, so it goes up.  c3
// has an infinite bound and c4 equal ones: both keep their value.
HighsLp lock_model() {
    using V = HighsVarType;
    HighsLp lp = model({V::kInteger, V::kInteger, V::kInteger, V::kContinuous, V::kContinuous},
                       {1, 1, 1, kHighsInf, 2},
                       {{1, kHighsInf, {{0, 1}, {1, 1}}},
                        {-kHighsInf, 5, {{1, 1}, {3, 1}}},
                        {-kHighsInf, 3, {{1, 1}, {4, 1}}},
                        {-kHighsInf, 4, {{2, -1}, {3, 1}}},
                        {-kHighsInf, 10, {{2, 1}, {4, 1}}}});
    lp.col_lower_[4] = 2;
    return lp;
}

// `groups` one-hot rows of width 3 over columns 3g..3g+2, then `extra`
// binary columns in no row.
HighsLp one_hot_groups(HighsInt groups, HighsInt extra) {
    std::vector<Row> rows;
    rows.reserve(static_cast<size_t>(groups));
    for (HighsInt g = 0; g < groups; ++g) {
        rows.push_back({1, 1, {{3 * g, 1}, {(3 * g) + 1, 1}, {(3 * g) + 2, 1}}});
    }
    return binary_model((3 * groups) + extra, rows);
}

// Each group's first member at 1, every other column at 0.
std::vector<double> first_members(HighsInt ncol, HighsInt groups) {
    std::vector<double> x(static_cast<size_t>(ncol), 0.0);
    for (size_t g = 0; std::cmp_less(g, groups); ++g) {
        x[3 * g] = 1.0;
    }
    return x;
}

}  // namespace

TEST_CASE("personas: the lock-weighted start goes where the locks point, unconditionally",
          "[core][fj_personas]") {
    const HighsLp lp = lock_model();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    // Feasible, and still overwritten.
    std::vector<double> x = {0, 1, 0, 3, 2};
    REQUIRE(is_feasible(lp, x));
    StartBudget budget(s.exec);
    REQUIRE(lock_weighted_start(s.problem, x, budget));
    CHECK(x == std::vector<double>{1, 0, 1, 3, 2});
    CHECK(budget.effort() >= s.problem.nnz);
}

TEST_CASE("personas: the ambiguous-lock start flips a coin only on close locks",
          "[core][fj_personas]") {
    // b0: down-locked twice, up-locked once: close, but up < down, so up.
    // b1: up-locked three times: a gap above one, so down.  b2..b17: one
    // up lock each: close, so a coin.
    constexpr HighsInt kCoins = 16;
    std::vector<Row> rows = {{0, kHighsInf, {{0, 1}}},  {0, kHighsInf, {{0, 1}}},
                             {-kHighsInf, 1, {{0, 1}}}, {-kHighsInf, 1, {{1, 1}}},
                             {-kHighsInf, 1, {{1, 1}}}, {-kHighsInf, 1, {{1, 1}}}};
    for (HighsInt col = 2; col < 2 + kCoins; ++col) {
        rows.push_back({-kHighsInf, 1, {{col, 1}}});
    }
    const HighsLp lp = binary_model(2 + kCoins, rows);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const auto start = [&](uint32_t seed) {
        std::vector<double> x(static_cast<size_t>(lp.num_col_), 0.0);
        Rng rng = ambiguous_lock_rng(seed);
        StartBudget budget(s.exec);
        REQUIRE(ambiguous_lock_start(s.problem, rng, x, budget));
        return x;
    };
    std::set<std::vector<double>> coins;
    for (uint32_t seed = 0; seed < 8; ++seed) {
        const std::vector<double> x = start(seed);
        CHECK(x[0] == 1.0);
        CHECK(x[1] == 0.0);
        // The same seed, the same coins.
        CHECK(start(seed) == x);
        coins.insert(x);
    }
    CHECK(coins.size() > 1);
}

TEST_CASE("personas: the anchor repair moves rows from their activity at the anchor",
          "[core][fj_personas]") {
    // x0 + x1 >= 1 and x0 + x2 >= 1 from zeros: both rows violated.  The
    // first row raises x0, and the second, still reading its activity at
    // the anchor (cuOpt's), raises x2 as well, though x0 already covers it.
    const HighsLp lp =
        binary_model(3, {{1, kHighsInf, {{0, 1}, {1, 1}}}, {1, kHighsInf, {{0, 1}, {2, 1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    std::vector<double> x(3, 0.0);
    StartBudget budget(s.exec);
    REQUIRE(anchor_repair(s.problem, x, budget));
    CHECK(x == std::vector<double>{1, 0, 1});
}

TEST_CASE("personas: the anchor repair runs past a fifth of the rows and keeps only a drop",
          "[core][fj_personas]") {
    Highs highs;
    // One of five rows violated: not more than 5 / 5, so no repair.
    const HighsLp few = binary_model(5, {{1, kHighsInf, {{0, 1}}},
                                         {-kHighsInf, 1, {{1, 1}}},
                                         {-kHighsInf, 1, {{2, 1}}},
                                         {-kHighsInf, 1, {{3, 1}}},
                                         {-kHighsInf, 1, {{4, 1}}}});
    const Setup few_setup(few, highs.getOptions().log_options);
    std::vector<double> x(5, 0.0);
    StartBudget budget(few_setup.exec);
    CHECK_FALSE(anchor_repair(few_setup.problem, x, budget));
    CHECK(x == std::vector<double>(5, 0.0));
    // x0 + x1 >= 1 and x0 + x1 <= 0: repairing the first row breaks the
    // second, no drop, so the anchor is kept.
    const HighsLp clash =
        binary_model(2, {{1, kHighsInf, {{0, 1}, {1, 1}}}, {-kHighsInf, 0, {{0, 1}, {1, 1}}}});
    const Setup clash_setup(clash, highs.getOptions().log_options);
    std::vector<double> y(2, 0.0);
    StartBudget clash_budget(clash_setup.exec);
    CHECK_FALSE(anchor_repair(clash_setup.problem, y, clash_budget));
    CHECK(y == std::vector<double>(2, 0.0));
}

TEST_CASE("personas: the ordinal midpoint sets each one-hot group to its middle member",
          "[core][fj_personas]") {
    constexpr HighsInt kGroups = 17;
    const HighsLp lp = one_hot_groups(kGroups, 0);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(structure.exact_k.size() == kGroups);
    std::vector<double> x = first_members(lp.num_col_, kGroups);
    StartBudget budget(s.exec);
    REQUIRE(ordinal_midpoint_start(s.problem, structure.exact_k, x, budget));
    for (size_t g = 0; g < static_cast<size_t>(kGroups); ++g) {
        const size_t first = 3 * g;
        CHECK(x[first] == 0.0);
        CHECK(x[first + 1] == 1.0);
        CHECK(x[first + 2] == 0.0);
    }
    // A group with no member at 1 is left as it is.
    const HighsLp more = one_hot_groups(kGroups + 1, 0);
    const Setup more_setup(more, highs.getOptions().log_options);
    const RowStructure more_structure = detect_structure(more_setup.problem);
    std::vector<double> y = first_members(more.num_col_, kGroups);
    StartBudget more_budget(more_setup.exec);
    REQUIRE(ordinal_midpoint_start(more_setup.problem, more_structure.exact_k, y, more_budget));
    for (HighsInt col = 3 * kGroups; col < more.num_col_; ++col) {
        CHECK(y[static_cast<size_t>(col)] == 0.0);
    }
}

TEST_CASE("personas: the ordinal midpoint needs enough disjoint groups covering the binaries",
          "[core][fj_personas]") {
    Highs highs;
    const auto unchanged = [&](const HighsLp& lp, HighsInt groups) {
        const Setup s(lp, highs.getOptions().log_options);
        const RowStructure structure = detect_structure(s.problem);
        const std::vector<double> before = first_members(lp.num_col_, groups);
        std::vector<double> x = before;
        StartBudget budget(s.exec);
        CHECK_FALSE(ordinal_midpoint_start(s.problem, structure.exact_k, x, budget));
        CHECK(x == before);
    };
    // Fifteen groups: below sixteen.
    unchanged(one_hot_groups(15, 0), 15);
    // Seventeen groups over 51 of 69 binaries: below three quarters.
    unchanged(one_hot_groups(17, 18), 17);
    // Seventeen groups, two sharing a column: fifteen disjoint ones left.
    HighsLp shared = one_hot_groups(17, 0);
    const HighsInt last = shared.num_col_ - 1;
    shared.a_matrix_.index_.insert(
        shared.a_matrix_.index_.begin() + shared.a_matrix_.start_[last + 1], 0);
    shared.a_matrix_.value_.insert(
        shared.a_matrix_.value_.begin() + shared.a_matrix_.start_[last + 1], 1.0);
    shared.a_matrix_.start_[last + 1] += 1;
    // Column `last` now sits in row 0 as well as its own row 16.
    unchanged(shared, 17);
}

TEST_CASE("personas: each completion persona runs its steps in cuOpt's lane order",
          "[core][fj_personas]") {
    // issue-2095 has exact-k and covering rows, so every step has rows to
    // read.  Each persona against its steps applied by hand to the bound
    // start.
    Highs highs;
    highs.setOptionValue("output_flag", false);
    REQUIRE(highs.readModel(instances_dir() + "/issue-2095.mps") == HighsStatus::kOk);
    const HighsLp& lp = highs.getLp();
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE_FALSE(structure.exact_k.empty());
    std::vector<double> bound_start(static_cast<size_t>(s.problem.ncol));
    for (HighsInt col = 0; col < s.problem.ncol; ++col) {
        bound_start[col] = fj_bound_start((*s.problem.col_lower)[col], (*s.problem.col_upper)[col]);
    }
    constexpr uint32_t kSeed = 5;
    const auto persona_start = [&](FjPersona persona) {
        std::vector<double> start;
        StartBudget budget(s.exec, kBundledLaneEffort);
        apply_persona(persona, false, s.problem, structure, kSeed, start, budget);
        return start;
    };
    StartBudget budget(s.exec);
    const auto completion = [&](std::vector<double> x) {
        structural_completion_start(s.problem, structure, x, budget);
        return x;
    };
    const auto covering = [&](std::vector<double> x) {
        greedy_covering_start(s.problem, x, budget);
        return x;
    };

    std::vector<double> x = bound_start;
    lock_weighted_start(s.problem, x, budget);
    exact_k_start(s.problem, structure.exact_k, x, budget);
    greedy_covering_start(s.problem, x, budget);
    anchor_repair(s.problem, x, budget);
    CHECK(completion(bound_start) == x);
    CHECK(persona_start(FjPersona::kCompletion) == x);

    // Lane 11's affine step reads its share off what the lane has left, so
    // the steps by hand run on a budget charged as `apply_persona`'s is:
    // its pass over the columns, then each step.
    {
        StartBudget lane(s.exec, kBundledLaneEffort);
        lane.charge(static_cast<size_t>(s.problem.ncol));
        std::vector<double> y = bound_start;
        greedy_covering_start(s.problem, y, lane);
        structural_completion_start(s.problem, structure, y, lane);
        greedy_covering_start(s.problem, y, lane);
        const std::vector<double> before_affine = y;
        Rng affine = affine_rng(kSeed);
        // The affine step runs and keeps a point, so the check below sees it.
        CHECK(affine_equality_start(s.problem, affine, y, lane));
        CHECK(y != before_affine);
        CHECK(before_affine == covering(completion(covering(bound_start))));
        CHECK(persona_start(FjPersona::kCoveringCompletion) == y);
        CHECK_FALSE(lane.expired());
    }

    std::vector<double> ambiguous = bound_start;
    Rng rng = ambiguous_lock_rng(kSeed);
    ambiguous_lock_start(s.problem, rng, ambiguous, budget);
    CHECK(persona_start(FjPersona::kAmbiguousLock) == completion(covering(ambiguous)));

    std::vector<double> ordinal = completion(bound_start);
    ordinal_midpoint_start(s.problem, structure.exact_k, ordinal, budget);
    CHECK(persona_start(FjPersona::kOrdinalMidpoint) == ordinal);
    CHECK_FALSE(budget.expired());
}

TEST_CASE("personas: an ordinal midpoint past the deadline writes nothing", "[core][fj_personas]") {
    // A model that passes the gate, so only the deadline can stop it.
    constexpr HighsInt kGroups = 17;
    const HighsLp lp = one_hot_groups(kGroups, 0);
    Highs highs;
    Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    const std::vector<double> before = first_members(lp.num_col_, kGroups);
    std::vector<double> open = before;
    StartBudget open_budget(s.exec);
    REQUIRE(ordinal_midpoint_start(s.problem, structure.exact_k, open, open_budget));
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    std::vector<double> x = before;
    StartBudget budget(s.exec);
    CHECK_FALSE(ordinal_midpoint_start(s.problem, structure.exact_k, x, budget));
    CHECK(budget.expired());
    CHECK(x == before);
}

// ── The precedence start (#370) ──

namespace {

// `n` rows `s[i+1] - s[i] >= 1` over continuous `s[0..n]` in `[0, upper]`,
// listed from `i = n - 1` down to 0, so each pass of the precedence start
// carries the repair one row further down the chain.  Built column-wise
// directly: `model` is quadratic in the size.
HighsLp reverse_chain(HighsInt n, double upper) {
    HighsLp lp;
    lp.num_col_ = n + 1;
    lp.num_row_ = n;
    lp.col_cost_.assign(static_cast<size_t>(n) + 1, 0.0);
    lp.col_lower_.assign(static_cast<size_t>(n) + 1, 0.0);
    lp.col_upper_.assign(static_cast<size_t>(n) + 1, upper);
    lp.integrality_.assign(static_cast<size_t>(n) + 1, HighsVarType::kContinuous);
    lp.row_lower_.assign(static_cast<size_t>(n), 1.0);
    lp.row_upper_.assign(static_cast<size_t>(n), kHighsInf);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.start_.assign(1, 0);
    // Row `n - 1 - i` is link `i`: column `j` is `-1` in link `j` and `+1`
    // in link `j - 1`, in increasing row order.
    for (HighsInt j = 0; j <= n; ++j) {
        if (j < n) {
            lp.a_matrix_.index_.push_back(n - 1 - j);
            lp.a_matrix_.value_.push_back(-1.0);
        }
        if (j > 0) {
            lp.a_matrix_.index_.push_back(n - j);
            lp.a_matrix_.value_.push_back(1.0);
        }
        lp.a_matrix_.start_.push_back(static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }
    return lp;
}

// Continuous `s0..s3` in `[0, s3_upper]` (only `s3` capped), integer `i4`
// in `[0, 10]`: `s3 - s2 >= 4`, `s2 - s1 >= 2`, `s1 - s0 >= 3` in that
// order, then `s0 + s1 >= 100` (two heads) and `i4 - s0 >= 1` (no
// continuous head), which the start leaves alone.
HighsLp schedule(double s3_upper) {
    using V = HighsVarType;
    return model({V::kContinuous, V::kContinuous, V::kContinuous, V::kContinuous, V::kInteger},
                 {100, 100, 100, s3_upper, 10},
                 {{4, kHighsInf, {{3, 1}, {2, -1}}},
                  {2, kHighsInf, {{2, 1}, {1, -1}}},
                  {3, kHighsInf, {{1, 1}, {0, -1}}},
                  {100, kHighsInf, {{0, 1}, {1, 1}}},
                  {1, kHighsInf, {{4, 1}, {0, -1}}}});
}

std::vector<double> precedence_start(const Setup& s, std::vector<double> x) {
    const RowStructure structure = detect_structure(s.problem);
    StartBudget budget(s.exec);
    precedence_completion_start(s.problem, structure, x, budget);
    return x;
}

}  // namespace

TEST_CASE("personas: the precedence start raises each row's continuous head, pass after pass",
          "[core][fj_personas]") {
    // From zeros: pass 1 sets s3 = 4, s2 = 2, s1 = 3; pass 2 s3 = 6, s2 = 5;
    // pass 3 s3 = 9.  Pass 4 changes nothing and ends it, with the two rows
    // it cannot repair still violated: two of five, kept over five.
    const HighsLp lp = schedule(100);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(precedence_start_applies(structure));
    std::vector<double> x(5, 0.0);
    StartBudget budget(s.exec);
    REQUIRE(precedence_completion_start(s.problem, structure, x, budget));
    CHECK(x == std::vector<double>{0, 3, 5, 9, 0});
    CHECK(count_violated_rows(s.problem, x, budget) == 2);

    // Lane 8 takes it, and with no exact-k or covering row to build first,
    // the persona is the step alone on the bound start.
    CHECK(lane_persona(structure, s.problem.nnz, 8) == FjPersona::kPrecedence);
    CHECK(lane_persona(structure, s.problem.nnz, 24) == FjPersona::kPrecedence);
    std::vector<double> start;
    StartBudget persona_budget(s.exec);
    apply_persona(FjPersona::kPrecedence, false, s.problem, structure, 0, start, persona_budget);
    CHECK(start == std::vector<double>{0, 3, 5, 9, 0});
}

TEST_CASE("personas: the precedence start stops at the head's bound and keeps only a gain",
          "[core][fj_personas]") {
    Highs highs;
    // s3 <= 7: pass 3 saturates it and pass 4 cannot move it, so the first
    // row stays short by 2, and that is still fewer violated rows.
    const HighsLp capped = schedule(7);
    const Setup c(capped, highs.getOptions().log_options);
    CHECK(precedence_start(c, std::vector<double>(5, 0.0)) == std::vector<double>{0, 3, 5, 7, 0});

    // s1 - s0 >= 3 then -s1 >= `bound`: raising s1 to 3 breaks the second
    // row, which has no positive continuous head.
    const auto two_rows = [](double bound) {
        return model({HighsVarType::kContinuous, HighsVarType::kContinuous}, {100, 100},
                     {{3, kHighsInf, {{1, 1}, {0, -1}}}, {bound, kHighsInf, {{1, -1}}}});
    };
    // -s1 >= 0: one row short by 3 either way, no gain, the anchor kept.
    const HighsLp tie = two_rows(0);
    const Setup t(tie, highs.getOptions().log_options);
    CHECK(precedence_start(t, {0, 0}) == std::vector<double>{0, 0});
    // -s1 >= -1: one row short by 2 instead of 3, less violation, kept.
    const HighsLp gain = two_rows(-1);
    const Setup g(gain, highs.getOptions().log_options);
    CHECK(precedence_start(g, {0, 0}) == std::vector<double>{0, 3});

    // Three rows of four lower-only: below nine in ten, no start.
    using V = HighsVarType;
    const HighsLp gated = model({V::kContinuous, V::kContinuous, V::kContinuous, V::kContinuous},
                                {100, 100, 100, 100},
                                {{1, kHighsInf, {{3, 1}, {2, -1}}},
                                 {1, kHighsInf, {{2, 1}, {1, -1}}},
                                 {1, kHighsInf, {{1, 1}, {0, -1}}},
                                 {-kHighsInf, 50, {{0, 1}}}});
    const Setup gs(gated, highs.getOptions().log_options);
    const RowStructure gated_structure = detect_structure(gs.problem);
    CHECK(gated_structure.lower_only_rows == 3);
    CHECK_FALSE(precedence_start_applies(gated_structure));
    CHECK(precedence_start(gs, std::vector<double>(4, 0.0)) == std::vector<double>(4, 0.0));
}

TEST_CASE("personas: the precedence start runs at most cuOpt's passes", "[core][fj_personas]") {
    // Pass p carries the chain one link further, so after `kPrecedencePasses`
    // column j stands at min(j, passes), with links past them still short.
    constexpr HighsInt kLinks = kPrecedencePasses + 6;
    const HighsLp lp = reverse_chain(kLinks, 1000);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const std::vector<double> x = precedence_start(s, std::vector<double>(kLinks + 1, 0.0));
    for (HighsInt j = 0; j <= kLinks; ++j) {
        CHECK(x[static_cast<size_t>(j)] == std::min<double>(j, kPrecedencePasses));
    }
}

TEST_CASE("personas: the precedence start stops at its effort cap and keeps the best pass",
          "[core][fj_personas]") {
    // Some 9 units a link per pass, so the cap ends it a few passes in,
    // far short of the chain's `kPrecedencePasses` it would otherwise run.
    constexpr HighsInt kLinks = 400'000;
    const HighsLp lp = reverse_chain(kLinks, 1e6);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    std::vector<double> x(static_cast<size_t>(kLinks) + 1, 0.0);
    StartBudget budget(s.exec);
    REQUIRE(precedence_completion_start(s.problem, structure, x, budget));
    CHECK_FALSE(budget.expired());
    CHECK(budget.effort() >= kPrecedenceEffortCap);
    CHECK(budget.effort() < 2 * kPrecedenceEffortCap);
    CHECK(x.back() >= 1.0);
    CHECK(x.back() < kPrecedencePasses);
}

TEST_CASE("personas: lane 8 builds its exact-k and covering starts before the precedence start",
          "[core][fj_personas]") {
    // b0 + b1 = 1 and b2 + b3 = 1 over binaries, s4 - 5 b0 - 5 b1 >= 0, and
    // 17 rows s4 >= 0 that hold, so 18 rows of 20 are lower-only.  Exact-k
    // fixes both equalities and breaks the third row, which covering cannot
    // repair without breaking an equality again (dropped); only the
    // precedence start after them repairs it, by s4 = 5.  Run first, it
    // would find no lower-only row violated.
    using V = HighsVarType;
    std::vector<Row> rows = {{1, 1, {{0, 1}, {1, 1}}},
                             {1, 1, {{2, 1}, {3, 1}}},
                             {0, kHighsInf, {{4, 1}, {0, -5}, {1, -5}}}};
    for (int i = 0; i < 17; ++i) {
        rows.push_back({0, kHighsInf, {{4, 1}}});
    }
    const HighsLp lp = model({V::kInteger, V::kInteger, V::kInteger, V::kInteger, V::kContinuous},
                             {1, 1, 1, 1, 100}, rows);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(structure.exact_k.size() == 2);
    REQUIRE(precedence_start_applies(structure));
    CHECK(lane_persona(structure, s.problem.nnz, 8) == FjPersona::kPrecedence);

    std::vector<double> start;
    StartBudget persona_budget(s.exec);
    apply_persona(FjPersona::kPrecedence, false, s.problem, structure, 0, start, persona_budget);
    CHECK(start[4] == 5.0);
    CHECK(is_feasible(lp, start));

    std::vector<double> x(5, 0.0);
    StartBudget budget(s.exec);
    REQUIRE(exact_k_start(s.problem, structure.exact_k, x, budget));
    CHECK_FALSE(greedy_covering_start(s.problem, x, budget));
    REQUIRE(precedence_completion_start(s.problem, structure, x, budget));
    CHECK(start == x);
    // The other order ends where exact-k leaves the third row.
    std::vector<double> early(5, 0.0);
    CHECK_FALSE(precedence_completion_start(s.problem, structure, early, budget));
}

TEST_CASE("personas: a precedence start past the deadline writes nothing", "[core][fj_personas]") {
    const HighsLp lp = schedule(100);
    Highs highs;
    Setup s(lp, highs.getOptions().log_options);
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    const RowStructure structure = detect_structure(s.problem);
    const std::vector<double> zeros(5, 0.0);
    std::vector<double> x = zeros;
    StartBudget budget(s.exec);
    CHECK_FALSE(precedence_completion_start(s.problem, structure, x, budget));
    CHECK(budget.expired());
    CHECK(x == zeros);
}

// ── The affine equality start (#371) ──

namespace {

// x0 + x1 + x2 = 4 and x0 - x1 = 1 over integers in [0, 5], whose integer
// points are (1, 0, 3) and (2, 1, 1); and x3 = 2 on a column fixed at 2,
// which is no affine row.
HighsLp affine_system() {
    HighsLp lp =
        model(std::vector<HighsVarType>(4, HighsVarType::kInteger), {5, 5, 5, 2},
              {{4, 4, {{0, 1}, {1, 1}, {2, 1}}}, {1, 1, {{0, 1}, {1, -1}}}, {2, 2, {{3, 1}}}});
    lp.col_lower_[3] = 2;
    return lp;
}

// 2 x0 + 2 x1 = 3 over integers in [0, 5]: no integer point, so only the
// cap ends the descent.
HighsLp odd_sum() {
    return model(std::vector<HighsVarType>(2, HighsVarType::kInteger), {5, 5},
                 {{3, 3, {{0, 2}, {1, 2}}}});
}

// `kAffineMaxRows` dense `= 1` rows over `ncol` integers in [0, 5], built
// column-wise: a block whose setup sweeps cost far more than a small cap.
HighsLp dense_equalities(HighsInt ncol) {
    const auto nrow = static_cast<HighsInt>(kAffineMaxRows);
    HighsLp lp;
    lp.num_col_ = ncol;
    lp.num_row_ = nrow;
    lp.col_cost_.assign(ncol, 0.0);
    lp.col_lower_.assign(ncol, 0.0);
    lp.col_upper_.assign(ncol, 5.0);
    lp.integrality_.assign(ncol, HighsVarType::kInteger);
    lp.row_lower_.assign(nrow, 1.0);
    lp.row_upper_.assign(nrow, 1.0);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = ncol;
    lp.a_matrix_.num_row_ = nrow;
    lp.a_matrix_.start_.assign(1, 0);
    for (HighsInt col = 0; col < ncol; ++col) {
        for (HighsInt row = 0; row < nrow; ++row) {
            lp.a_matrix_.index_.push_back(row);
            lp.a_matrix_.value_.push_back(1 + ((col * (row + 1)) % 7));
        }
        lp.a_matrix_.start_.push_back(static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }
    return lp;
}

}  // namespace

TEST_CASE("personas: the affine start solves a small integer equality system",
          "[core][fj_personas]") {
    const HighsLp lp = affine_system();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    CHECK(structure.affine_rows == 2);
    REQUIRE(affine_start_applies(structure));
    constexpr size_t kLane = 1'000'000;
    std::vector<double> x = {5, 5, 5, 2};
    StartBudget budget(s.exec, kLane);
    const size_t cap = affine_effort_cap(budget);
    Rng rng = affine_rng(0);
    REQUIRE(affine_equality_start(s.problem, rng, x, budget));
    CHECK(is_feasible(lp, x));
    // A feasible point ends the descent, well before its cap.
    CHECK_FALSE(budget.expired());
    CHECK(budget.effort() < cap);
    // A model with no affine row: the start does not apply.
    const HighsLp cover = chain_cover();
    const Setup c(cover, highs.getOptions().log_options);
    CHECK_FALSE(affine_start_applies(detect_structure(c.problem)));
}

TEST_CASE("personas: the affine start stops at its share of the lane and keeps the best",
          "[core][fj_personas]") {
    const HighsLp lp = odd_sum();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    constexpr size_t kLane = 100'000;
    StartBudget budget(s.exec, kLane);
    const size_t cap = affine_effort_cap(budget);
    CHECK(cap == kLane / kAffineLaneShareDen * kAffineLaneShareNum);
    // Violated by 17; the descent's best is off by 1, the least there is.
    std::vector<double> x = {5, 5};
    Rng rng = affine_rng(0);
    REQUIRE(affine_equality_start(s.problem, rng, x, budget));
    CHECK(std::abs((2 * x[0]) + (2 * x[1]) - 3) == 1);
    CHECK_FALSE(budget.expired());
    // The cap is read between iterations, so it overshoots by one at most.
    CHECK(budget.effort() >= cap);
    CHECK(budget.effort() < cap + 1'000);
    // Nothing left of the lane: nothing to spend, nothing charged.
    StartBudget spent(s.exec, 0);
    std::vector<double> y = {5, 5};
    CHECK_FALSE(affine_equality_start(s.problem, rng, y, spent));
    CHECK(spent.effort() == 0);
    CHECK(y == std::vector<double>{5, 5});
}

TEST_CASE("personas: the affine start's cap stops its setup within a sweep",
          "[core][fj_personas]") {
    constexpr HighsInt kCols = 2000;
    const HighsLp lp = dense_equalities(kCols);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const size_t q = kAffineMaxRows;
    // The row scan, the block's columns and the row norms come to some
    // 5.1e5, the row scaling to 1.3e5 more, and the Gram sweep alone is
    // `kCols * q (q + 1) / 2`, some 4e6.  A cap of 6e5 so lands in the
    // scaling sweep, which stops a chunk of `q` per column past it.
    constexpr size_t kLane = 2'000'000;
    const size_t gram_chunk = kAffineCheckColumns * q * (q + 1) / 2;
    StartBudget budget(s.exec, kLane);
    const size_t cap = affine_effort_cap(budget);
    REQUIRE(cap == 600'000);
    const std::vector<double> before(kCols, 5.0);
    std::vector<double> x = before;
    Rng rng = affine_rng(0);
    CHECK_FALSE(affine_equality_start(s.problem, rng, x, budget));
    CHECK(x == before);
    CHECK_FALSE(budget.expired());
    // Charged ahead a chunk at a time: past the cap by one Gram chunk at
    // most, not the whole sweep and the whitening after it.
    CHECK(budget.effort() >= cap);
    CHECK(budget.effort() <= cap + gram_chunk);
}

TEST_CASE("personas: an affine start past the deadline writes nothing", "[core][fj_personas]") {
    const HighsLp lp = affine_system();
    Highs highs;
    Setup s(lp, highs.getOptions().log_options);
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    const std::vector<double> before = {5, 5, 5, 2};
    std::vector<double> x = before;
    StartBudget budget(s.exec, 1'000'000);
    Rng rng = affine_rng(0);
    CHECK_FALSE(affine_equality_start(s.problem, rng, x, budget));
    CHECK(budget.expired());
    CHECK(x == before);
}

// ── The fixed-charge network start (#383) ──

namespace {

// Nodes n1 (demand 2) and n2 (demand 3), fed from the root.  Arc `e` is
// binary `y_e` (column e) and flow `f_e` (column 3 + e) with capacity row
// `f_e - 10 y_e <= 0`: a0 root -> n1 and a1 n1 -> n2, cheap, and a2
// root -> n2, dear.  Column 6 is fixed at 7 and in no row; with
// `fixed_upper` above 7 it is free, and the model no network.
HighsLp fixed_charge_network(double fixed_upper = 7) {
    using V = HighsVarType;
    HighsLp lp = model({V::kInteger, V::kInteger, V::kInteger, V::kContinuous, V::kContinuous,
                        V::kContinuous, V::kContinuous},
                       {1, 1, 1, 10, 10, 10, fixed_upper},
                       {
                           {-kHighsInf, 0, {{3, 1}, {0, -10}}},  // capacity a0
                           {-kHighsInf, 0, {{4, 1}, {1, -10}}},  // capacity a1
                           {-kHighsInf, 0, {{5, 1}, {2, -10}}},  // capacity a2
                           {2, 2, {{3, 1}, {4, -1}}},            // n1: in a0, out a1
                           {3, 3, {{4, 1}, {5, 1}}},             // n2: in a1, in a2
                       });
    lp.col_lower_[6] = 7;
    lp.col_cost_ = {5, 2, 20, 1, 1, 1, 0};
    return lp;
}

// The tree a0, a1: both open, a0 carrying both nodes' demand.
const std::vector<double> kNetworkTree = {1, 1, 0, 5, 3, 0, 7};

}  // namespace

TEST_CASE("personas: the network start certifies a fixed-charge network and commits its tree",
          "[core][fj_personas]") {
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    REQUIRE(network_start_applies(detect_structure(s.problem)));
    StartBudget budget(s.exec, 1'000'000);
    const size_t cap = network_effort_cap(budget);
    CHECK(cap == 1'000'000 / kNetworkLaneShareDen);
    // The start it is given is ignored, empty or not.
    std::vector<double> x;
    Rng rng = network_rng(0);
    REQUIRE(fixed_charge_network_start(s.problem, rng, x, budget));
    CHECK(x == kNetworkTree);
    CHECK(is_feasible(lp, x));
    CHECK_FALSE(budget.expired());
    CHECK(budget.effort() > 0);
    CHECK(budget.effort() < cap);
    // Every seed's jitter, at most `kNetworkJitterBoth`, keeps a2 dearer.
    for (uint32_t seed = 1; seed < 16; ++seed) {
        std::vector<double> y(7, 0.0);
        Rng other = network_rng(seed);
        StartBudget again(s.exec, 1'000'000);
        REQUIRE(fixed_charge_network_start(s.problem, other, y, again));
        CHECK(y == kNetworkTree);
    }
}

TEST_CASE("personas: a kept feasible start is not clamped to the start magnitude (#379)",
          "[core][fj_personas]") {
    // The network scaled by 1e7: demands 2e7 and 3e7, flows up to 1e8, so
    // whichever tree is kept carries a flow past 1e7; clamping it would
    // break flow conservation, and nothing offers the tree before the
    // worker starts.
    HighsLp lp = fixed_charge_network();
    for (HighsInt col = 3; col < 6; ++col) {
        lp.col_upper_[col] = 1e8;
    }
    for (HighsInt e = 0; e < 3; ++e) {
        lp.a_matrix_.value_[lp.a_matrix_.start_[e]] = -1e8;
    }
    lp.row_lower_[3] = lp.row_upper_[3] = 2e7;
    lp.row_lower_[4] = lp.row_upper_[4] = 3e7;
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(network_start_applies(structure));
    REQUIRE(lane_runs_network(1));
    REQUIRE_FALSE(lane_propagates(1));
    std::vector<double> start;
    StartBudget budget(s.exec, 1'000'000);
    REQUIRE(apply_lane_start(1, lane_persona(structure, s.problem.nnz, 1), s.problem, structure, 0,
                             start, budget));
    CHECK(is_feasible(lp, start));
    CHECK(std::ranges::max(start) > kStartMagnitudeLimit);
}

TEST_CASE("personas: the network start reparents a node onto a cheaper shared path",
          "[core][fj_personas]") {
    // Unit demand at n1 and n2, fixed costs only (jitter `kNetworkJitter`):
    // n2 is nearest by a2 (5 against a0's 8), so the tree first takes a2
    // and a0, cost 13; moving n2 under n1 by a1 (0.5) costs 8.5.
    HighsLp lp = fixed_charge_network();
    lp.col_cost_ = {8, 0.5, 5, 0, 0, 0, 0};
    lp.row_lower_[3] = lp.row_upper_[3] = 1;
    lp.row_lower_[4] = lp.row_upper_[4] = 1;
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    for (uint32_t seed = 0; seed < 16; ++seed) {
        std::vector<double> x;
        Rng rng = network_rng(seed);
        StartBudget budget(s.exec, 1'000'000);
        REQUIRE(fixed_charge_network_start(s.problem, rng, x, budget));
        CHECK(x == std::vector<double>{1, 1, 0, 2, 1, 0, 7});
    }
}

TEST_CASE("personas: a kept network tree leaves cuOpt's basis", "[core][fj_personas]") {
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    std::vector<double> x;
    Rng rng = network_rng(0);
    StartBudget budget(s.exec, 1'000'000);
    FjNetworkBasis basis;
    REQUIRE(fixed_charge_network_start(s.problem, rng, x, budget, &basis));
    REQUIRE(x == kNetworkTree);
    // Nodes n1, n2 and the root (2); arcs a0 root -> n1, a1 n1 -> n2 and
    // a2 root -> n2, capacity 10 each.
    REQUIRE(basis.arcs.size() == 3);
    for (HighsInt e = 0; e < 3; ++e) {
        const FjNetworkArc& arc = basis.arcs[static_cast<size_t>(e)];
        CHECK(arc.binary == e);
        CHECK(arc.flow == 3 + e);
        CHECK(arc.capacity == 10.0);
        CHECK(arc.fix == lp.col_cost_[static_cast<size_t>(e)]);
        CHECK(arc.unit == 1.0);
    }
    CHECK(basis.arcs[0].source == 2);
    CHECK(basis.arcs[0].target == 0);
    CHECK(basis.arcs[1].source == 0);
    CHECK(basis.arcs[1].target == 1);
    CHECK(basis.arcs[2].source == 2);
    CHECK(basis.arcs[2].target == 1);
    CHECK(basis.in_tree == std::vector<uint8_t>{1, 1, 0});
    CHECK(basis.adjacency_start == std::vector<HighsInt>{0, 2, 4, 6});
    CHECK(basis.adjacency == std::vector<HighsInt>{0, 1, 1, 2, 0, 2});
    CHECK(basis.closed_arcs == std::vector<HighsInt>{2});

    // A start that keeps nothing leaves the basis alone.
    FjNetworkBasis untouched;
    const HighsLp free = fixed_charge_network(8);
    const Setup c(free, highs.getOptions().log_options);
    std::vector<double> y(7, 0.0);
    StartBudget again(c.exec, 1'000'000);
    Rng other = network_rng(0);
    CHECK_FALSE(fixed_charge_network_start(c.problem, other, y, again, &untouched));
    CHECK(untouched.arcs.empty());
}

TEST_CASE("personas: lanes 3, 5, 10 and 13 pivot, 5 and 13 annealing", "[core][fj_personas]") {
    for (size_t slot = 0; slot < 2 * kLanePeriod; ++slot) {
        const size_t lane = slot % kLanePeriod;
        const bool pivots = lane == 3 || lane == 5 || lane == 10 || lane == 13;
        CHECK(lane_pivots(slot) == pivots);
        CHECK(lane_pivot_temperature(slot) == (lane == 5    ? kPivotTemperatureLane5
                                               : lane == 13 ? kPivotTemperatureLane13
                                                            : 0.0));
        // A pivoting lane runs the network start, the only source of a tree.
        CHECK((!pivots || lane_runs_network(slot)));
    }
}

TEST_CASE("personas: a worker handed a kept tree pivots onto a cheaper cycle",
          "[core][fj_personas]") {
    // The basis from the model's tree a0, a1, on the model with a2's fixed
    // cost cut to 0: routing n2's 3 units by a2 instead of a1 drops a1's
    // fixed cost 2 and moves 3 units off a0 for a net -5.
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    std::vector<double> x;
    Rng rng = network_rng(0);
    StartBudget budget(s.exec, 1'000'000);
    FjNetworkBasis basis;
    REQUIRE(fixed_charge_network_start(s.problem, rng, x, budget, &basis));
    HighsLp cheap = lp;
    cheap.col_cost_[2] = 0.0;
    basis.arcs[2].fix = 0.0;
    const Setup c(cheap, highs.getOptions().log_options);
    constexpr size_t kLarge = 1'000'000;
    SolutionSink sink(*c.problem.integrality, 0);
    for (const bool pivot : {false, true}) {
        FjWorker worker(c.problem, c.exec, sink, kLarge, kLarge, 0, x, WorkerTrace{0, 0});
        if (pivot) {
            worker.set_network_basis(basis, 0.0);
        }
        (void)worker.run_attempt(kLarge);
        CHECK((worker.network_pivots() > 0) == pivot);
        if (pivot) {
            // The tree's 15 less the pivot's 5.
            CHECK(worker.best_found_objective() <= 10.0 + kFeasTol);
        }
        // A reset is a new search, with no tree.
        worker.reset(x, 1, kLarge, kLarge, WorkerTrace{0, 0});
        (void)worker.run_attempt(kLarge);
        CHECK(worker.network_pivots() == 0);
    }
}

TEST_CASE("move policy: a worker's seed parity sets its restart kind (#385)",
          "[core][fj_personas][fj_move_policy]") {
    // cuOpt's soft restart is an even lane seed, its hard restart an odd one
    // (#381): the worker hands FJ that kind, at its first attempt and at
    // every reset, which takes the new seed.
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    constexpr size_t kLarge = 1'000'000;
    SolutionSink sink(*s.problem.integrality, 0);
    const FjMovePolicy policy{.restore_window = 2};
    for (const uint32_t seed : {0U, 1U, 6U, 9U}) {
        CAPTURE(seed);
        const bool even = seed % 2 == 0;
        FjWorker worker(s.problem, s.exec, sink, kLarge, kLarge, seed, {}, WorkerTrace{0, 0});
        worker.set_move_policy(policy);
        (void)worker.run_attempt(1);
        CHECK(worker.soft_restart() == even);
        worker.reset({}, seed + 1, kLarge, kLarge, WorkerTrace{0, 0});
        CHECK(worker.soft_restart() == !even);
        worker.reset({}, seed + 2, kLarge, kLarge, WorkerTrace{0, 0});
        CHECK(worker.soft_restart() == even);
    }
}

TEST_CASE("move policy: a worker hands FJ its pair moves and magnitude hold (#398-#400, #405)",
          "[core][fj_personas][fj_move_policy]") {
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    constexpr size_t kLarge = 1'000'000;
    SolutionSink sink(*s.problem.integrality, 0);
    for (unsigned mask = 0; mask < 16; ++mask) {
        const bool lift = (mask & 1U) != 0;
        const bool repair = (mask & 2U) != 0;
        const bool tight = (mask & 4U) != 0;
        const double limit = (mask & 8U) != 0 ? kStartMagnitudeLimit : 0.0;
        CAPTURE(lift, repair, tight, limit);
        FjWorker worker(s.problem, s.exec, sink, kLarge, kLarge, 0, {}, WorkerTrace{0, 0});
        worker.set_move_policy(FjMovePolicy{.pair_lift = lift,
                                            .compound_repair = repair,
                                            .tight_row_exchange = tight,
                                            .magnitude_limit = limit});
        (void)worker.run_attempt(1);
        CHECK(worker.pair_lift() == lift);
        CHECK(worker.compound_repair() == repair);
        CHECK(worker.tight_row_exchange() == tight);
        CHECK(worker.magnitude_limit() == limit);
        worker.reset({}, 1, kLarge, kLarge, WorkerTrace{0, 0});
        CHECK(worker.pair_lift() == lift);
        CHECK(worker.compound_repair() == repair);
        CHECK(worker.tight_row_exchange() == tight);
        CHECK(worker.magnitude_limit() == limit);
    }
}

TEST_CASE("personas: the network start leaves a model it cannot certify alone",
          "[core][fj_personas]") {
    Highs highs;
    const auto unchanged = [&](const HighsLp& lp, std::vector<double> x) {
        const Setup s(lp, highs.getOptions().log_options);
        const std::vector<double> before = x;
        StartBudget budget(s.exec, 1'000'000);
        Rng rng = network_rng(0);
        CHECK_FALSE(fixed_charge_network_start(s.problem, rng, x, budget));
        CHECK(x == before);
        CHECK_FALSE(budget.expired());
    };
    // No capacity row, so no precedence row for the gate either.
    const HighsLp cover = chain_cover();
    const Setup c(cover, highs.getOptions().log_options);
    CHECK_FALSE(network_start_applies(detect_structure(c.problem)));
    unchanged(cover, {0, 0, 0, 0});
    // A free column outside the arcs.
    unchanged(fixed_charge_network(8), {0, 0, 0, 0, 0, 0, 7});
    // A capacity below the total demand.
    HighsLp tight = fixed_charge_network();
    tight.col_upper_[3] = 4;
    unchanged(tight, {0, 0, 0, 0, 0, 0, 7});
}

TEST_CASE("personas: the network start stops at its cap and at the deadline, keeping nothing",
          "[core][fj_personas]") {
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    Setup s(lp, highs.getOptions().log_options);
    const std::vector<double> before(7, 0.0);
    // A lane of 20 caps it at 2 units, spent on its first column.
    std::vector<double> x = before;
    StartBudget capped(s.exec, 20);
    REQUIRE(network_effort_cap(capped) == 2);
    Rng rng = network_rng(0);
    CHECK_FALSE(fixed_charge_network_start(s.problem, rng, x, capped));
    CHECK(x == before);
    CHECK_FALSE(capped.expired());
    CHECK(capped.effort() >= 2);
    // Nothing left of the lane: nothing to spend, nothing charged.
    StartBudget spent(s.exec, 0);
    CHECK_FALSE(fixed_charge_network_start(s.problem, rng, x, spent));
    CHECK(spent.effort() == 0);
    CHECK(x == before);
    // Past the deadline: the first poll returns.
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    StartBudget late(s.exec, 1'000'000);
    CHECK_FALSE(fixed_charge_network_start(s.problem, rng, x, late));
    CHECK(late.expired());
    CHECK(late.effort() == 0);
    CHECK(x == before);
}

TEST_CASE("personas: every lane but 0 and 8 tries the network start, and not on a kept point",
          "[core][fj_personas]") {
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    const auto lane_start = [&](size_t slot, std::vector<double> start) {
        StartBudget budget(s.exec, 1'000'000);
        apply_lane_start(slot, lane_persona(structure, s.problem.nnz, slot), s.problem, structure,
                         0, start, budget);
        return start;
    };
    const auto persona_alone = [&](size_t slot) {
        std::vector<double> start;
        StartBudget budget(s.exec, 1'000'000);
        apply_persona(lane_persona(structure, s.problem.nnz, slot), false, s.problem, structure, 0,
                      start, budget);
        return start;
    };
    for (size_t slot = 0; slot < 2 * kLanePeriod; ++slot) {
        CAPTURE(slot);
        const size_t lane = lane_of(slot);
        CHECK(lane_runs_network(slot) == (lane != 0 && lane != 8));
        const std::vector<double> start = lane_start(slot, {});
        if (lane_runs_network(slot)) {
            CHECK(start == kNetworkTree);
        } else {
            CHECK(start == persona_alone(slot));
        }
    }
    // A kept tree skips the affine start, as cuOpt's `feasible_found` does:
    // lane 2 spends its clamp of the bound start and the network start,
    // seeded lane 7 the network start alone.
    const auto lane_effort = [&](size_t slot) {
        std::vector<double> start;
        StartBudget budget(s.exec, 1'000'000);
        apply_lane_start(slot, lane_persona(structure, s.problem.nnz, slot), s.problem, structure,
                         0, start, budget);
        return budget.effort();
    };
    REQUIRE(lane_persona(structure, s.problem.nnz, 2) == FjPersona::kAffine);
    REQUIRE(lane_persona(structure, s.problem.nnz, 7) == FjPersona::kSeeded);
    CHECK(lane_effort(2) == lane_effort(7) + static_cast<size_t>(s.problem.ncol));
    // A point kept (lane 5 is odd) starts as it came; one dropped (lane 6)
    // gets the tree.
    const std::vector<double> point(7, 0.0);
    REQUIRE_FALSE(lane_ignores_point(5));
    CHECK(lane_start(5, point) == point);
    REQUIRE(lane_ignores_point(6));
    CHECK(lane_start(6, point) == kNetworkTree);
}

TEST_CASE("personas: a seeded lane's slot plans the structure its network start reads",
          "[core][fj_personas]") {
    // Lane 7 has no persona, so only its network start asks `fj`'s lane
    // plan for the structure pass; one slot, on the caller's thread.
    const HighsLp lp = fixed_charge_network();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const Setup s(lp, highs.getOptions().log_options);
    HeuristicBudget budget = make_until_stopped_budget(1024, 1);
    budget.total = size_t{1} << 20;
    budget.fj_personas = true;
    StartLog log;
    SolutionSink sink(*s.problem.integrality, 0);
    REQUIRE(fj::run_until_stopped(s.problem, budget, s.exec, 7, RestartSource{}, sink) > 0);
    CHECK(log.first(7) == kNetworkTree);
}

namespace {

// Integer i0, i1 in [0, 10], continuous c2 in [0, 10]: `2 i0 + 3 i1 <= 7`
// implies i0 <= 3 and i1 <= 2 once rounded down; `c2 - i0 >= 5` implies
// c2 >= 5.  All three in the first pass, and the second changes nothing.
HighsLp implied() {
    using V = HighsVarType;
    return model({V::kInteger, V::kInteger, V::kContinuous}, {10, 10, 10},
                 {{-kHighsInf, 7, {{0, 2}, {1, 3}}}, {5, kHighsInf, {{2, 1}, {0, -1}}}});
}

LaneDomains propagated(const Setup& s) {
    LaneDomains d{.lower = *s.problem.col_lower, .upper = *s.problem.col_upper};
    StartBudget budget(s.exec);
    bound_propagation(s.problem, d, budget);
    return d;
}

}  // namespace

TEST_CASE("personas: bound propagation tightens the implied bounds", "[core][fj_personas]") {
    const HighsLp lp = implied();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const LaneDomains d = propagated(s);
    CHECK(d.lower == std::vector<double>{0, 0, 5});
    CHECK(d.upper == std::vector<double>{3, 2, 10});
    CHECK(d.passes == 2);
    CHECK(d.tightened == 3);
    // The shared view is untouched.
    CHECK(*s.problem.col_lower == std::vector<double>{0, 0, 0});
    CHECK(*s.problem.col_upper == std::vector<double>{10, 10, 10});
}

TEST_CASE("personas: bound propagation rounds an integer limit within feastol",
          "[core][fj_personas]") {
    // i0 >= 2.0000005 and i0 <= 6.9999995: within `feastol` of 2 and 7, so
    // the domain is [2, 7], where plain rounding would make it [3, 6].
    const HighsLp lp = model({HighsVarType::kInteger}, {10},
                             {{2.0000005, kHighsInf, {{0, 1}}}, {-kHighsInf, 6.9999995, {{0, 1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const LaneDomains d = propagated(s);
    CHECK(d.lower == std::vector<double>{2});
    CHECK(d.upper == std::vector<double>{7});
}

TEST_CASE("personas: bound propagation commits only a move past its threshold",
          "[core][fj_personas]") {
    // Continuous c0, c1 in [0, 10]: c0 <= 9.9995 moves its bound by less
    // than `kBoundPropCommitScale * feastol`, c1 <= 9.99 by more.
    REQUIRE(kBoundPropCommitScale * kFeasTol > 0.0005);
    REQUIRE(kBoundPropCommitScale * kFeasTol < 0.01);
    using V = HighsVarType;
    const HighsLp lp = model({V::kContinuous, V::kContinuous}, {10, 10},
                             {{-kHighsInf, 9.9995, {{0, 1}}}, {-kHighsInf, 9.99, {{1, 1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const LaneDomains d = propagated(s);
    CHECK(d.upper == std::vector<double>{10, 9.99});
    CHECK(d.tightened == 1);
}

TEST_CASE("personas: bound propagation stops at cuOpt's round cap", "[core][fj_personas]") {
    // `reverse_chain`'s links `x_{i+1} - x_i >= 1`, in reverse row order:
    // each pass raises every lower bound by one, as far as its column's
    // index, and the upper bounds all fall in the first pass.  Twelve links
    // would need twelve passes; the cap leaves every lower bound at most 10.
    constexpr HighsInt kLinks = 12;
    static_assert(kLinks > kBoundPropRounds);
    const HighsLp lp = reverse_chain(kLinks, 100);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const LaneDomains d = propagated(s);
    CHECK(d.passes == kBoundPropRounds);
    for (HighsInt k = 0; k <= kLinks; ++k) {
        CHECK(d.lower[k] == static_cast<double>(std::min<HighsInt>(k, kBoundPropRounds)));
        CHECK(d.upper[k] == static_cast<double>(100 - kLinks + k));
    }
}

TEST_CASE("personas: bound propagation leaves a row with an infinite activity inert",
          "[core][fj_personas]") {
    // Free c0 and integer i1 in [0, 10]: `c0 + i1 <= 5` has no finite
    // minimum activity and `c0 + i1 >= 3` no finite maximum.
    using V = HighsVarType;
    HighsLp lp = model({V::kContinuous, V::kInteger}, {kHighsInf, 10},
                       {{-kHighsInf, 5, {{0, 1}, {1, 1}}}, {3, kHighsInf, {{0, 1}, {1, 1}}}});
    lp.col_lower_[0] = -kHighsInf;
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const LaneDomains d = propagated(s);
    CHECK(d.lower == *s.problem.col_lower);
    CHECK(d.upper == *s.problem.col_upper);
    CHECK(d.passes == 1);
    CHECK(d.tightened == 0);
}

TEST_CASE("personas: bound propagation past the deadline proves nothing", "[core][fj_personas]") {
    const HighsLp lp = implied();
    Highs highs;
    Setup s(lp, highs.getOptions().log_options);
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    const LaneDomains d = propagated(s);
    CHECK(d.lower == *s.problem.col_lower);
    CHECK(d.upper == *s.problem.col_upper);
}

TEST_CASE("personas: the even lanes but 0 and 10 propagate", "[core][fj_personas]") {
    for (size_t slot = 0; slot < 2 * kLanePeriod; ++slot) {
        const size_t lane = slot % kLanePeriod;
        CHECK(lane_propagates(slot) ==
              (lane == 2 || lane == 4 || lane == 6 || lane == 8 || lane == 12 || lane == 14));
    }
}

TEST_CASE("personas: a propagating lane's start is clamped into its domains",
          "[core][fj_personas]") {
    const HighsLp lp = implied();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(lane_persona(structure, s.problem.nnz, 14) == FjPersona::kSeeded);
    // Lane 14 drops the point and propagates: the bound start, clamped.
    std::vector<double> start = {9, 9, 0};
    StartBudget budget(s.exec);
    LaneDomains d;
    apply_lane_start(14, FjPersona::kSeeded, s.problem, structure, 0, start, budget, &d);
    CHECK(d.upper == std::vector<double>{3, 2, 10});
    CHECK(start == std::vector<double>{0, 0, 5});
    // The view the slot's workers search reads the domains, the rest the
    // model's.
    const ProblemView lane = with_domains(s.problem, d);
    CHECK(lane.col_lower == &d.lower);
    CHECK(lane.col_upper == &d.upper);
    CHECK(lane.row_lower == s.problem.row_lower);
    // Without domains a seeded lane's start stays empty, as upstream's: the
    // network start (#383), which lane 14 runs, certifies no network here.
    std::vector<double> plain;
    StartBudget plain_budget(s.exec);
    apply_lane_start(14, FjPersona::kSeeded, s.problem, structure, 0, plain, plain_budget);
    CHECK(plain.empty());
}

TEST_CASE("personas: a lane start caps integer domains and clamps its magnitude (#379)",
          "[core][fj_personas]") {
    // i0 integer and c1 continuous on [0, 1e9], in no row: no locks, so the
    // lock-weighted step sends both up.  i2 integer on [2e7, 3e7], whose
    // capped range is empty, keeps its bounds.  b3 is up-locked by its row.
    static_assert(kIntegerDomainLimit == 1e7 && kStartMagnitudeLimit == 1e7);
    using V = HighsVarType;
    const HighsLp lp = [] {
        HighsLp m = model({V::kInteger, V::kContinuous, V::kInteger, V::kInteger},
                          {1e9, 1e9, 3e7, 1}, {{-kHighsInf, 1, {{3, 1}}}});
        m.col_lower_[2] = 2e7;
        return m;
    }();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    // The step alone reads the model's bounds: the far bound.
    std::vector<double> raw(4, 0.0);
    StartBudget raw_budget(s.exec);
    REQUIRE(lock_weighted_start(s.problem, raw, raw_budget));
    CHECK(raw == std::vector<double>{1e9, 1e9, 3e7, 0});
    // Lane 1's completion reads i0 capped at 1e7, and its start ends with
    // c1 clamped there too; i2's range past the limit is left alone.
    REQUIRE(lane_persona(structure, s.problem.nnz, 1) == FjPersona::kCompletion);
    std::vector<double> start;
    StartBudget budget(s.exec);
    apply_lane_start(1, FjPersona::kCompletion, s.problem, structure, 0, start, budget);
    CHECK(start == std::vector<double>{1e7, 1e7, 3e7, 0});
    // The model's bounds are untouched.
    CHECK(*s.problem.col_upper == std::vector<double>{1e9, 1e9, 3e7, 1});
}

TEST_CASE("personas: a feasible affine point is not clamped, checked or not (#379)",
          "[core][fj_personas]") {
    // Continuous c0, c1 on [0, 1e9], `c0 + c1 = 3e7`: every feasible point
    // has a column past 1e7, so clamping one would violate the row.  Lane
    // 2's caller asks for no check, so the point is checked only because
    // the clamp would move it.
    using V = HighsVarType;
    const HighsLp lp =
        model({V::kContinuous, V::kContinuous}, {1e9, 1e9}, {{3e7, 3e7, {{0, 1}, {1, 1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    REQUIRE(affine_start_applies(structure));
    std::vector<double> start;
    StartBudget budget(s.exec, 1'000'000);
    CHECK_FALSE(apply_persona(FjPersona::kAffine, false, s.problem, structure, 0, start, budget));
    CHECK(is_feasible(lp, start));
    CHECK(std::ranges::max(start) > kStartMagnitudeLimit);
}

TEST_CASE("personas: a propagating lane searches and propagates the capped domains (#379)",
          "[core][fj_personas]") {
    // i0 integer on [0, inf), c1 continuous on [0, inf), `c1 - i0 <= 0`:
    // uncapped, the row has no finite minimum activity and is inert; with
    // i0 capped at 1e7 it bounds c1 by 1e7.
    using V = HighsVarType;
    const HighsLp lp = model({V::kInteger, V::kContinuous}, {kHighsInf, kHighsInf},
                             {{-kHighsInf, 0, {{1, 1}, {0, -1}}}});
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const LaneDomains uncapped = propagated(s);
    CHECK(uncapped.upper == std::vector<double>{kHighsInf, kHighsInf});
    const RowStructure structure = detect_structure(s.problem);
    std::vector<double> start;
    StartBudget budget(s.exec);
    LaneDomains d;
    apply_lane_start(14, FjPersona::kSeeded, s.problem, structure, 0, start, budget, &d);
    CHECK(d.lower == std::vector<double>{0, 0});
    CHECK(d.upper == std::vector<double>{1e7, 1e7});
    // The cap is not counted as propagation's.
    CHECK(d.tightened == 1);
    CHECK(start == std::vector<double>{0, 0});
}

TEST_CASE("personas: fj::run propagates only the lanes' slots, and only with the option",
          "[core][fj_personas]") {
    // `implied`, minimising `c2 - i0 - i1`, whose one optimum (0, 2, 5) is in
    // the pool, so its best stays that point whatever the slot finds.  Slot
    // 2 is seeded (no equality row for its affine start) and propagates: it
    // drops the point and starts from the bound start clamped into its
    // domains.  Slot 0, and slot 2 with the option off, start from the
    // pool's point, as upstream's.  Each slot runs alone on the caller's
    // thread, the path `fj::run`'s slots take (`build_worker`), as above.
    HighsLp lp = implied();
    lp.col_cost_ = {-1, -1, 1};
    const std::vector<double> optimum = {0, 2, 5};
    Highs highs;
    highs.setOptionValue("output_flag", false);
    const Setup s(lp, highs.getOptions().log_options);
    for (const bool personas : {true, false}) {
        HeuristicBudget budget = make_until_stopped_budget(1024, 1);
        budget.total = size_t{1} << 20;
        budget.fj_personas = personas;
        // The slot's first start, after checking that every worker of the
        // slot, rebuilds included, searches `upper`.
        const auto first_start = [&](int slot, const std::vector<double>& upper) {
            StartLog log;
            SolutionSink sink(*s.problem.integrality, 0);
            REQUIRE(sink.offer(3.0, optimum, WorkerTrace{}, 0).accepted);
            REQUIRE(fj::run_until_stopped(s.problem, budget, s.exec, slot, RestartSource{}, sink) >
                    0);
            for (const std::vector<double>& searched : log.uppers) {
                CHECK(searched == upper);
            }
            return log.first(slot);
        };
        const std::vector<double> model_upper = {10, 10, 10};
        CHECK(first_start(0, model_upper) == optimum);
        CHECK(first_start(2, personas ? std::vector<double>{3, 2, 10} : model_upper) ==
              (personas ? std::vector<double>{0, 0, 5} : optimum));
    }
}

namespace {

// Facilities at 0, 1, 2 and 3 on a line, clients at 0.5, 1.25 and 2.75 of
// weights 1, 2 and 1, two facilities open, a hub of cost 1 bounding the
// longest distance served: the epigraph form, columns y_j (j), x_gj
// (4 + 4 g + j) and the hub (16).
constexpr std::array kFacilityAt = {0.0, 1.0, 2.0, 3.0};
constexpr std::array kClientAt = {0.5, 1.25, 2.75};
constexpr std::array kClientWeight = {1.0, 2.0, 1.0};
constexpr HighsInt kHub = 16;

double distance(size_t g, size_t j) {
    return std::abs(kClientAt[g] - kFacilityAt[j]);
}

HighsInt assignment(size_t g, size_t j) {
    return static_cast<HighsInt>(4 + (4 * g) + j);
}

HighsLp pmedian_epigraph(double open = 2) {
    std::vector<Row> rows;
    for (size_t g = 0; g < 3; ++g) {
        Row assign{1, 1, {}};
        for (size_t j = 0; j < 4; ++j) {
            assign.entries.push_back({assignment(g, j), 1});
        }
        rows.push_back(assign);
    }
    rows.push_back({open, open, {{0, 1}, {1, 1}, {2, 1}, {3, 1}}});
    for (size_t g = 0; g < 3; ++g) {
        for (size_t j = 0; j < 4; ++j) {
            rows.push_back(
                {-kHighsInf, 0, {{assignment(g, j), 1}, {static_cast<HighsInt>(j), -1}}});
            rows.push_back({-kHighsInf, 0, {{assignment(g, j), distance(g, j)}, {kHub, -1}}});
        }
    }
    rows.push_back({-kHighsInf, 0, {{kHub, -1}}});
    std::vector<HighsVarType> integrality(17, HighsVarType::kInteger);
    integrality[kHub] = HighsVarType::kContinuous;
    std::vector<double> upper(17, 1.0);
    upper[kHub] = kHighsInf;
    HighsLp lp = model(integrality, upper, rows);
    for (size_t g = 0; g < 3; ++g) {
        for (size_t j = 0; j < 4; ++j) {
            lp.col_cost_[assignment(g, j)] = kClientWeight[g] * distance(g, j);
        }
    }
    lp.col_cost_[kHub] = 1;
    return lp;
}

// The epigraph model's optimum over every pair of open facilities.
double pmedian_epigraph_optimum() {
    double best = kHighsInf;
    for (size_t a = 0; a < 4; ++a) {
        for (size_t b = a + 1; b < 4; ++b) {
            double total = 0;
            double longest = 0;
            for (size_t g = 0; g < 3; ++g) {
                const double d = std::min(distance(g, a), distance(g, b));
                total += kClientWeight[g] * d;
                longest = std::max(longest, d);
            }
            best = std::min(best, total + longest);
        }
    }
    return best;
}

// The chain form: facilities y_0..y_3 (1 closed), two of them closed; each
// client's chain over them in its order, chain columns z_ct (4 + 3 c + t) of
// unit cost, `z_c0 >= y_a + y_b - 1` and `z_ct >= y + z_c(t-1) - 1`.  A
// client served by the first facility of its chain costs nothing in the
// search's table (the head's lower column), so open {0, 2} alone serves all
// three at no cost.
constexpr std::array<std::array<HighsInt, 4>, 3> kChainOrder = {
    {{0, 1, 2, 3}, {2, 3, 0, 1}, {0, 2, 1, 3}}};

HighsLp pmedian_chain() {
    std::vector<Row> rows = {{2, 2, {{0, 1}, {1, 1}, {2, 1}, {3, 1}}}};
    for (size_t c = 0; c < 3; ++c) {
        const auto& o = kChainOrder[c];
        const auto z = [&](size_t t) { return static_cast<HighsInt>(4 + (3 * c) + t); };
        rows.push_back({-kHighsInf, 1, {{o[0], 1}, {o[1], 1}, {z(0), -1}}});
        for (size_t t = 1; t < 3; ++t) {
            rows.push_back({-kHighsInf, 1, {{o[t + 1], 1}, {z(t - 1), 1}, {z(t), -1}}});
        }
    }
    std::vector<HighsVarType> integrality(13, HighsVarType::kContinuous);
    std::fill_n(integrality.begin(), 4, HighsVarType::kInteger);
    HighsLp lp = model(integrality, std::vector<double>(13, 1.0), rows);
    std::fill(lp.col_cost_.begin() + 4, lp.col_cost_.end(), 1.0);
    return lp;
}

// x0 + x1 - x2 = 2 and x0 + x2 <= 5 on [0, 10], costs 1, 2 and 3: x1, in
// the equality alone, is its cheapest pivot.
HighsLp substitution_model(HighsVarType type) {
    HighsLp lp = model(std::vector<HighsVarType>(3, type), std::vector<double>(3, 10.0),
                       {{2, 2, {{0, 1}, {1, 1}, {2, -1}}}, {-kHighsInf, 5, {{0, 1}, {2, 1}}}});
    lp.col_cost_ = {1, 2, 3};
    return lp;
}

std::unique_ptr<EqualityReduction> reduce(const ProblemView& problem,
                                          const ExecutionContext& exec) {
    StartBudget budget(exec, size_t{1} << 30);
    return reduce_equalities(problem, budget);
}

}  // namespace

TEST_CASE("personas: the p-median start finds the epigraph model's optimum",
          "[core][fj_personas]") {
    const HighsLp lp = pmedian_epigraph();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    StartBudget budget(s.exec, 100'000);
    const size_t cap = pmedian_effort_cap(budget);
    REQUIRE(cap == 100'000 / kPmedianLaneShareDen);
    // The start it is given is ignored, empty or not.
    std::vector<double> x;
    Rng rng = pmedian_rng(0);
    REQUIRE(pmedian_start(s.problem, rng, x, budget));
    CHECK(is_feasible(lp, x));
    // Open {1, 3}, the hub just above the longest distance served.
    CHECK(x[0] == 0);
    CHECK(x[1] == 1);
    CHECK(x[2] == 0);
    CHECK(x[3] == 1);
    CHECK(x[kHub] > 0.5);
    CHECK(std::abs(s.problem.objective(x) - pmedian_epigraph_optimum()) < 1e-9);
    // cuOpt's search spends its budget: restarts until the cap.
    CHECK_FALSE(budget.expired());
    CHECK(budget.effort() >= cap);
    CHECK(budget.effort() < 2 * cap);
    // A point to beat it does not beat by `kStartCommitGain` keeps nothing.
    std::vector<double> y;
    StartBudget again(s.exec, 100'000);
    Rng other = pmedian_rng(0);
    CHECK_FALSE(pmedian_start(s.problem, other, y, again, s.problem.objective(x)));
    CHECK(y.empty());
}

TEST_CASE("personas: the p-median start reads the chain form", "[core][fj_personas]") {
    const HighsLp lp = pmedian_chain();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    std::vector<double> x(13, 0.5);
    StartBudget budget(s.exec, 100'000);
    const size_t cap = pmedian_effort_cap(budget);
    Rng rng = pmedian_rng(0);
    REQUIRE(pmedian_start(s.problem, rng, x, budget));
    CHECK(is_feasible(lp, x));
    // Facilities 1 and 3 closed (at 1), every chain column 0.
    std::vector<double> expected(13, 0.0);
    expected[1] = expected[3] = 1;
    CHECK(x == expected);
    CHECK(budget.effort() >= cap);
}

TEST_CASE("personas: the p-median start leaves a model it does not recognise alone",
          "[core][fj_personas]") {
    Highs highs;
    const auto unchanged = [&](const HighsLp& lp) {
        const Setup s(lp, highs.getOptions().log_options);
        std::vector<double> x(static_cast<size_t>(lp.num_col_), 0.0);
        const std::vector<double> before = x;
        StartBudget budget(s.exec, 100'000);
        Rng rng = pmedian_rng(0);
        CHECK_FALSE(pmedian_start(s.problem, rng, x, budget));
        CHECK(x == before);
        CHECK_FALSE(budget.expired());
        CHECK(budget.effort() < pmedian_effort_cap(budget));
    };
    // All binary: neither form.
    unchanged(chain_cover());
    unchanged(fixed_charge_network());
    // One facility open, or every one: no swap to search.
    unchanged(pmedian_epigraph(1));
    unchanged(pmedian_epigraph(4));
    // A client whose costs are not one weight times its distances.
    HighsLp skewed = pmedian_epigraph();
    skewed.col_cost_[assignment(0, 0)] *= 2;
    unchanged(skewed);
    // A chain column made integer.
    HighsLp integer_chain = pmedian_chain();
    integer_chain.integrality_[4] = HighsVarType::kInteger;
    unchanged(integer_chain);
}

TEST_CASE("personas: the p-median start spends nothing past the deadline or the lane",
          "[core][fj_personas]") {
    const HighsLp lp = pmedian_epigraph();
    Highs highs;
    Setup s(lp, highs.getOptions().log_options);
    const std::vector<double> before(17, 0.0);
    std::vector<double> x = before;
    Rng rng = pmedian_rng(0);
    // Nothing left of the lane: nothing to spend, nothing charged.
    StartBudget spent(s.exec, 0);
    CHECK_FALSE(pmedian_start(s.problem, rng, x, spent));
    CHECK(spent.effort() == 0);
    CHECK(x == before);
    // Past the deadline: the first poll returns.
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    StartBudget late(s.exec, 100'000);
    CHECK_FALSE(pmedian_start(s.problem, rng, x, late));
    CHECK(late.expired());
    CHECK(late.effort() == 0);
    CHECK(x == before);
}

TEST_CASE("personas: lane 5 starts from the p-median point, which the network start must beat",
          "[core][fj_personas]") {
    const HighsLp lp = pmedian_epigraph();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    const auto lane_start = [&](size_t slot) {
        std::vector<double> start;
        StartBudget budget(s.exec, 100'000);
        apply_lane_start(slot, lane_persona(structure, s.problem.nnz, slot), s.problem, structure,
                         0, start, budget);
        return start;
    };
    std::vector<double> point;
    StartBudget budget(s.exec, 100'000);
    Rng rng = pmedian_rng(0);
    REQUIRE(pmedian_start(s.problem, rng, point, budget));
    for (const size_t slot : {size_t{5}, size_t{5} + kLanePeriod}) {
        CAPTURE(slot);
        REQUIRE(lane_persona(structure, s.problem.nnz, slot) == FjPersona::kPmedian);
        CHECK(lane_start(slot) == point);
    }
    CHECK(lane_start(7) != point);
    // The network start keeps a tree only below `beat` by `kStartCommitGain`.
    const HighsLp network = fixed_charge_network();
    const Setup n(network, highs.getOptions().log_options);
    const double tree = n.problem.objective(kNetworkTree);
    const auto kept_below = [&](double beat) {
        std::vector<double> x;
        StartBudget b(n.exec, 1'000'000);
        Rng r = network_rng(0);
        return fixed_charge_network_start(n.problem, r, x, b, nullptr, beat);
    };
    CHECK(kept_below(tree + (2 * kStartCommitGain)));
    CHECK_FALSE(kept_below(tree + (kStartCommitGain / 2)));
}

TEST_CASE("substitution: an equality's cheapest pivot leaves the model, its domain kept as a row",
          "[core][fj_personas][fj_substitution]") {
    CHECK(lane_substitutes(4));
    CHECK(lane_substitutes(8));
    CHECK(lane_substitutes(12));
    CHECK(lane_substitutes(20));
    CHECK_FALSE(lane_substitutes(0));
    CHECK_FALSE(lane_substitutes(16));
    CHECK_FALSE(lane_substitutes(2));

    const HighsLp lp = substitution_model(HighsVarType::kContinuous);
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const auto reduction = reduce(s.problem, s.exec);
    REQUIRE(reduction);
    // x1 = 2 - x0 + x2.
    REQUIRE(reduction->substitutions.size() == 1);
    const EqualitySubstitution& sub = reduction->substitutions[0];
    CHECK(sub.column == 1);
    CHECK(sub.constant == 2.0);
    CHECK(sub.terms == std::vector<std::pair<HighsInt, double>>{{0, -1.0}, {2, 1.0}});
    CHECK(reduction->retained == std::vector<HighsInt>{0, 2});
    // The equality bounds -x0 + x2 by x1's domain less the constant; the
    // other row never held x1; the costs and offset take x1's.
    const ProblemView& view = reduction->view;
    CHECK(view.ncol == 2);
    CHECK(view.nrow == 2);
    CHECK(view.nnz == 4);
    CHECK(*view.row_lower == std::vector<double>{-2, -kHighsInf});
    CHECK(*view.row_upper == std::vector<double>{8, 5});
    CHECK(*view.ar_value == std::vector<double>{-1, 1, 1, 1});
    CHECK(*view.col_cost == std::vector<double>{-1, 5});
    CHECK(view.offset == 4.0);

    // A reduced point lifts to the model's, at the same objective.
    std::vector<double> lifted;
    REQUIRE(lift_solution(*reduction, s.problem, std::vector<double>{1, 3}, lifted));
    CHECK(lifted == std::vector<double>{1, 4, 3});
    CHECK(s.problem.objective(lifted) == 18.0);
    CHECK(view.objective({1, 3}) == 18.0);
    // One that breaks a row of the model is refused, as is one whose pivot
    // leaves its domain (x1 = 11, clamped to 10, breaks the equality).
    CHECK_FALSE(lift_solution(*reduction, s.problem, std::vector<double>{4, 3}, lifted));
    CHECK_FALSE(lift_solution(*reduction, s.problem, std::vector<double>{0, 9}, lifted));
    CHECK_FALSE(lift_solution(*reduction, s.problem, std::vector<double>{1}, lifted));

    // A start keeps the retained columns, clamped into the reduced domains;
    // a short one becomes the bound start.
    LaneDomains domains{.lower = {0, 0}, .upper = {10, 4}};
    std::vector<double> start{1.5, 7, 9};
    project_start(*reduction, domains, start);
    CHECK(start == std::vector<double>{1.5, 4});
    std::vector<double> short_start{1, 2};
    project_start(*reduction, domains, short_start);
    CHECK(short_start.empty());
}

TEST_CASE("substitution: an integer pivot needs the gcd of its row",
          "[core][fj_personas][fj_substitution]") {
    Highs highs;
    const auto integers = std::vector<HighsVarType>(2, HighsVarType::kInteger);
    // 2y + 4z = 6: the gcd is 2, so y, at 2, is admissible: y = 3 - 2z,
    // integral at every integral z.
    const HighsLp even = model(integers, {10, 10}, {{6, 6, {{0, 2}, {1, 4}}}});
    const Setup s(even, highs.getOptions().log_options);
    const auto reduction = reduce(s.problem, s.exec);
    REQUIRE(reduction);
    REQUIRE(reduction->substitutions.size() == 1);
    CHECK(reduction->substitutions[0].column == 0);
    CHECK(reduction->substitutions[0].constant == 3.0);
    CHECK(reduction->substitutions[0].terms == std::vector<std::pair<HighsInt, double>>{{1, -2.0}});
    std::vector<double> lifted;
    REQUIRE(lift_solution(*reduction, s.problem, std::vector<double>{1}, lifted));
    CHECK(lifted == std::vector<double>{1, 1});

    // 3y + 2z = 6: the gcd is 1, and neither coefficient is.
    const HighsLp odd = model(integers, {10, 10}, {{6, 6, {{0, 3}, {1, 2}}}});
    const Setup t(odd, highs.getOptions().log_options);
    CHECK_FALSE(reduce(t.problem, t.exec));

    // 2y + w = 3 with w continuous: not an integer row, so only w pivots.
    const HighsLp mixed = model({HighsVarType::kInteger, HighsVarType::kContinuous}, {10, 10},
                                {{3, 3, {{0, 2}, {1, 1}}}});
    const Setup u(mixed, highs.getOptions().log_options);
    const auto mixed_reduction = reduce(u.problem, u.exec);
    REQUIRE(mixed_reduction);
    CHECK(mixed_reduction->substitutions[0].column == 1);
}

TEST_CASE("substitution: a column binary at the slot's domains never pivots",
          "[core][fj_personas][fj_substitution]") {
    // y + z = 1 on integers [0, 10]: both pivot alike, so y, first, does;
    // once the slot's domains narrow y to [0, 1] it is binary, and z does.
    Highs highs;
    const HighsLp lp = model(std::vector<HighsVarType>(2, HighsVarType::kInteger), {10, 10},
                             {{1, 1, {{0, 1}, {1, 1}}}});
    const Setup s(lp, highs.getOptions().log_options);
    const auto wide = reduce(s.problem, s.exec);
    REQUIRE(wide);
    CHECK(wide->substitutions[0].column == 0);
    const LaneDomains domains{.lower = {0, 0}, .upper = {1, 10}};
    const ProblemView narrowed = with_domains(s.problem, domains);
    const auto narrow = reduce(narrowed, s.exec);
    REQUIRE(narrow);
    CHECK(narrow->substitutions[0].column == 1);
}

TEST_CASE("substitution: a pivot whose rewrite passes the fill cap is rejected",
          "[core][fj_personas][fj_substitution]") {
    // x0 + b1 + ... + b5 = 0, x0 on [-5, 0] the only column that may pivot
    // (the b's are binary), and `singletons` rows x0 >= -4: each rewritten
    // row grows from one entry to five.  Two leave 5 + 2 * 5 = 15 nonzeros,
    // within twice the model's 8; three would leave 20, past its 18.
    Highs highs;
    const auto fill_model = [](int singletons) {
        std::vector<HighsVarType> integrality(6, HighsVarType::kInteger);
        integrality[0] = HighsVarType::kContinuous;
        std::vector<Row> rows{{0, 0, {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}}}};
        for (int k = 0; k < singletons; ++k) {
            rows.push_back({-4, kHighsInf, {{0, 1}}});
        }
        HighsLp lp = model(integrality, std::vector<double>(6, 1.0), rows);
        lp.col_lower_[0] = -5;
        lp.col_upper_[0] = 0;
        return lp;
    };
    const HighsLp two = fill_model(2);
    const Setup s(two, highs.getOptions().log_options);
    const auto reduction = reduce(s.problem, s.exec);
    REQUIRE(reduction);
    CHECK(reduction->view.nnz == 15);
    CHECK(*reduction->view.row_lower == std::vector<double>{-5, -4, -4});

    const HighsLp three = fill_model(3);
    const Setup t(three, highs.getOptions().log_options);
    CHECK_FALSE(reduce(t.problem, t.exec));

    // No effort left for the reduction: nothing is built.
    StartBudget broke(s.exec, 0);
    CHECK_FALSE(reduce_equalities(s.problem, broke));
}

TEST_CASE("substitution: lane 8 searches the reduced model and offers only lifted points",
          "[core][fj_personas][fj_substitution]") {
    const HighsLp lp = substitution_model(HighsVarType::kInteger);
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs::parallel::initialize_scheduler();
    const Setup s(lp, highs.getOptions().log_options);
    // One slot on the caller's thread, so the slot surely runs; FJ checks
    // its cap only at a callback, so the total allows a few dozen attempts,
    // rebuilds from the pool among them.
    HeuristicBudget budget = make_until_stopped_budget(1024, 1);
    budget.total = size_t{1} << 24;
    budget.fj_personas = true;
    const RestartSource no_source;
    // Slot 8 starts every worker, rebuilds included, in the reduced space;
    // slot 2, which propagates but does not substitute, in the model's, as
    // does slot 4, whose affine start solves the model: a feasible start
    // skips the substitution, as cuOpt's `feasible_found` does.
    for (const auto& [slot, width] :
         {std::pair{8, size_t{2}}, std::pair{2, size_t{3}}, std::pair{4, size_t{3}}}) {
        StartLog log;
        SolutionSink sink(*s.problem.integrality, 0);
        REQUIRE(fj::run_until_stopped(s.problem, budget, s.exec, slot, no_source, sink) > 0);
        REQUIRE_FALSE(log.starts.empty());
        for (size_t i = 0; i < log.starts.size(); ++i) {
            CHECK(log.uppers[i].size() == width);
            CHECK((log.points[i].empty() || log.points[i].size() == width));
        }
        CHECK(log.first(slot).size() == width);
        // What reached the pool is a point of the model, and feasible.
        std::vector<double> best;
        REQUIRE(sink.copy_best(best));
        CHECK(is_feasible(lp, best));
    }
}

TEST_CASE("substitution: a rejected lift drops the reduction only if the slot found nothing",
          "[core][fj_personas][fj_substitution]") {
    const HighsLp lp = substitution_model(HighsVarType::kInteger);
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs::parallel::initialize_scheduler();
    const Setup s(lp, highs.getOptions().log_options);
    HeuristicBudget budget = make_until_stopped_budget(1024, 1);
    budget.total = size_t{1} << 24;
    budget.fj_personas = true;
    const RestartSource no_source;
    const auto run = [&](size_t rejected, StartLog& log, SolutionSink& sink) {
        FjWorker::reject_lift_for_test(rejected);
        // Slot 8: its lane runs no affine or network start, so its start is
        // never feasible ahead of the substitution.
        const size_t effort = fj::run_until_stopped(s.problem, budget, s.exec, 8, no_source, sink);
        // Disarmed before a failed `REQUIRE` could leave it armed for the
        // tests after this one.
        const size_t unspent = FjWorker::reject_lift_for_test(0);
        REQUIRE(effort > 0);
        // The refused lift happened.
        CHECK(unspent == 0);
        REQUIRE_FALSE(log.starts.empty());
        CHECK(log.uppers.front().size() == 2);
    };
    // The first find refused: nothing was offered, so the slot goes on in
    // its own model, on a fresh worker, and finds there; a run that ends on
    // a stall goes on too.
    for (const bool stall_ends : {false, true}) {
        budget.fj_stall_ends_run = stall_ends;
        StartLog log;
        SolutionSink sink(*s.problem.integrality, 0);
        run(1, log, sink);
        REQUIRE(log.starts.size() >= 2);
        for (size_t i = 1; i < log.starts.size(); ++i) {
            CHECK(log.uppers[i].size() == 3);
        }
        std::vector<double> best;
        REQUIRE(sink.copy_best(best));
        CHECK(is_feasible(lp, best));
    }
    // The second refused, after a lifted find was offered: the slot stays in
    // the reduced model.
    {
        budget.fj_stall_ends_run = false;
        StartLog log;
        SolutionSink sink(*s.problem.integrality, 0);
        run(2, log, sink);
        CHECK(log.starts.size() >= 2);
        for (const std::vector<double>& upper : log.uppers) {
            CHECK(upper.size() == 2);
        }
    }
    // A run that ends on a stall ends at that refused lift, as cuOpt's lane
    // returns after a lifted find, rather than rebuilding.  A worker
    // patience of many attempts keeps the first worker going past its first
    // find to its second.
    budget.fj_stall_ends_run = true;
    budget.worker_stale = size_t{1} << 16;
    StartLog log;
    SolutionSink sink(*s.problem.integrality, 0);
    run(2, log, sink);
    CHECK(log.starts.size() == 1);
    for (const std::vector<double>& upper : log.uppers) {
        CHECK(upper.size() == 2);
    }
}

namespace {

// A unit-commitment model (#397): `kUcUnits` units over `periods` periods,
// each unit-period's columns `u` (on), `m` (its one mode, `m - u = 0`),
// `p` (production, `Pmin m <= p <= Pmax m` as two capacity rows), `su` and
// `sd` (startup and shutdown, `su - sd - u_t + u_(t-1) = 0`, against the
// unit's initial state at t = 0); per period a balance row `sum p = D_t`
// and a reserve row `sum Pmax u - sum p >= kUcReserve`; per unit a min-up
// row `u_t - u_(t-1) - u_(t+1) <= 0` for each inner period.  Units 0 and 1
// start on.  Marginal and fixed costs rise with the unit.
constexpr HighsInt kUcUnits = 6;
constexpr HighsInt kUcFields = 5;
constexpr HighsInt kUcOn = 0;
constexpr HighsInt kUcMode = 1;
constexpr HighsInt kUcPower = 2;
constexpr HighsInt kUcStartup = 3;
constexpr HighsInt kUcShutdown = 4;
constexpr double kUcMin = 10;
constexpr double kUcMax = 100;
constexpr double kUcReserve = 50;
constexpr double kUcStartupCost = 200;

HighsInt uc_col(HighsInt unit, HighsInt t, HighsInt periods, HighsInt field) {
    return (kUcFields * ((unit * periods) + t)) + field;
}

double uc_demand(HighsInt t) {
    return 150 + (100.0 * ((7 * t) % 13) / 12);
}

double uc_marginal(HighsInt unit) {
    return 10 + (5.0 * unit);
}

double uc_fixed(HighsInt unit) {
    return 100 + (20.0 * unit);
}

HighsLp unit_commitment(HighsInt periods = static_cast<HighsInt>(kUnitCommitmentHorizon)) {
    const auto col = [&](HighsInt i, HighsInt t, HighsInt f) { return uc_col(i, t, periods, f); };
    std::vector<Row> rows;
    for (HighsInt i = 0; i < kUcUnits; ++i) {
        for (HighsInt t = 0; t < periods; ++t) {
            rows.push_back({0, 0, {{col(i, t, kUcMode), 1}, {col(i, t, kUcOn), -1}}});
            rows.push_back(
                {-kHighsInf, 0, {{col(i, t, kUcPower), -1}, {col(i, t, kUcMode), kUcMin}}});
            rows.push_back(
                {0, kHighsInf, {{col(i, t, kUcPower), -1}, {col(i, t, kUcMode), kUcMax}}});
            Row transition{0, 0, {{col(i, t, kUcStartup), 1}, {col(i, t, kUcShutdown), -1}}};
            transition.entries.push_back({col(i, t, kUcOn), -1});
            if (t > 0) {
                transition.entries.push_back({col(i, t - 1, kUcOn), 1});
            } else if (i < 2) {
                transition.lower = transition.upper = -1;
            }
            rows.push_back(transition);
            if (t > 0 && t + 1 < periods) {
                rows.push_back({-kHighsInf,
                                0,
                                {{col(i, t, kUcOn), 1},
                                 {col(i, t - 1, kUcOn), -1},
                                 {col(i, t + 1, kUcOn), -1}}});
            }
        }
    }
    for (HighsInt t = 0; t < periods; ++t) {
        Row balance{uc_demand(t), uc_demand(t), {}};
        Row reserve{kUcReserve, kHighsInf, {}};
        for (HighsInt i = 0; i < kUcUnits; ++i) {
            balance.entries.push_back({col(i, t, kUcPower), 1});
            reserve.entries.push_back({col(i, t, kUcOn), kUcMax});
            reserve.entries.push_back({col(i, t, kUcPower), -1});
        }
        rows.push_back(balance);
        rows.push_back(reserve);
    }
    const size_t ncol = static_cast<size_t>(kUcFields) * kUcUnits * static_cast<size_t>(periods);
    std::vector<HighsVarType> integrality(ncol, HighsVarType::kContinuous);
    std::vector<double> upper(ncol, kHighsInf);
    HighsLp lp = model(integrality, upper, rows);
    for (HighsInt i = 0; i < kUcUnits; ++i) {
        for (HighsInt t = 0; t < periods; ++t) {
            for (const HighsInt f : {kUcOn, kUcMode}) {
                lp.integrality_[col(i, t, f)] = HighsVarType::kInteger;
                lp.col_upper_[col(i, t, f)] = 1;
            }
            lp.col_cost_[col(i, t, kUcOn)] = uc_fixed(i);
            lp.col_cost_[col(i, t, kUcPower)] = uc_marginal(i);
            lp.col_cost_[col(i, t, kUcStartup)] = kUcStartupCost;
        }
    }
    return lp;
}

// Every unit on in every period, each period dispatched cheapest first: the
// schedule the start's sweep begins from.
double uc_all_on_objective() {
    const auto periods = static_cast<HighsInt>(kUnitCommitmentHorizon);
    double total = (kUcUnits - 2) * kUcStartupCost;
    for (HighsInt t = 0; t < periods; ++t) {
        double need = uc_demand(t) - (kUcUnits * kUcMin);
        for (HighsInt i = 0; i < kUcUnits; ++i) {
            const double add = std::min(need, kUcMax - kUcMin);
            need -= add;
            total += uc_fixed(i) + (uc_marginal(i) * (kUcMin + add));
        }
    }
    return total;
}

}  // namespace

TEST_CASE("personas: the unit-commitment start dispatches a feasible schedule below all-on",
          "[core][fj_personas]") {
    const HighsLp lp = unit_commitment();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    std::vector<double> x;
    StartBudget budget(s.exec, 100'000'000);
    UnitCommitmentReport report;
    REQUIRE(unit_commitment_start(s.problem, x, budget, &report));
    CHECK(is_feasible(lp, x));
    const double objective = s.problem.objective(x);
    CHECK(objective < uc_all_on_objective());
    // The report names the kept point (#402).
    CHECK(report.step == UnitCommitmentStep::kSearch);
    CHECK(report.outcome == UnitCommitmentOutcome::kKept);
    CHECK(std::abs(report.objective - (objective - s.problem.offset)) <=
          1e-9 * std::max(1.0, std::abs(objective)));
    CHECK(budget.effort() > 0);
    // The whole search finishes under the cap: the cap did not cut it short.
    CHECK(budget.effort() <= unit_commitment_effort_cap(StartBudget(s.exec, 100'000'000)));
    // Units 0 and 1 start on, so neither starts up at t = 0.
    const auto periods = static_cast<HighsInt>(kUnitCommitmentHorizon);
    for (HighsInt i = 0; i < 2; ++i) {
        CHECK(x[uc_col(i, 0, periods, kUcStartup)] == 0);
    }
}

TEST_CASE("personas: a cap reached in the search keeps the best schedule found",
          "[core][fj_personas]") {
    const HighsLp lp = unit_commitment();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    std::vector<double> full;
    StartBudget unbound(s.exec, 100'000'000);
    REQUIRE(unit_commitment_start(s.problem, full, unbound));
    // Half the full search's effort as the cap: the recognition fits, the
    // search stops early and keeps what it found.
    const size_t half = unbound.effort() / 2;
    StartBudget capped(s.exec, half / kUnitCommitmentLaneShareNum * kUnitCommitmentLaneShareDen);
    REQUIRE(unit_commitment_effort_cap(capped) <= half);
    std::vector<double> x;
    UnitCommitmentReport report;
    REQUIRE(unit_commitment_start(s.problem, x, capped, &report));
    CHECK(capped.effort() < unbound.effort());
    CHECK(is_feasible(lp, x));
    CHECK(s.problem.objective(x) >= s.problem.objective(full));
    // A point the cut search kept is reported kept, not cut (#402).
    CHECK(report.step == UnitCommitmentStep::kSearch);
    CHECK(report.outcome == UnitCommitmentOutcome::kKept);
    // A cap the recognition reaches keeps nothing.
    const std::vector<double> before(x);
    StartBudget tiny(s.exec, 1'000);
    CHECK_FALSE(unit_commitment_start(s.problem, x, tiny, &report));
    CHECK(x == before);
    CHECK(report.outcome == UnitCommitmentOutcome::kCap);
    CHECK(report.step != UnitCommitmentStep::kSearch);
}

TEST_CASE("personas: the unit-commitment start stops at the deadline and declines other models",
          "[core][fj_personas]") {
    Highs highs;
    const std::vector<double> before(3, 1.0);
    // 167 periods: every family is there but the horizon.
    const HighsLp short_horizon =
        unit_commitment(static_cast<HighsInt>(kUnitCommitmentHorizon) - 1);
    const Setup h(short_horizon, highs.getOptions().log_options);
    std::vector<double> x = before;
    StartBudget budget(h.exec, 100'000'000);
    UnitCommitmentReport report;
    CHECK_FALSE(unit_commitment_start(h.problem, x, budget, &report));
    CHECK(x == before);
    // The horizon is read with the balance rows (#402).
    CHECK(report.step == UnitCommitmentStep::kPeriods);
    CHECK(report.outcome == UnitCommitmentOutcome::kDeclined);
    // A model of another class, with too few binaries.
    const HighsLp other = pmedian_epigraph();
    const Setup o(other, highs.getOptions().log_options);
    StartBudget small(o.exec, 100'000'000);
    CHECK_FALSE(unit_commitment_start(o.problem, x, small, &report));
    CHECK(x == before);
    CHECK(report.step == UnitCommitmentStep::kBinaries);
    CHECK(report.outcome == UnitCommitmentOutcome::kDeclined);
    // Past the deadline: the first poll returns, nothing charged.
    const HighsLp lp = unit_commitment();
    Setup s(lp, highs.getOptions().log_options);
    const std::atomic<bool> stopped{true};
    s.exec.stop = &stopped;
    StartBudget late(s.exec, 100'000'000);
    CHECK_FALSE(unit_commitment_start(s.problem, x, late, &report));
    CHECK(late.expired());
    CHECK(late.effort() == 0);
    CHECK(x == before);
    CHECK(report.outcome == UnitCommitmentOutcome::kDeadline);
}

TEST_CASE("personas: lane 6 starts from the unit-commitment point", "[core][fj_personas]") {
    const HighsLp lp = unit_commitment();
    Highs highs;
    const Setup s(lp, highs.getOptions().log_options);
    const RowStructure structure = detect_structure(s.problem);
    std::vector<double> point;
    StartBudget budget(s.exec, 100'000'000);
    REQUIRE(unit_commitment_start(s.problem, point, budget));
    for (const size_t slot : {size_t{6}, size_t{6} + kLanePeriod}) {
        CAPTURE(slot);
        REQUIRE(lane_persona(structure, s.problem.nnz, slot) == FjPersona::kUnitCommitment);
        // With the lane's domains, as the dispatch passes them: the start
        // runs on the propagated bounds, and the network start after it
        // must beat the kept point.
        std::vector<double> start;
        StartBudget lane(s.exec, 100'000'000);
        LaneDomains d;
        apply_lane_start(slot, lane_persona(structure, s.problem.nnz, slot), s.problem, structure,
                         0, start, lane, &d);
        CHECK_FALSE(d.lower.empty());
        CHECK(is_feasible(lp, start));
        CHECK(s.problem.objective(start) == s.problem.objective(point));
        // The lane's domains carry the start's report to its log line (#402).
        CHECK(d.unit_commitment.outcome == UnitCommitmentOutcome::kKept);
    }
}
