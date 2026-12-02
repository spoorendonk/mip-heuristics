#pragma once

#include "rng.h"
#include "util/HighsInt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

struct ProblemView;
struct RowStructure;
struct ExactKRow;
struct ExecutionContext;

// How often a start polls the deadline: every this many units of its charge.
inline constexpr size_t kStartPollEffort = 100'000;

// What building an FJ start costs, and when it must stop (#326): the
// coefficients and sorted entries it reads, in FJ's effort unit, and the
// solve's deadline (`ExecutionContext::past_deadline`), polled at the first
// charge and then every `kStartPollEffort` units.  `fj::run` adds the charge
// to the slot's first attempt.  The deadline, not a clock of the start's own
// (cuOpt's 0.4 s and 0.5 s), which would make the start depend on the
// machine.  A step the deadline cuts short keeps its input: the start is the
// last step's result that finished, or the one it was handed.  Every persona start
// `fj::run` builds before a slot's first attempt takes one of these; a start
// built elsewhere (`fpr_lp`'s LP-rounded one) is charged by its own caller.
// `lane_effort` is the effort of the worker the start is for, which the
// charge comes off (`fj::run`'s `per_worker`); only the affine, network,
// p-median and unit-commitment starts read it (`lane_left`), for their
// share of the lane.
class StartBudget {
public:
    explicit StartBudget(const ExecutionContext& exec,
                         size_t lane_effort = std::numeric_limits<size_t>::max())
        : exec_(exec), lane_effort_(lane_effort) {}

    // Charge `effort`; true once the deadline has passed, and from then on.
    bool charge(size_t effort) {
        effort_ += effort;
        if (!expired_ && effort_ >= next_poll_) {
            poll();
        }
        return expired_;
    }
    [[nodiscard]] bool expired() const { return expired_; }
    [[nodiscard]] size_t effort() const { return effort_; }
    // What the worker's effort has left past this charge.
    [[nodiscard]] size_t lane_left() const {
        return lane_effort_ - std::min(lane_effort_, effort_);
    }

private:
    void poll();

    const ExecutionContext& exec_;
    size_t lane_effort_;
    size_t effort_ = 0;
    size_t next_poll_ = 0;
    bool expired_ = false;
};

// FJ lane personas (#206, #365; cuOpt's CPU FJ portfolio, `portfolio.cpp`
// `apply_lane_diversification`): with `mip_heuristic_fj_personas`, FJ slot
// `s` is cuOpt's lane `s % kLanePeriod`, and its first worker starts from a
// point built for the structure the model has, instead of only from another
// seed (`lane_persona`, `apply_lane_start`); its weights and moves follow
// the lane too (`lane_weight_policy`, `lane_move_policy`).  Rebuilt workers
// restart from the pool as before.  Building a start is charged to FJ's
// effort and polls the deadline, through a `StartBudget`; it is a few
// passes over the rows, on a model of at most `kPersonaNnzLimit` nonzeros,
// but lane 8's precedence start, up to `kPrecedencePasses` passes bounded
// by `kPrecedenceEffortCap`, the affine start of lanes 2, 4 and 11, a
// descent that runs to its cap (`affine_effort_cap`) unless it reaches a
// feasible point, and the network start of every lane but 0 and 8, shortest
// paths and reparenting bounded by `network_effort_cap`.
enum class FjPersona : uint8_t {
    // The plain start: the resolved point, else each column's bound.
    kSeeded,
    // cuOpt's `apply_greedy_covering_start` on the plain start.
    kCovering,
    // cuOpt's `apply_exact_k_start`, then the covering start: lane 8's
    // construction-time starts, alone when its precedence start does not
    // apply.
    kExactK,
    // Lane 8 (#370): its construction-time starts as `lane_persona` would
    // pick them without this one (exact-k then covering, covering, or none),
    // then cuOpt's `apply_precedence_completion_start`, which cuOpt runs
    // after them, on the lane's own worker.
    kPrecedence,
    // cuOpt's `apply_structural_completion_start` (#369; lanes 1 and 9): the
    // lock-weighted start, the exact-k start, the covering start, then
    // `anchor_repair`.
    kCompletion,
    // Lane 11: the covering start, the completion, the covering start again,
    // then the affine start (#371), which cuOpt runs on the lane's own
    // worker, after them.
    kCoveringCompletion,
    // Lanes 2 and 4 (#371): cuOpt's `apply_affine_equality_start` alone.
    kAffine,
    // Lane 12: cuOpt's `apply_ambiguous_lock_start`, the covering start, then
    // the completion.
    kAmbiguousLock,
    // Lane 15: the completion, then cuOpt's `apply_ordinal_midpoint_start`.
    kOrdinalMidpoint,
    // Lane 5 (#396): cuOpt's `apply_pmedian_start`, before the network
    // start, a no-op on a model it does not recognise.
    kPmedian,
    // Lane 6 (#397): cuOpt's `apply_unit_commitment_start`, after bound
    // propagation and before the network start, a no-op on a model it does
    // not recognise.
    kUnitCommitment,
};

// cuOpt's `start_nnz_limit`: no start persona on a larger model.
inline constexpr size_t kPersonaNnzLimit = 8'000'000;
// cuOpt's `integer_domain_limit` (`cap_integer_domains`, #379): every step of
// a lane start, bound propagation included, reads an integer column's domain
// cut to `[-kIntegerDomainLimit, kIntegerDomainLimit]`, unless that range is
// empty; a propagating lane's workers search it too.
inline constexpr double kIntegerDomainLimit = 1e7;
// cuOpt's `start_magnitude_limit` (`clamp_start_magnitude`, #379): a lane
// start ends with every column, continuous ones too, clamped into its domain
// cut to `[-kStartMagnitudeLimit, kStartMagnitudeLimit]`, unless that range
// is empty.
inline constexpr double kStartMagnitudeLimit = 1e7;
// cuOpt's `max_passes` of its covering start.
inline constexpr int kCoveringPasses = 2;
// cuOpt's `anchor_repair_violated_share`: the anchor repair runs only when
// more than `nrow / kAnchorRepairViolatedShare` rows (integer division) are
// violated.
inline constexpr HighsInt kAnchorRepairViolatedShare = 5;
// The ambiguous-lock start: a column whose up and down locks differ by at
// most this goes to a random bound (cuOpt's `std::abs(up - down) <= 1`).
inline constexpr HighsInt kAmbiguousLockGap = 1;
// cuOpt's `fj_ambiguous_lock_rng_stream`: the ambiguous-lock coins are their
// own stream of the slot's seed (`ambiguous_lock_rng`).
inline constexpr uint64_t kAmbiguousLockStream = 1;
// The ordinal-midpoint start's gate (cuOpt's literals): groups of at least
// `kOrdinalMinWidth` members, at least `kOrdinalMinGroups` of them, covering
// at least `kOrdinalCoverNum / kOrdinalCoverDen` of the binary columns.
inline constexpr HighsInt kOrdinalMinWidth = 3;
inline constexpr size_t kOrdinalMinGroups = 16;
inline constexpr int64_t kOrdinalCoverNum = 3;
inline constexpr int64_t kOrdinalCoverDen = 4;
// The precedence start's gate (cuOpt's `precedence_lower_num` / `_den`): at
// least `kPrecedenceLowerNum / kPrecedenceLowerDen` of the rows have a finite
// lower side and no upper one.
inline constexpr int64_t kPrecedenceLowerNum = 9;
inline constexpr int64_t kPrecedenceLowerDen = 10;
// cuOpt's `precedence_passes`.
inline constexpr int kPrecedencePasses = 24;
// The precedence start's own cap, in effort units of its charge, standing in
// for cuOpt's `precedence_budget_s` of 0.05 s: about a 0.05 s sweep of a
// row-wise matrix at some 4e8 entries a second.  Reaching it ends the start
// as cuOpt's clock does; the deadline still cuts it as any step's.
inline constexpr size_t kPrecedenceEffortCap = 20'000'000;
// The affine start (#371; cuOpt's literals in `apply_affine_equality_start`):
// a block of at most `kAffineMaxRows` equality rows, and at most
// `kAffineBlockEntries / ncol` so the block's columns stay that many
// entries; a Gram-row cache of at most `kAffineCacheRows` rows and
// `kAffineCacheEntries / ncol` (at least one); `kAffineRidge` added to the
// Gram diagonal before its Cholesky factor; the residual refreshed from the
// model every `kAffineRefreshPeriod` iterations; a move kept only if it
// lowers the objective by more than `kAffineMinGain`; at most
// `kAffineDonorDraws` donors tried per exchange; a stalled descent's
// multipliers raised by `kAffineMultiplierStep` times the residual and
// multiplied by `kAffineMultiplierDecay` every `kAffineDecayPeriod`
// stalls; and a residual below `kAffineSolvedMetric` ends the descent.
inline constexpr size_t kAffineMaxRows = 64;
inline constexpr size_t kAffineBlockEntries = size_t{4} << 20;
inline constexpr size_t kAffineCacheRows = 256;
inline constexpr size_t kAffineCacheEntries = size_t{2} << 20;
inline constexpr double kAffineRidge = 1e-9;
inline constexpr int kAffineRefreshPeriod = 256;
inline constexpr double kAffineMinGain = 1e-12;
inline constexpr size_t kAffineDonorDraws = 12;
inline constexpr double kAffineMultiplierStep = 0.1;
inline constexpr double kAffineMultiplierDecay = 0.5;
inline constexpr int kAffineDecayPeriod = 100;
inline constexpr double kAffineSolvedMetric = 1e-26;
// The affine start's cap, standing in for cuOpt's `min(3 s, 0.3 × the
// lane's time left)`: `kAffineEffortCap` units, about 3 s at the
// precedence start's 4e8 a second, or `kAffineLaneShareNum /
// kAffineLaneShareDen` of what the worker's effort has left
// (`StartBudget::lane_left`), whichever is less (`affine_effort_cap`).
inline constexpr size_t kAffineEffortCap = 1'200'000'000;
inline constexpr size_t kAffineLaneShareNum = 3;
inline constexpr size_t kAffineLaneShareDen = 10;
// The affine start's exchange draws are this stream of the slot's seed
// (`affine_rng`), apart from the worker's own and the ambiguous-lock coins.
inline constexpr uint64_t kAffineStream = 2;
// The affine start's setup reads its cap and the deadline every this many
// columns of each sweep, where cuOpt's reads its clock (`sweep_stop`).
inline constexpr size_t kAffineCheckColumns = 256;
// Bound propagation (#386; cuOpt's `bound_prop_rounds` and
// `bound_prop_commit_scale`): at most `kBoundPropRounds` passes over the
// rows, and a bound moved only by more than `kBoundPropCommitScale` times
// the view's `feastol`, where cuOpt's reads its absolute tolerance.
inline constexpr int kBoundPropRounds = 10;
inline constexpr double kBoundPropCommitScale = 1e3;

// The fixed-charge network start (#383; cuOpt's literals in
// `apply_fixed_charge_network_start`): arc weights jittered by
// `kNetworkJitter`, or `kNetworkJitterBoth` when every arc has both a fixed
// and a unit cost; nodes reparented only on a network of at most
// `kNetworkReparentNodes` nodes, for a gain above `kNetworkReparentGain`;
// the cap and deadline read every `kNetworkCheckPeriod` columns or arcs.
inline constexpr double kNetworkJitter = 0.15;
inline constexpr double kNetworkJitterBoth = 0.30;
inline constexpr size_t kNetworkReparentNodes = 1024;
inline constexpr double kNetworkReparentGain = 1e-9;
inline constexpr size_t kNetworkCheckPeriod = 1024;
// The network start's cap, standing in for cuOpt's `min(0.5 s, 0.1 × the
// lane's time left)`: `kNetworkEffortCap` units, about 0.5 s at the
// precedence start's 4e8 a second, or `1 / kNetworkLaneShareDen` of what
// the worker's effort has left, whichever is less (`network_effort_cap`).
inline constexpr size_t kNetworkEffortCap = 200'000'000;
inline constexpr size_t kNetworkLaneShareDen = 10;
// The network start's jitter is this stream of the slot's seed
// (`network_rng`).
inline constexpr uint64_t kNetworkStream = 3;

// cuOpt's `breakthrough_move_epsilon`, as its `try_commit_start` reads it: a
// start after one a lane already kept is kept only if its objective is below
// the kept one's by more than this (the p-median and network starts, #396,
// after a kept p-median or unit-commitment point, #397).
inline constexpr double kStartCommitGain = 1e-4;

// The p-median start (#396; cuOpt's literals in `cpu/starts/pmedian.cpp`):
// at most `kPmedianMaxEntries` client-facility pairs; a client's costs one
// weight times its distances, to `kPmedianWeightTolerance` relative; a swap
// taken only for a gain above `kPmedianSwapGain`.
inline constexpr int64_t kPmedianMaxEntries = int64_t{1} << 20;
inline constexpr double kPmedianWeightTolerance = 1e-10;
inline constexpr double kPmedianSwapGain = 1e-8;
// The p-median start's cap, standing in for cuOpt's `min(0.5 s, 0.1 × the
// lane's time left)`: `kPmedianEffortCap` units, about 0.5 s at the
// precedence start's 4e8 a second, or `1 / kPmedianLaneShareDen` of what
// the worker's effort has left, whichever is less (`pmedian_effort_cap`).
inline constexpr size_t kPmedianEffortCap = 200'000'000;
inline constexpr size_t kPmedianLaneShareDen = 10;
// The p-median start's restarts are this stream of the slot's seed
// (`pmedian_rng`).
inline constexpr uint64_t kPmedianStream = 4;

// The unit-commitment start (#397; cuOpt's literals in
// `apply_unit_commitment_start`): coefficients matched and the audit run
// to `kUnitCommitmentTolerance`; unserved demand, overgeneration, a reserve
// shortfall and an audit violation scored at `kUnitCommitmentPenalty` a
// unit; at least `kUnitCommitmentMinGroups` binaries and mode groups and
// `kUnitCommitmentMinProducts` production columns, over exactly
// `kUnitCommitmentHorizon` balance rows; aliases settled in
// `kUnitCommitmentAliasPasses` passes, modes swapped in
// `kUnitCommitmentSwapPasses`, repair slacks raised in
// `kUnitCommitmentSlackPasses`; the committed capacity swept in
// `kUnitCommitmentSweepSteps` steps, then units flipped in
// `kUnitCommitmentFlipPasses` passes; the recognition polls its cap and
// the deadline every `kUnitCommitmentCheckPeriod` rows or columns.
inline constexpr double kUnitCommitmentTolerance = 1e-7;
inline constexpr double kUnitCommitmentPenalty = 1e6;
inline constexpr size_t kUnitCommitmentMinGroups = 1000;
inline constexpr size_t kUnitCommitmentMinProducts = 1000;
inline constexpr size_t kUnitCommitmentHorizon = 168;
inline constexpr int kUnitCommitmentAliasPasses = 3;
inline constexpr int kUnitCommitmentSwapPasses = 2;
inline constexpr int kUnitCommitmentSlackPasses = 3;
inline constexpr int kUnitCommitmentSweepSteps = 16;
inline constexpr int kUnitCommitmentFlipPasses = 2;
inline constexpr size_t kUnitCommitmentCheckPeriod = 256;
// The unit-commitment start's cap, standing in for cuOpt's `min(0.75 s,
// 0.15 × the lane's time left)`: `kUnitCommitmentEffortCap` units, about
// 0.75 s at the precedence start's 4e8 a second, or
// `kUnitCommitmentLaneShareNum / kUnitCommitmentLaneShareDen` of what the
// worker's effort has left, whichever is less
// (`unit_commitment_effort_cap`).
inline constexpr size_t kUnitCommitmentEffortCap = 300'000'000;
inline constexpr size_t kUnitCommitmentLaneShareNum = 15;
inline constexpr size_t kUnitCommitmentLaneShareDen = 100;

// cuOpt's lane count.  cuOpt runs at most 16 lanes and numbers no lane past
// 15; FJ here may have more slots, and they wrap to lane `slot % 16`, so
// slots 0, 16, … are all lane 0, vanilla FJ.
inline constexpr size_t kLanePeriod = 16;

constexpr size_t lane_of(size_t slot) {
    return slot % kLanePeriod;
}

// The start persona of each lane, as cuOpt's lanes start in its solver
// (`apply_lane_diversification`'s start switch and the lane tests after
// it), in its order: the completion on lanes 1 and 9, covering on lanes 3
// and 10, exact-k then covering then the precedence start on lane 8 (the
// last on its worker, #370), covering then the completion then covering on
// lane 11, then the affine start (#371, on its worker), ambiguous lock then
// covering then the completion on lane 12, the completion then the ordinal
// midpoint on lane 15, the p-median start on lane 5 (#396, on its worker,
// before the network start), the unit-commitment start on lane 6 (#397,
// on its worker, after bound propagation and before the network start),
// and the affine start alone on lanes 2 and 4.  Lane
// 4's construction case runs only without an LP start, and cuOpt's lane 4
// always sets one (a no-op there: its lanes carry no LP, #377), so its only
// start is the affine one; lane 12 shares that case and sets none.  Lane 10
// turns the affine start off, which cuOpt never set on it.  The other
// lanes' starts are not ported yet (#312's sub-issues) and stay seeded;
// lane 0 is vanilla FJ, though cuOpt's also takes the precedence start.
inline constexpr std::array<FjPersona, kLanePeriod> kLanePersonas = [] {
    std::array<FjPersona, kLanePeriod> lanes{};
    lanes.fill(FjPersona::kSeeded);
    lanes[1] = FjPersona::kCompletion;
    lanes[2] = FjPersona::kAffine;
    lanes[3] = FjPersona::kCovering;
    lanes[4] = FjPersona::kAffine;
    lanes[5] = FjPersona::kPmedian;
    lanes[6] = FjPersona::kUnitCommitment;
    lanes[8] = FjPersona::kPrecedence;
    lanes[9] = FjPersona::kCompletion;
    lanes[10] = FjPersona::kCovering;
    lanes[11] = FjPersona::kCoveringCompletion;
    lanes[12] = FjPersona::kAmbiguousLock;
    lanes[15] = FjPersona::kOrdinalMidpoint;
    return lanes;
}();

// The persona of FJ slot `slot`: its lane's, as far as `structure` supports
// it — covering when a uniform binary row binds from below
// (`RowStructure::lower_bound_rows`); exact-k when an exact-k row with
// `k >= 1` exists, else the covering start it is followed by, if that is
// supported; the precedence persona when `precedence_start_applies`, else
// the exact-k choice; the affine persona when `affine_start_applies` — and
// seeded otherwise.  The completion personas always apply:
// their lock-weighted (or ambiguous-lock) step overwrites the start
// whatever the rows; so do the p-median and unit-commitment personas,
// whose own recognisers make each a no-op on a model of another class.  All seeded above
// `kPersonaNnzLimit`.
FjPersona lane_persona(const RowStructure& structure, size_t nnz, size_t slot);

// Whether slot `slot`'s first start ends with the fixed-charge network
// start (#383; cuOpt's `use_fixed_charge_network_start`), on every lane but
// 0 and 8, when `network_start_applies` and the model is within
// `kPersonaNnzLimit`; after the lane's persona, before its affine start.
constexpr bool lane_runs_network(size_t slot) {
    const size_t lane = lane_of(slot);
    return lane != 0 && lane != 8;
}

// cuOpt's fundamental-cycle pivot (#384; `use_fundamental_cycle_pivot`,
// `network_temperature`): lanes 3, 5, 10 and 13 pivot on the tree their
// network start kept, lane 5 annealing at `kPivotTemperatureLane5` and lane
// 13 at `kPivotTemperatureLane13`, the others taking improving pivots only.
// A lane that keeps its point runs no start, so has no tree to pivot on,
// as cuOpt's `enable_starts = false` clears the pivot.
inline constexpr double kPivotTemperatureLane5 = 0.05;
inline constexpr double kPivotTemperatureLane13 = 0.2;

constexpr bool lane_pivots(size_t slot) {
    const size_t lane = lane_of(slot);
    return lane == 3 || lane == 5 || lane == 10 || lane == 13;
}

constexpr double lane_pivot_temperature(size_t slot) {
    switch (lane_of(slot)) {
        case 5:
            return kPivotTemperatureLane5;
        case 13:
            return kPivotTemperatureLane13;
        default:
            return 0.0;
    }
}

// One arc of the network start (#383): the binary that opens it, the flow
// column its capacity row ties to it, and its end nodes (the root for a
// missing end; both -1 for an inert arc, which touches no node).
struct FjNetworkArc {
    HighsInt binary = -1;
    HighsInt flow = -1;
    HighsInt capacity_row = -1;
    HighsInt source = -1;
    HighsInt target = -1;
    double capacity = 0.0;
    double fix = 0.0;
    double unit = 0.0;
};

// The tree a kept network start leaves (#384; cuOpt's
// `fixed_charge_network`), for the patched
// `FeasibilityJumpSolver::setNetworkBasis`, whose `NetworkBasis` documents
// each field.  Its own type, as `FjWeightPolicy` is; `FjWorker` maps it.
struct FjNetworkBasis {
    std::vector<FjNetworkArc> arcs;
    std::vector<uint8_t> in_tree;
    std::vector<HighsInt> adjacency_start;
    std::vector<HighsInt> adjacency;
    std::vector<HighsInt> closed_arcs;
};

// cuOpt's seeding rule (#365; `early_cpufj.cu:start`,
// `root_heuristics.hpp:start_persistent_lanes`): with an incumbent, odd
// lanes start from it with their starts off, and even lanes start as with
// none, persona applied.  Lane 0 is vanilla FJ here, so it keeps the point.
constexpr bool lane_ignores_point(size_t slot) {
    const size_t lane = lane_of(slot);
    return lane != 0 && lane % 2 == 0;
}

// Whether `slot` searches with the cardinality exchange (#218): cuOpt's
// `use_cardinality_exchange` lanes 1, 7, 11 and 15.  Slot 0 never does: it
// is vanilla FJ.
constexpr bool is_exchange_slot(size_t slot) {
    const size_t lane = lane_of(slot);
    return lane == 1 || lane == 7 || lane == 11 || lane == 15;
}

// Whether `slot` propagates its bounds before it searches (#386): cuOpt's
// `use_bound_prop` lanes, every even one but lane 10, which cuOpt turns off
// for its LP start, and lane 0, vanilla FJ here (cuOpt's low-latency mode,
// which turns it off too, has no counterpart).  Each such lane ignores a
// point, so its start is always built (`apply_lane_start`).
constexpr bool lane_propagates(size_t slot) {
    const size_t lane = lane_of(slot);
    return lane != 0 && lane != 10 && lane % 2 == 0;
}
static_assert([] {
    for (size_t lane = 0; lane < kLanePeriod; ++lane) {
        if (lane_propagates(lane) && !lane_ignores_point(lane)) {
            return false;
        }
    }
    return true;
}());

// One lane's weight dynamics (#366; cuOpt's `apply_lane_diversification`),
// for the patched `FeasibilityJumpSolver::setWeightPolicy`, whose
// `WeightPolicy` documents each field.  The default is upstream's search.
// Its own type, not the solver's, so this header and its constexpr lane
// table stay free of `feasibilityjump.hh`; `FjWorker` maps it across.
struct FjWeightPolicy {
    double smoothing = 0.0;
    double saps = 0.0;
    bool donation = false;
    bool objective_floor = false;
    double floor = 0.0;
    double initial_objective_weight = 0.0;

    bool operator==(const FjWeightPolicy&) const = default;
};

// cuOpt's smoothing probability per local minimum, by `lane % 8`.
inline constexpr std::array<double, 8> kLaneSmoothing = {0.0003, 0.0,    0.001, 0.003,
                                                         0.0001, 0.0006, 0.002, 0.0003};
// cuOpt's lane 6: SAPS's multiplier, and its own smoothing probability.
inline constexpr double kSapsMultiplier = 1.3;
inline constexpr double kSapsSmoothingProbability = 0.01;
// cuOpt's post-crossing objective-weight floor, by `lane % 4`, where no
// lane-specific one applies.
inline constexpr std::array<double, 4> kLaneObjectiveFloor = {2.0, 8.0, 32.0, 1.0};

// The weight policy of slot `slot`'s lane, every worker of the slot (#366):
// smoothing by `lane % 8` (`kLaneSmoothing`), SAPS on lane 6, donation on
// lanes 5, 13 and 14, the objective floor (32, 8, 16, 8 on lanes 1, 4, 5,
// 15, else `kLaneObjectiveFloor`), and, on a model whose objective is
// continuous (`continuous_objective_model`), an initial objective weight of
// 4, 8 and 16 on lanes 3, 9 and 15.  Lane 0 is vanilla FJ: the default.
constexpr FjWeightPolicy lane_weight_policy(size_t slot, bool continuous_objective) {
    const size_t lane = lane_of(slot);
    if (lane == 0) {
        return {};
    }
    FjWeightPolicy p{.smoothing = kLaneSmoothing[lane % 8], .objective_floor = true};
    if (lane == 6) {
        p.saps = kSapsMultiplier;
        p.smoothing = kSapsSmoothingProbability;
    }
    // cuOpt's `lane % 8 == 5 || lane % 8 == 6`, with lanes 6 and 7 forced off.
    p.donation = lane == 5 || lane == 13 || lane == 14;
    switch (lane) {
        case 1:
            p.floor = 32.0;
            break;
        case 4:
        case 15:
            p.floor = 8.0;
            break;
        case 5:
            p.floor = 16.0;
            break;
        default:
            p.floor = kLaneObjectiveFloor[lane % 4];
    }
    if (continuous_objective) {
        switch (lane) {
            case 3:
                p.initial_objective_weight = 4.0;
                break;
            case 9:
                p.initial_objective_weight = 8.0;
                break;
            case 15:
                p.initial_objective_weight = 16.0;
                break;
            default:
                break;
        }
    }
    return p;
}

// Whether the lanes with an initial objective weight read
// `continuous_objective_model`: 3, 9 and 15.
constexpr bool lane_reads_objective(size_t slot) {
    const size_t lane = lane_of(slot);
    return lane == 3 || lane == 9 || lane == 15;
}

// One lane's tabu and move sampling (#367; cuOpt's
// `apply_lane_diversification`), for the patched
// `FeasibilityJumpSolver::setMovePolicy`, whose `MovePolicy` documents each
// field and the reading of cuOpt's row samples as HiGHS's good-column ones.
// The default is upstream's search.  Its own type for the reason
// `FjWeightPolicy` is.
struct FjMovePolicy {
    size_t tabu_min = 0;
    size_t tabu_max = 0;
    size_t violated_samples = 0;
    size_t satisfied_samples = 0;
    size_t nnz_samples = 0;
    bool degree_balance = false;
    // cuOpt's infeasible kicks (#380), `MovePolicy::kickInterval` and on.
    size_t kick_interval = 0;
    size_t kick_vars = 0;
    bool directed_kick = false;
    // cuOpt's infeasible checkpoint restore and randomized restart (#381),
    // `MovePolicy::restoreWindow` and `restoreDegrade`; the soft restart is
    // the worker's seed's parity.
    size_t restore_window = 0;
    double restore_degrade = 1.0;
    // cuOpt's feasible-stall perturbation (#382),
    // `MovePolicy::perturbInterval`.
    size_t perturb_interval = 0;
    // cuOpt's pair lift (#398), `MovePolicy::pairLift`.
    bool pair_lift = false;
    // cuOpt's compound repair (#399), `MovePolicy::compoundRepair`.
    bool compound_repair = false;
    // cuOpt's tight-row exchange (#400), `MovePolicy::tightRowExchange`.
    bool tight_row_exchange = false;
    // cuOpt's hold of every move to `start_magnitude_limit` (#405),
    // `MovePolicy::magnitudeLimit`: `kStartMagnitudeLimit` on a persona lane,
    // 0 (none) otherwise.
    double magnitude_limit = 0.0;

    bool operator==(const FjMovePolicy&) const = default;
};

// cuOpt's restart window and degrade ratio by `lane % 8`
// (`infeasible_restart_window`, `infeasible_restart_degrade_ratio`); lane 0
// stays vanilla FJ here.
inline constexpr std::array<size_t, 8> kLaneRestoreWindow = {250, 130, 400, 250,
                                                             130, 500, 350, 250};
inline constexpr std::array<double, 8> kLaneRestoreDegrade = {1.12, 1.04, 1.20, 1.12,
                                                              1.06, 1.25, 1.15, 1.12};

// cuOpt's kick interval per lane after its overrides (lanes 0, 2, 8, 11
// and 12 set theirs; 6 and 7 are forced to 0): from {40, 80, 150, 25, 60,
// 120, 200, 90} by `lane % 8` on lanes 8 and up, halved on lanes 1 and 5,
// 0 on the other lanes below 8.  Lane 0's 15 is cuOpt's; lane 0 stays
// vanilla FJ here.
inline constexpr std::array<size_t, kLanePeriod> kLaneKickInterval = {
    15, 40, 35, 0, 0, 60, 0, 0, 25, 80, 150, 40, 20, 120, 200, 90};
// cuOpt's random kick size, `3 + lane % 3` (lane 0's 5 unused here).
inline constexpr size_t kKickVarsBase = 3;

// cuOpt's tabu tenure range per lane, by `lane % 8`, drawn half-open.
inline constexpr std::array<size_t, 8> kLaneTabuMin = {3, 1, 5, 3, 2, 6, 4, 3};
inline constexpr std::array<size_t, 8> kLaneTabuMax = {13, 7, 21, 13, 10, 25, 17, 13};

// A sample-size range, half-open, as cuOpt's `rng.uniform` draws it.
struct SampleRange {
    size_t lo;
    size_t hi;
};
// cuOpt's draws for every lane, and lanes 11 and 12's own: violated-row
// samples, satisfied-row samples, the nnz cap (lanes 11 and 12 keep the
// common one), and the feasible-stall perturbation's interval (#382).
inline constexpr SampleRange kLaneViolatedSamples = {10, 81};
inline constexpr SampleRange kLaneSatisfiedSamples = {5, 51};
inline constexpr SampleRange kLaneNnzSamples = {1000, 20001};
inline constexpr SampleRange kLanePerturbInterval = {10, 2001};
inline constexpr SampleRange kLane11ViolatedSamples = {30, 101};
inline constexpr SampleRange kLane11SatisfiedSamples = {15, 51};
inline constexpr SampleRange kLane12ViolatedSamples = {50, 121};
inline constexpr SampleRange kLane12SatisfiedSamples = {25, 71};
// cuOpt's fixed sizes on lanes 7 and 8, and on lane 9 of an extreme hub.
inline constexpr FjMovePolicy kWideSampling = {
    .violated_samples = 192, .satisfied_samples = 64, .nnz_samples = 100'000};
inline constexpr FjMovePolicy kHubSampling = {
    .violated_samples = 8, .satisfied_samples = 3, .nnz_samples = 2000};

// The move policy of slot `slot`'s lane, every worker of the slot (#367):
// the tabu tenure range by `lane % 8` (`kLaneTabuMin`, `kLaneTabuMax`); the
// sample sizes drawn from an `Rng` seeded by (`base_seed`, lane) in cuOpt's
// order (`kLane*Samples`), fixed on lanes 7 and 8 (`kWideSampling`) and on
// lane 9 of an extreme hub (`kHubSampling`); degree balance on lane 5 and on
// lane 9 of an extreme hub; and cuOpt's infeasible kicks (#380:
// `kLaneKickInterval`, `kKickVarsBase + lane % 3` columns, directed on lanes
// 2, 8, 11, 12 and lane 9 of an extreme hub).  Lane 0 is vanilla FJ, as in
// `lane_weight_policy`: the default.
FjMovePolicy lane_move_policy(size_t slot, bool extreme_hub, uint64_t base_seed);

// Whether lane 9's policy reads `extreme_hub_model`.
constexpr bool lane_reads_hub(size_t slot) {
    return lane_of(slot) == 9;
}

// cuOpt's "extreme hub": the largest column degree is above 512 and above 64
// times the mean.  One read of the row-wise column indices.
inline constexpr double kHubDegreeFloor = 512.0;
inline constexpr double kHubDegreePerMean = 64.0;
bool extreme_hub_model(const ProblemView& problem);

// cuOpt's "continuous objective model": a column of nonzero cost exists, at
// least 90% of them are continuous, and they are at least 10% of the
// columns.  One read of the costs.
bool continuous_objective_model(const ProblemView& problem);

// FJ's own start for a column with no point to take: its lower bound, else
// its upper, else 0.  `FjWorker` and the personas share it.
inline double fj_bound_start(double lower, double upper) {
    if (std::isfinite(lower)) {
        return lower;
    }
    if (std::isfinite(upper)) {
        return upper;
    }
    return 0.0;
}

// A column's FJ start from a point: `value` clamped into the bounds, or the
// bound start when `value` is not finite.  `FjWorker`, the personas and the
// GPU race (`fj_long_lived_gpu`) share it, so their starts cannot drift apart.
inline double fj_clamped_start(double lower, double upper, double value) {
    return std::isfinite(value) ? std::max(lower, std::min(upper, value))
                                : fj_bound_start(lower, upper);
}

// cuOpt's `compensated_dot2`: Ogita, Rump and Oishi's Dot2, a running sum
// and the rounding errors of each product (TwoProduct, by `fma`) and each
// sum (TwoSum) beside it.  The affine start and the substituted lane's
// lift (`fj_substitution.h`) share it.
struct Dot2 {
    double sum = 0.0;
    double err = 0.0;

    void add(double u, double v) {
        const double h = u * v;
        const double t = sum + h;
        const double z = t - sum;
        err += ((sum - (t - z)) + (h - z)) + std::fma(u, v, -h);
        sum = t;
    }
    [[nodiscard]] double value() const { return sum + err; }
};

// The unit-commitment start's steps (#402), in the order it runs them:
// the binary count, then the recognition passes, then the search.
enum class UnitCommitmentStep : uint8_t {
    kNotRun,
    kBinaries,
    kColumns,
    kGroups,
    kProducts,
    kPeriods,
    kCouplings,
    kOrder,
    kSearch,
};
// How the unit-commitment start ended at its step (#402): the step's test
// failed, its cap or the deadline stopped it, the search audited no point,
// or it kept one.
enum class UnitCommitmentOutcome : uint8_t {
    kNotRun,
    kDeclined,
    kCap,
    kDeadline,
    kNoPoint,
    kKept,
};
const char* step_name(UnitCommitmentStep step);
const char* outcome_name(UnitCommitmentOutcome outcome);
// What the unit-commitment start did, for its `[FjPersonas]` line (#402):
// the last step it reached, how it ended there, and the kept point's
// objective, the view's costs over it with no offset (`kKept` only).
struct UnitCommitmentReport {
    UnitCommitmentStep step = UnitCommitmentStep::kNotRun;
    UnitCommitmentOutcome outcome = UnitCommitmentOutcome::kNotRun;
    double objective = 0.0;
};

// A propagating lane's own column domains (#386): the model's bounds or
// tighter, and what its propagation did.  `fj::run` keeps a slot's for the
// slot's whole run, as cuOpt's lane keeps its domains, and every worker of
// the slot searches them (`with_domains`).  Lane 6 propagates, so its
// unit-commitment start reports here too (#402).
struct LaneDomains {
    std::vector<double> lower;
    std::vector<double> upper;
    int passes = 0;
    HighsInt tightened = 0;
    UnitCommitmentReport unit_commitment;
};
static_assert(lane_propagates(6) && kLanePersonas[6] == FjPersona::kUnitCommitment);

// `problem` with `domains`' column bounds, pointing at them: `domains` must
// outlive it.  Nothing else is reclassified: the one reader after
// propagation, the equality substitution (#387), classifies binaries from
// the domains itself, as cuOpt rebuilds its binary index.
ProblemView with_domains(const ProblemView& problem, const LaneDomains& domains);

// cuOpt's `apply_bound_propagation` (#386) on `domains`, which hold
// `problem`'s bounds or tighter: up to `kBoundPropRounds` passes over the
// rows, while a pass changes a bound.  Each row with a finite side takes its
// minimum and maximum activity over the domains, each a compensated sum
// (cuOpt's `compensated_dot2`) and only if every term is finite; each of its
// columns then takes the limit the rest of the row leaves it, rounded for an
// integer column (`ceil(limit - feastol)` up, `floor(limit + feastol)`
// down), committed only if it moves the bound by more than
// `kBoundPropCommitScale * feastol` and does not cross the other bound.  A
// row's activities are not refreshed as its own columns narrow, as in
// cuOpt's: a stale bound is the looser one, so the deduction is only weaker.
// Counts its passes and the columns it tightened.  Charged one unit per
// entry read; the deadline stops it, keeping what it proved, each step
// being valid on its own.
void bound_propagation(const ProblemView& problem, LaneDomains& domains, StartBudget& budget);

// Rewrite `start` (empty: the bound start) for `persona`, its steps in
// cuOpt's order, and with `network` the fixed-charge network start after
// them, ahead of the affine step; seeded with `network`, the start stays as
// it came unless the network start keeps its point.  The covering, exact-k
// and anchor-repair steps keep their result only if it leaves fewer
// violated rows than they found, as cuOpt's do, and the precedence, network
// and affine steps only if they pass their own tests; the lock-weighted,
// ambiguous-lock and ordinal-midpoint steps overwrite the start
// unconditionally, as cuOpt's do.  `seed` is the slot's (its first
// worker's), read by the ambiguous-lock, network and affine steps only.
// Every step reads the model's bounds with its integer domains capped at
// `kIntegerDomainLimit` (cuOpt's `cap_integer_domains`), and a built start
// ends clamped to `kStartMagnitudeLimit` (cuOpt's `clamp_start_magnitude`)
// unless it is feasible as below, checked or not: cuOpt reports a kept
// point before its clamp.  A kept affine point is checked for this only
// when the clamp would move it.
// With `domains` (a slot that `lane_propagates`), they are set to the
// capped bounds and, after the persona's steps, propagated
// (`bound_propagation`), the start clamped into them, and the network and
// affine steps run on them: cuOpt's `cpufj_solve` order, precedence start,
// bound propagation, network start, affine start.  A seeded persona then
// builds its start too.  Charged to `budget`; a deadline already passed
// returns `start` as it came, and `domains` at the model's bounds.  A
// kept tree fills `basis`, when given (#384).  True when the start is
// feasible as cuOpt's `feasible_found` would have it: the p-median start
// kept its point (#396), the network start kept its tree, or the affine
// start kept a point with no violated row within the domains (#387).  The
// affine point counts, at the check's cost, only with `check_feasible` (a
// slot that `lane_substitutes`, the one caller that reads it); without, it
// reports false.  Reads the view only; safe on any thread.
bool apply_persona(FjPersona persona, bool network, const ProblemView& problem,
                   const RowStructure& structure, uint32_t seed, std::vector<double>& start,
                   StartBudget& budget, LaneDomains* domains = nullptr,
                   FjNetworkBasis* basis = nullptr, bool check_feasible = false);

// The first start of lane-table slot `slot`, from `start`, the point its
// slot resolved (empty: none).  `lane_ignores_point` decides: a slot that
// keeps a point starts from it as it came, persona off; one that ignores it
// drops it; with no point left, `persona` is applied to the bound start,
// with the network start where `lane_runs_network` says, its kept tree into
// `basis` when given, and with `domains` for a slot that `lane_propagates`
// (which ignores a point).
// Rebuilds never call this (cuOpt's lanes never return to their start).
// Returns `apply_persona`'s feasibility, checked for a slot that
// `lane_substitutes`, false when it did not run.
bool apply_lane_start(size_t slot, FjPersona persona, const ProblemView& problem,
                      const RowStructure& structure, uint32_t seed, std::vector<double>& start,
                      StartBudget& budget, LaneDomains* domains = nullptr,
                      FjNetworkBasis* basis = nullptr);

// The first start of a substituted slot `slot` (#392) on `reduced`, its
// reduced model: cuOpt's `make_equality_reduced_climber` copies the lane's
// policy, so `cpufj_solve(child)` re-runs the lane's on-worker starts over
// the reduced model's own structure (`detect_structure`, one unit per
// nonzero, skipped above `kPersonaNnzLimit` as `fj::run`'s is), in its
// order: lane 8's precedence start on `start` (a point of `reduced` within
// its bounds; empty: the bound start) where `precedence_start_applies`, then
// `apply_persona` with `domains` — bound propagation, the network start on
// lanes 4 and 12 where `network_start_applies`, the affine start on lane 4
// where `affine_start_applies`, the magnitude clamp.  The portfolio's
// construction steps (exact-k, covering, ambiguous lock, completion) are not
// re-run: cuOpt builds them on the parent only, whose start `start` was
// projected from.  `seed` is the slot's.  Charged to `budget`, the slot's
// start budget.  Reads the view only; safe on any thread.
void apply_reduced_lane_start(size_t slot, const ProblemView& reduced, uint32_t seed,
                              std::vector<double>& start, StartBudget& budget,
                              LaneDomains& domains);

// The steps, exposed for the tests.  Each returns whether it kept its
// result, never one the deadline cut short.  `x` must be a full point.
bool greedy_covering_start(const ProblemView& problem, std::vector<double>& x, StartBudget& budget);
bool exact_k_start(const ProblemView& problem, std::span<const ExactKRow> rows,
                   std::vector<double>& x, StartBudget& budget);
// cuOpt's `apply_lock_weighted_start`: each column with finite, distinct
// bounds to its upper bound if raising it is locked by no more rows than
// lowering it, else to its lower; integer columns at the rounded bound.
// Unconditional.
bool lock_weighted_start(const ProblemView& problem, std::vector<double>& x, StartBudget& budget);
// cuOpt's `apply_ambiguous_lock_start`: as the lock-weighted start, but a
// column with up locks below down locks goes up, one whose locks differ by
// at most `kAmbiguousLockGap` otherwise goes up on a coin of `rng`, and any
// other goes down.  Unconditional.
bool ambiguous_lock_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                          StartBudget& budget);
// The ambiguous-lock coins of the slot seeded `seed`.
Rng ambiguous_lock_rng(uint32_t seed);
// cuOpt's `repair_difficult_anchor`: when more than
// `nrow / kAnchorRepairViolatedShare` rows are violated, each violated row,
// in row order, moved towards its side by the covering start's one-step
// moves; kept only if fewer rows are then violated.
bool anchor_repair(const ProblemView& problem, std::vector<double>& x, StartBudget& budget);
// cuOpt's `apply_lock_weighted_start`, `apply_exact_k_start`,
// `apply_greedy_covering_start` and `repair_difficult_anchor`, in order;
// whether any step kept its result.
bool structural_completion_start(const ProblemView& problem, const RowStructure& structure,
                                 std::vector<double>& x, StartBudget& budget);
// cuOpt's `apply_ordinal_midpoint_start`: each exact-k row of
// `kOrdinalMinWidth` members or more that shares no column with another and
// has exactly one member at 1 in `x` set to its middle member (entry
// `width / 2`) alone, when there are `kOrdinalMinGroups` such rows or more
// and they hold `kOrdinalCoverNum / kOrdinalCoverDen` of the binary columns
// or more.  Unconditional past that gate.
bool ordinal_midpoint_start(const ProblemView& problem, std::span<const ExactKRow> rows,
                            std::vector<double>& x, StartBudget& budget);
// Whether cuOpt's precedence start runs on a model of `structure`:
// `kPrecedenceLowerDen * lower_only_rows >= kPrecedenceLowerNum * rows`, in
// integer arithmetic as cuOpt's, on a model with rows (cuOpt's passes one
// without, where the start is a no-op).
bool precedence_start_applies(const RowStructure& structure);
// cuOpt's `apply_precedence_completion_start`, when
// `precedence_start_applies`: up to `kPrecedencePasses` passes over the
// rows; in each, every lower-only row violated by more than `feastol` with
// exactly one positive coefficient on a continuous column (the head), in
// row order, raises the head by its deficit over that coefficient, capped
// at the head's upper bound, and the activities follow it.  The best pass,
// by fewer violated rows then less total violation, is kept only if it
// beats `x` by the same test.  Passes stop at a pass that changes nothing,
// at a point with no violated row, or once the step has charged
// `kPrecedenceEffortCap`, which ends the pass in progress and keeps the
// best as cuOpt's clock does.
bool precedence_completion_start(const ProblemView& problem, const RowStructure& structure,
                                 std::vector<double>& x, StartBudget& budget);
// Whether the affine start has a row to take on a model of `structure`
// (`RowStructure::affine_rows`); cuOpt's start is a no-op without one.
bool affine_start_applies(const RowStructure& structure);
// The affine start's cap for `budget` (#371): `kAffineEffortCap`, or
// `kAffineLaneShareNum / kAffineLaneShareDen` of `budget.lane_left()`,
// whichever is less.
size_t affine_effort_cap(const StartBudget& budget);
// The affine start's exchange draws for the slot seeded `seed`.
Rng affine_rng(uint32_t seed);
// cuOpt's `apply_affine_equality_start` (#371): the first rows, up to the
// block size (`kAffineMaxRows`, `kAffineBlockEntries`), with exactly equal
// finite sides and an unfixed column, are whitened by the Cholesky factor
// of their rows' Gram matrix (unfixed columns, each row scaled to unit
// norm); every unfixed column with a nonzero whitened image is set to 0
// clamped into its bounds; then an integer-rounded coordinate descent on the
// whitened residual's squared norm, unit donor-to-receiver exchanges
// between integer columns (`rng`) when no coordinate move gains, and an
// augmented-Lagrangian multiplier step when neither does.  Each new lowest
// residual is checked on the whole model; the best, by fewer violated rows
// then less total violation, is kept only if it beats `x` by that test, and
// a point with no violated row within its domains ends the descent and is
// kept.  It ends there, at a residual below `kAffineSolvedMetric`, or at
// `affine_effort_cap`, which keeps the best as cuOpt's clock does.
bool affine_equality_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                           StartBudget& budget);
// Whether the network start can certify a model of `structure`: it needs
// a capacity row, a precedence row (`RowKind::kPrecedence`) by shape.
bool network_start_applies(const RowStructure& structure);
// The network start's cap for `budget` (#383): `kNetworkEffortCap`, or
// `budget.lane_left() / kNetworkLaneShareDen`, whichever is less.
size_t network_effort_cap(const StartBudget& budget);
// The network start's jitter for the slot seeded `seed`.
Rng network_rng(uint32_t seed);
// cuOpt's `apply_fixed_charge_network_start` (#383), which ignores `x`
// and either replaces it or leaves it.  It certifies a bijective
// fixed-charge network: every binary opens one arc, through a two-entry
// `<= 0` capacity row with one continuous flow column, and has coefficient
// 1 in every other row; every other column is fixed and in no row; every
// other row is all binaries (a group row) or a finite equality (a node,
// demand its side, some positive); each flow column leaves its `-1` node
// and enters its `+1` node, a missing end the root, and carries all demand.
// A group row with upper side 0 forbids its arcs, one with upper side 1
// points its arcs into one node, which an equality one requires a parent
// for.  Shortest paths, arcs weighed by jittered cost (`rng`), then grow a
// tree from the sources (else the root) to every node with positive demand
// or a required parent; nodes are reparented to cut the tree's cost; and
// the tree's flow, each tree arc open, is kept only within the domains with
// no row violated and an objective below `beat - kStartCommitGain` (`beat`
// the objective of a point a start before it kept).  It stops at
// `network_effort_cap` or the deadline.  A
// kept tree fills `basis`, when given (#384): every arc; the parent arcs in
// the tree; each node's arcs, inert and forbidden ones left out; and as
// closed arcs, the non-tree ones of those with both ends in one tree
// component, in arc order.
bool fixed_charge_network_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                                StartBudget& budget, FjNetworkBasis* basis = nullptr,
                                double beat = std::numeric_limits<double>::infinity());
// The p-median start's cap for `budget` (#396): `kPmedianEffortCap`, or
// `budget.lane_left() / kPmedianLaneShareDen`, whichever is less.
size_t pmedian_effort_cap(const StartBudget& budget);
// The p-median start's restarts for the slot seeded `seed`.
Rng pmedian_rng(uint32_t seed);
// cuOpt's `apply_pmedian_start` (#396), which ignores `x` and either
// replaces it or leaves it.  It recognises, counting binaries on the view's
// bounds, a p-median model in one of two forms:
// - epigraph: every column binary but one continuous hub of positive cost;
//   `sum x = 1` per client, one `sum y = K` over the facilities, `x - y <= 0`
//   per assignment, `d x - c h <= 0` bounding the hub, each client's costs
//   one weight times its distances;
// - chain: one equality `sum y = W - K` closing facilities, and every other
//   row `a + b - z <= 1`, each client's facilities a chain of continuous
//   columns.
// It then runs random restarts (`rng`), each a best-swap descent over the
// `K`-subsets of open facilities, until `pmedian_effort_cap`, and keeps the
// best set's point only within the domains, with no row violated, and with
// an objective below `beat - kStartCommitGain`.  The deadline keeps nothing.
bool pmedian_start(const ProblemView& problem, Rng& rng, std::vector<double>& x,
                   StartBudget& budget, double beat = std::numeric_limits<double>::infinity());
// The columns integer with bounds exactly [0, 1] in the view, charged one
// pass over the columns: cuOpt's binary count, which it takes on its
// climber's domains (the p-median and unit-commitment starts).
HighsInt count_binaries(const ProblemView& problem, StartBudget& budget);
// The unit-commitment start's cap for `budget` (#397):
// `kUnitCommitmentEffortCap`, or `kUnitCommitmentLaneShareNum /
// kUnitCommitmentLaneShareDen` of `budget.lane_left()`, whichever is less.
size_t unit_commitment_effort_cap(const StartBudget& budget);
// cuOpt's `apply_unit_commitment_start` (#397), which ignores `x` and
// either replaces it or leaves it.  With at least `kUnitCommitmentMinGroups`
// binaries, not every column binary, it recognises a unit-commitment model
// from the matrix: mode groups (`-u + sum m = 0`, all binary, at least
// `kUnitCommitmentMinGroups` of them), production columns bounded by one
// commitment from both sides (`-p + a m <= 0` and `>= 0`), exactly
// `kUnitCommitmentHorizon` balance rows summing production at +1, a reserve
// row per period, startup/shutdown pairs, and a duration row of at least
// three commitments.  It then sweeps the committed capacity by merit order
// and flips units, dispatching each period in merit order, and keeps the
// lowest-objective point that passes a full audit, within the domains with
// no row violated.  Reaching `unit_commitment_effort_cap` in the search
// keeps the best found; in the recognition, or at the deadline, nothing.
// A non-null `report` gets the step it ended at and how (#402); a step
// that stops on the cap or the deadline reports that, not a decline.
bool unit_commitment_start(const ProblemView& problem, std::vector<double>& x, StartBudget& budget,
                           UnitCommitmentReport* report = nullptr);
// cuOpt's `check_variable_feasibility`: every column of `x` within its
// bounds and every integer column integral, to `feastol`.
bool within_domains(const ProblemView& problem, const std::vector<double>& x, StartBudget& budget);
// cuOpt's `try_commit_start` objective test: whether `x`'s objective is
// below `beat` by more than `kStartCommitGain`, charged one pass over the
// columns; always true, and free, for an infinite `beat` (nothing kept yet).
bool beats(const ProblemView& problem, const std::vector<double>& x, double beat,
           StartBudget& budget);

// cuOpt's LP start (#217): `cpu/setup/lp.cpp` `apply_lp_rounded_start`,
// whose pump (`cpu/search/fp.cpp` `run_cpu_feasibility_pump`) runs only
// projection 0 at cuOpt's default `lp_pump_projections = 1`.  Each column of
// `lp_x` is clamped into its bounds, and an integer column is then rounded up
// with probability equal to its fractional part, else down.  Returns false,
// with `out` unspecified, when a value is not finite or an integer column has
// no integral value within its bounds: cuOpt then drops the LP start.  `lp_x`
// holds at least `problem.ncol` values.  Reads the view only; safe on any
// thread.  Not gated here: the caller applies `kPersonaNnzLimit`, which is
// also cuOpt's `lp_start_nnz_limit`.
bool lp_rounded_start(const ProblemView& problem, std::span<const double> lp_x, Rng& rng,
                      std::vector<double>& out);

// Rows of `problem` violated at `x` by more than `feastol`, charged to
// `budget`; a partial count once it has expired.
HighsInt count_violated_rows(const ProblemView& problem, const std::vector<double>& x,
                             StartBudget& budget);
