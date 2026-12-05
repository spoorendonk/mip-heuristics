#pragma once

// The grid climber (#315): feasibility-jump climbers that each use the
// whole GPU, scoring every admissible candidate move of a step in parallel
// and taking the best, after NVIDIA cuOpt's GPU FJ (technique only, no code
// copied).  This header is the climber's interface with the race that
// drives it (#311, #340).  The design note on #315 has the step's kernels,
// the device memory formula, the effort unit and the threshold the climber
// is measured against.  It names no CUDA type, and every
// call that takes an `error` reports a CUDA failure through it and returns
// false (or null); the others make no CUDA call that can fail
// (`request_stop` writes mapped host memory, `set_target_objective` a host
// value the next `launch` sends).
//
// **Partly built (#318's parts, #393-#395, #320, #416).**  Feasibility mode,
// and the objective mode's score and weights (`Options::objective`, off by
// default) and its lift and breakthrough moves (`Options::objective_moves`,
// #417, off by default), which also turns on a local minimum's objective
// escapes (#418).  `seed`
// builds a climber's state (LHS, violated set, every candidate); a step
// selects, applies, refreshes the related columns, handles a local minimum
// (weight bumps, smoothing, escape move), with cuOpt's tabu when
// `Options::tabu` (#403), and every
// `lhs_refresh_period`-th one recomputes the LHS; the refresh can be
// load-balanced (#322, `Options::load_balance`).  `launch` replays a CUDA
// graph of `steps_per_replay` steps and `poll` tracks it; `run` takes the
// same steps blocking, for tests.  A climber finishes at its first
// feasible point (feasibility mode) or past `minima_for_exit` minima; `read_best` and `stats`
// read the result, `read_state` the state, for tests, and the weights
// export and import.
//
// What the race provides (#311, #340):
//   - **The fit, decided first.**  `device_bytes` before the model's upload,
//     so a model that cannot fit is never uploaded.
//   - **One owning host thread.**  Every call but `request_stop` comes from
//     the thread that called `create`, which also destroys the climber.
//     The climber starts no thread of its own.  The race relays its owner's
//     stop to `request_stop` from the owning thread, so a stop lands within
//     one poll interval plus the bound `request_stop` states.
//   - **The model's lifetime.**  `GridModel` (#318) is built from one
//     presolved model's `ProblemView` and outlives every climber on it.
//     The climber reads no `ProblemView` and no `mipdata`.  A restart
//     changes the presolved model, so the race destroys the climber, then
//     the model, once the owner has joined it at the top of
//     `performRestart`, and builds both again from the new view when the
//     slots resume (`long_lived_owner.h`).
//   - **Start points.**  `seed` takes `ncol` finite values within the
//     model's bounds, integer columns integral: the race's `RestartSource`
//     over the epoch's pool, through `take_restart`.
//   - **A queue for improvements.**  A climber keeps its best feasible
//     point on the device.  The race reads it (`read_best`) when
//     `stats().improvements` has grown and offers it through the epoch's
//     sink, as FJ, in a slot past the CPU workers'.
//   - **The incumbent objective.**  `set_target_objective` whenever the
//     pool's best improves, from B&B or from any heuristic, and again on
//     the climber built after a restart, in the new presolved model's
//     objective space.
//   - **Polling with sleeps.**  The race sleeps between `poll`s and sizes a
//     launch to a few replays; neither `poll` nor `stats` synchronizes.
//     `read_best` copies the point and synchronizes the climber's stream,
//     so the race calls it only when `improvements` has grown.

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gpu_fj {

// The grid climber's device model (`grid_model.h`, #389): one constraint
// per row with its `[lo, hi]`, CSR and CSC, row bounds and coefficient
// reciprocals per column-wise cell, the binary and integer masks, and the
// related-variable table when it fits and its build's work is at most
// the build's cap (`kGridRelatedMaxWork` by default).
class GridModel;

// The climber's random draws are counter-based: a step's draw is a pure
// function of (seed, climber, step, which draw), so it does not depend on
// the order the device runs anything in (the design note on #315, section
// 8), and a host test replays it.  Each is a splitmix64 mix of the key.
// constexpr host code, which the device calls through
// `--expt-relaxed-constexpr`.
enum class GridDraw : std::uint64_t {
    kOffset,       // the rank a selection's scan of the admissible columns starts at
    kNoMove,       // a small admissible set's chance of no move
    kRandomPick,   // the chance of a random admissible candidate
    kRandomIndex,  // which one
    kSmooth,       // whether a local minimum smooths the weights or bumps them
    kEscapeRow,    // which violated row, in row order, a local minimum escapes by
    kTabuTenure,   // the tenure of the step's move (`GridTabuRule::tenure`)
    kSatRow,       // a satisfied-row escape's sample, cell `p`'s `grid_mix(draw ^ p)`
};

[[nodiscard]] constexpr std::uint64_t grid_mix(std::uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

[[nodiscard]] constexpr std::uint64_t grid_draw(std::uint64_t seed, std::int32_t climber,
                                                std::uint64_t step, GridDraw draw) {
    std::uint64_t h = grid_mix(seed);
    h = grid_mix(h ^ static_cast<std::uint32_t>(climber));
    h = grid_mix(h ^ step);
    return grid_mix(h ^ static_cast<std::uint64_t>(draw));
}

// A draw as a double in [0, 1), from its top 53 bits.
[[nodiscard]] constexpr double grid_uniform(std::uint64_t h) {
    constexpr double kUnit = 1.0 / static_cast<double>(std::uint64_t{1} << 53U);
    return static_cast<double>(h >> 11U) * kUnit;
}

// A draw as an index in [0, n), n > 0, from its top 32 bits.
[[nodiscard]] constexpr std::int32_t grid_below(std::uint64_t h, std::int32_t n) {
    return static_cast<std::int32_t>(((h >> 32U) * static_cast<std::uint32_t>(n)) >> 32U);
}

// The climber's move memory (#403), after cuOpt's direction tabu, its
// small-move tabu and its weak tabu at a local minimum (the design note on
// #315, section 6).  Steps count from the climber's `seed`, the step a move
// is applied in its stamp.  Per column, the steps it last moved up and down
// (`kGridNever` for never); per climber, the step of its last small move, -1
// after a `seed`: cuOpt stamps the iteration (from 0) after the move's and
// seeds its stamp at 0, so small moves are filtered for the first
// `small_tenure` steps after a `seed` too, a reading kept.  cuOpt keeps four
// `int32` stamps a column, two of them `last + tenure`; these are its two
// last-move stamps, 64-bit, the tenure drawn again from the stamp's step: the
// design note's 16 bytes a column, and no stamp wraps on a long run.
inline constexpr std::int64_t kGridNever = std::numeric_limits<std::int64_t>::min() / 2;

// Which part of the memory a move must pass.  Under `kStrong` a column that
// moved up is not moved down for its move's tenure after it, nor the reverse:
// a candidate's admission (cuOpt's `admits_move`).  Under `kWeak` only the
// move of the step before is not reversed: a local minimum's escape.  Under
// `kScan` a small move (`|delta|` below `small_threshold` of the column's
// range) is not taken within `small_tenure` steps after the climber's last
// small move: the selection's scan, over candidates already admitted.
enum class GridTabu : std::uint8_t { kStrong, kWeak, kScan };

struct GridTabuStamps {
    std::int64_t up = kGridNever;
    std::int64_t down = kGridNever;
    std::int64_t small = -1;
};

// One rule, `admits`, for every move the climber weighs: the device's
// count, scan and escape call it, and a host test replays it.
struct GridTabuRule {
    std::int32_t tenure_min = 3;
    std::int32_t tenure_max = 13;
    double small_threshold = 1e-6;
    std::int32_t small_tenure = 4;

    // The tenure of climber `climber`'s move at step `at`, in
    // `[tenure_min, tenure_max)` (cuOpt's `min + rng % (max - min)`), or
    // `tenure_min` when the two are equal, where cuOpt's modulo is undefined.
    [[nodiscard]] constexpr std::int64_t tenure(std::uint64_t seed, std::int32_t climber,
                                                std::int64_t at) const {
        if (tenure_max <= tenure_min) {
            return tenure_min;
        }
        return tenure_min + grid_below(grid_draw(seed, climber, static_cast<std::uint64_t>(at),
                                                 GridDraw::kTabuTenure),
                                       tenure_max - tenure_min);
    }

    // Whether a move of `delta` is small on a column of bounds `[lower,
    // upper]`.  cuOpt divides by the range cast to `int`: truncated here, a
    // range below 1 taken as 1, and an infinite range never small (the
    // design note's reading).  Below 1 departs from cuOpt's code, whose
    // `int` range is then 0 and its quotient infinite: never small there.
    [[nodiscard]] constexpr bool small(double delta, double lower, double upper) const {
        const double range = upper - lower;
        if (!(range < std::numeric_limits<double>::infinity())) {
            return false;
        }
        constexpr double kWhole = 4611686018427387904.0;  // 2^62: past it, already whole
        double whole =
            range < kWhole ? static_cast<double>(static_cast<std::int64_t>(range)) : range;
        whole = whole < 1.0 ? 1.0 : whole;
        return (delta < 0.0 ? -delta : delta) / whole < small_threshold;
    }

    // Whether climber `climber` (its draws keyed by `seed`) may move a column
    // with memory `stamps` by `delta` at step `step`, under `how`.  A zero
    // `delta` reverses nothing.
    [[nodiscard]] constexpr bool admits(GridTabu how, std::uint64_t seed, std::int32_t climber,
                                        std::int64_t step, double delta, double lower, double upper,
                                        const GridTabuStamps& stamps) const {
        if (how == GridTabu::kScan) {
            return step - stamps.small > small_tenure || !small(delta, lower, upper);
        }
        if (delta == 0.0) {
            return true;
        }
        // A move down reverses the last move up, and the reverse.
        const std::int64_t last = delta < 0.0 ? stamps.up : stamps.down;
        if (how == GridTabu::kWeak) {
            return step != last + 1;
        }
        // Past the longest tenure no draw is needed (`kGridNever` included).
        return step - last > tenure_max || step - last > tenure(seed, climber, last);
    }
};

// The longest column, in nonzeros, from which `Options::load_balance` takes
// the load-balanced refresh (#322).  On the RTX 5070 Ti it lost 8% at a
// longest column of 1114 (atlanta-ip) and gained 1.5x at 12288
// (chromaticindex1024-7); this sits between them, the range untested.
inline constexpr std::int32_t kGridLoadBalanceMinDegree = 4096;

class GridClimber {
public:
    // The climber's settings.  The defaults are cuOpt's code defaults
    // (v26.08), named in the design note on #315.
    struct Options {
        // `C`, the climbers that share the model and step together.  1 is
        // cuOpt's design; more is #327's many-climber mode.
        std::int32_t climbers = 1;
        // `S`, the steps one CUDA graph replay takes.  A stop is seen at
        // the next step; the rest of its replay are halted steps, whose
        // kernels return at once but, the periodic recompute's aside, are
        // still launched, while the replay queued behind it launches none
        // (`request_stop`), so S sizes a stop's latency.
        std::int32_t steps_per_replay = 50;
        // Steps between two full LHS recomputations, which also rebuild
        // the violated set and clear the incremental drift.
        std::int32_t lhs_refresh_period = 500;
        // The most admissible candidates one selection scans, from a
        // random offset.
        std::int32_t max_scanned_candidates = 200000;
        // The chance a selection takes a uniformly random admissible
        // candidate instead of the best.
        double random_pick_probability = 0.04;
        // With fewer than `no_move_below` admissible candidates, the chance
        // a step takes no move, drawn before the random pick.
        double no_move_probability = 0.02;
        std::int32_t no_move_below = 20;
        // Whether the climber keeps its move memory (#403, `GridTabuRule`):
        // a candidate is admitted under the direction tabu, the scan filters
        // small moves, and a local minimum's escape takes the weak tabu.
        // Off, admission is the score alone and the escape forbids only
        // reversing the last applied move, whenever it was.  Off until a
        // measurement turns it on.
        bool tabu = false;
        // A move's tabu tenure is drawn from `[min, max)` steps, `min` when
        // they are equal; `create` refuses `min < 0` or `max < min`.
        std::int32_t tabu_tenure_min = 3;
        std::int32_t tabu_tenure_max = 13;
        // A move of less than this fraction of the column's range is a
        // small move, and small moves are filtered for the next
        // `small_move_tabu_tenure` steps.
        double small_move_tabu_threshold = 1e-6;
        std::int32_t small_move_tabu_tenure = 4;
        [[nodiscard]] constexpr GridTabuRule tabu_rule() const {
            return {tabu_tenure_min, tabu_tenure_max, small_move_tabu_threshold,
                    small_move_tabu_tenure};
        }
        // The chance a local minimum smooths the weights instead of
        // bumping them.
        double weight_smoothing_probability = 0.0003;
        // Every row's left and right weight after a reset.
        std::int32_t initial_weight = 10;
        // A climber is finished once it passes this many local minima
        // without improving its best; the race then seeds it again.
        std::int64_t minima_for_exit = 7000;
        // Whether the objective enters the score (#416): the objective
        // weight, raised at a local minimum with no row violated and lowered
        // by a smoothing at a point not below the target, scores each move by
        // its objective change and by whether it takes the point below the
        // target; a feasible point does not finish the climber.  Off is cuOpt's
        // `feasibility_run`, the feasibility-only switch: the objective
        // weight held at 0, the climber finished at its first feasible
        // point.  Off by default, unlike cuOpt, until a measurement turns it
        // on.
        bool objective = false;
        // Whether the objective mode weighs its lift and breakthrough moves
        // (#417, Local-MIP's, after cuOpt): each step, while no row is
        // violated, every objective column's lift move, to the improving end
        // of the interval in which every row stays satisfied; while the
        // point is worse than the target, every non-binary objective column's
        // breakthrough move, the step that takes the objective to the target.
        // A column whose candidate the count admits on the tabu but not
        // on its score takes its lift move, else its breakthrough move, in
        // its candidate's place when that move's base is positive.  A local
        // minimum then escapes in cuOpt's order (#418): the violated row's
        // MTM; above a finite target, the best breakthrough move under the
        // strong tabu when strictly better; with neither, the best
        // satisfied-row MTM of an objective column, with a positive base.
        // Needs `objective`; `create` refuses it without.  Off until a measurement
        // turns it on.
        bool objective_moves = false;
        // Whether candidates are refreshed load-balanced (#322): each
        // candidate's column cut into 32-cell slices, a warp's work item
        // each, the flips and the MTM values scored on two streams, rather
        // than a block per column.  The same steps bit for bit, so only
        // speed tells them apart.  Taken only on a model whose longest
        // column has at least `load_balance_min_degree` nonzeros
        // (`GridModel::max_degree`), below which the block per column is
        // faster (#322's measurement).  Off until a race turns it on.
        bool load_balance = false;
        std::int32_t load_balance_min_degree = kGridLoadBalanceMinDegree;
    };

    // The device bytes a model of `ncol` columns, `nrow` rows and `nnz`
    // nonzeros needs, with `options.climbers` climbers on it, the
    // related-variable table left out: the design note's formula on #315,
    // about 92 bytes per nonzero at one climber: the model 48.5 z + 20 m +
    // 62 n (the objective columns' list, 4 n at most, past the note's 58 n),
    // each climber 28 z + 33 m + 141 n, which holds the load-balanced
    // refresh's arrays (36 n) and the lift and breakthrough moves' (40 n)
    // whether or not they are allocated, and the refresh bitmap (n / 8; the
    // note's 140 n left it to slack the moves now take); the admissible
    // bitmap (n / 8) is within the 4 n the note gives its list.  Host arithmetic, inline so
    // it is tested in every tree; #318 keeps it in step with the arrays it
    // allocates.  A negative size, fewer than one climber, or a total past
    // 64 bits needs more than any device has (the max), so no fit check
    // passes it.  The table is capped by what the free memory leaves past
    // this and a margin.
    [[nodiscard]] static std::uint64_t device_bytes(std::int64_t ncol, std::int64_t nrow,
                                                    std::int64_t nnz, const Options& options) {
        constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
        // Past 2^40 a size's terms below could wrap; no device holds it.
        constexpr std::int64_t kMaxSize = std::int64_t{1} << 40U;
        if (ncol < 0 || nrow < 0 || nnz < 0 || options.climbers < 1 || ncol > kMaxSize ||
            nrow > kMaxSize || nnz > kMaxSize) {
            return kMax;
        }
        const auto n = static_cast<std::uint64_t>(ncol);
        const auto m = static_cast<std::uint64_t>(nrow);
        const auto z = static_cast<std::uint64_t>(nnz);
        const auto c = static_cast<std::uint64_t>(options.climbers);
        const std::uint64_t model = (((97 * z) + 1) / 2) + (20 * m) + (62 * n);
        const std::uint64_t climber = (28 * z) + (33 * m) + (141 * n);
        if (climber != 0 && c > (kMax - model) / climber) {
            return kMax;
        }
        return model + (c * climber);
    }

    // `options.climbers` climbers on `model`, which must outlive them.
    // The device memory they need is checked against the free memory
    // first, and a climber that does not fit is refused: null, with `error`
    // set.  Every climber needs a `seed` before the first `launch`.
    static std::unique_ptr<GridClimber> create(const GridModel& model, const Options& options,
                                               std::string& error);
    ~GridClimber();
    GridClimber(const GridClimber&) = delete;
    GridClimber& operator=(const GridClimber&) = delete;
    GridClimber(GridClimber&&) = delete;
    GridClimber& operator=(GridClimber&&) = delete;

    [[nodiscard]] std::int32_t count() const;

    // Climber `climber` starts again from `point` with its random stream
    // seeded by `seed`: its LHS, violated set, candidates, tabu and best
    // point are rebuilt and its `stats` restart, the copy `stats` reads
    // included (as `Stats` says per field), so the race sees it unfinished
    // at once.  With `keep_weights` its
    // row and objective weights stay as the last run left them (#320);
    // without, every weight is `initial_weight` and the objective weight
    // 0.  Not while a launch runs.
    [[nodiscard]] bool seed(std::int32_t climber, std::span<const double> point, std::uint64_t seed,
                            bool keep_weights, std::string& error);

    // The best objective known anywhere, in the model's space (no offset).
    // Each climber's own target becomes `min(target, objective − 1e-4)`, so
    // its scoring, breakthrough moves and smoothing read one quantity and
    // `Stats::improvements` counts points that beat everything known.
    // Beyond cuOpt, whose FJ aims only below its own best minus 1e-4.
    // +inf means none.  Every climber takes it at the next `launch` (no
    // candidate's stored score reads it); a launch in flight keeps the one it
    // started with.
    void set_target_objective(double objective);

    // Starts every climber on up to `max_steps` more steps and returns at
    // once, the device working on: whole replays of `steps_per_replay`, at
    // most two on the stream at once and the rest enqueued by `poll`; a
    // budget reached mid-replay turns the rest into no-ops, so a climber
    // takes exactly `max_steps` steps unless it finishes or a stop comes
    // first.  The first launch captures the graph.  Each replay is followed
    // by the copy of every climber's `Stats` into pinned host memory ahead
    // of the event `poll` queries, so `stats` after kDone does no sync.  A
    // finished climber takes no step.  A launch of 0 steps, after a
    // `request_stop`, or with every climber finished succeeds as a no-op.
    // False, with `error` set, when a launch is already running, a climber
    // has had no `seed`, or on a CUDA failure, which leaves every climber
    // needing a new `seed`, except a failed graph capture, which runs
    // nothing and leaves them as they were.  The capture fails if another
    // thread syncs the device meanwhile, as a GPU PDLP solve does every
    // iteration (and fails itself): a caller sharing the device keeps such
    // work off it until `captured`.
    [[nodiscard]] bool launch(std::uint64_t max_steps, std::string& error);

    // Whether a launch has captured the graph, so no later launch captures.
    [[nodiscard]] bool captured() const;

    // For tests: every climber takes `steps` steps, and the call returns
    // once they are done; a finished climber takes none.  Each
    // `lhs_refresh_period`-th step of a climber since its `seed` is followed
    // by its full LHS recompute, unless the climber is finished by then.  It takes
    // `set_target_objective`'s value as `launch` would.  False, with `error` set, when a climber
    // has had no `seed`, or on a CUDA failure, which leaves every climber needing a new `seed`.
    [[nodiscard]] bool run(std::uint64_t steps, std::string& error);

    enum class Poll : std::uint8_t {
        kRunning,  // the launch is still on the device
        kDone,     // its steps are taken, a stop was seen, or every
                   // climber finished; the climber is idle
        kFailed,   // a CUDA failure, in `error`: reported once, every
                   // climber needs a new `seed`, and later polls say kDone
    };
    // Whether the last launch has ended.  Never blocks: it queries the
    // replays' events and enqueues the launch's next replays while it
    // runs on.  kDone also when no launch was made.
    [[nodiscard]] Poll poll(std::string& error);

    // Any thread, any time before the destructor starts, and more than
    // once.  A launch in flight takes at most about one more step: each
    // step's first kernel reads the flag from mapped host memory, which a
    // write reaches after the bus's latency, and halts the launch.  The
    // rest of that replay are halted steps, whose kernels return at once;
    // the replay queued behind it launches none of its steps, no later
    // replay is enqueued, and `poll` reports kDone once they are done,
    // within about one replay's time.  Every later launch is a no-op,
    // for the rest of this climber's life (the race builds a new one after a restart); `run`
    // ignores it.
    void request_stop();

    // Climber `climber`'s best feasible point since its `seed`, `ncol`
    // values; empty while there is none.  Copied off the device only here.
    // Not while a launch runs.
    [[nodiscard]] bool read_best(std::int32_t climber, std::vector<double>& x,
                                 std::string& error) const;

    struct Stats {
        // Steps taken since the `seed`: moves applied and local minima
        // handled alike.
        std::uint64_t steps = 0;
        // Upstream-equivalent effort since the `seed`, the seed's own
        // charge included: the cells HiGHS's FJ would charge its
        // `totalEffort` for the same steps (#317's unit, the design note on
        // #315).
        std::uint64_t effort = 0;
        std::uint64_t minima = 0;
        std::uint64_t minima_since_improvement = 0;
        // Feasible points since the `seed` that beat the climber's target
        // (its own best and `set_target_objective`'s, minus 1e-4): each
        // replaces the best point `read_best` copies, so a growth always
        // means a point worth offering.  0 after a `seed`.
        std::uint64_t improvements = 0;
        // The best point's objective, +inf while there is none (so after a
        // `seed`).
        double best_objective = std::numeric_limits<double>::infinity();
        // Rows the current point violates; after a `seed`, the seed point's.
        std::int64_t violated_rows = 0;
        // The fewest rows any point since the `seed` violated, the seed
        // point included: an infeasible run's quality (#325).  The max
        // before the first `seed`, so it never reads as feasible.
        std::int64_t min_violated_rows = std::numeric_limits<std::int64_t>::max();
        // At its first feasible point (feasibility mode only), whether or not
        // that point was an improvement, or past `minima_for_exit` minima
        // without one: every later step skips it, the periodic LHS
        // recompute included, until its next `seed`.  False after a `seed`.
        bool finished = false;
    };
    // Climber `climber`'s counters, as of the end of the last launch, or as
    // its last `seed` set them if that came later: `steps`, the minima and
    // `improvements` 0, `effort` the seed's charge, the rest as each field
    // says.  Not while a launch runs.
    [[nodiscard]] bool stats(std::int32_t climber, Stats& out, std::string& error) const;

    // A climber's weights: each row's left (lower side) and right (upper
    // side) weight, integers, and the objective weight.  The export seeds
    // CPU FJ lanes (#312) with cuOpt's defaults: each row's larger weight on
    // both of its sides.
    struct Weights {
        std::vector<std::int32_t> left;
        std::vector<std::int32_t> right;
        std::int32_t objective = 0;
    };
    // Not while a launch runs.  `export_weights` takes a climber seeded or
    // imported into, and gives its objective weight (0 in feasibility mode).
    // `import_weights` takes one entry per model row in each vector, the
    // values at least 0, and an objective weight at least 0, which must be
    // 0 in feasibility mode; it
    // rescores a seeded climber's candidates, and a later `seed` with
    // `keep_weights` keeps what it set.
    [[nodiscard]] bool export_weights(std::int32_t climber, Weights& out, std::string& error) const;
    [[nodiscard]] bool import_weights(std::int32_t climber, const Weights& in, std::string& error);

    // For tests: climber `climber`'s device state, copied back.  Per column
    // the point, the best candidate's value (`cand_value`, `x` without one) and
    // score (`kNoMove` in both parts without one), and whether it waits for
    // a refresh; per row the LHS (`lhs - lhs_comp` is the compensated sum),
    // the weights, and the violated set as its list, each row's position
    // in it (-1 when satisfied) and its bit; the last step's moved column
    // (a local minimum's escape move's; -1 for no move, for a finished
    // climber's step, and after a `seed`); the move memory, kept whether or
    // not `Options::tabu` reads it: per column the steps it last moved up
    // and down, and the climber's last small move (`GridTabuStamps`); the
    // objective as the climber keeps it (`objective`), the objective
    // weight, and the target the next step weighs moves against (the best
    // known minus 1e-4).  A candidate's score holds the objective's base
    // share but not its bonus for crossing the target, which the scan and
    // the escape add from the objective as it then is.  With
    // `Options::objective_moves`, per column the lift move's value and base
    // and the breakthrough move's value, base and bonus, as the last step that
    // weighed them wrote them (zero before any): the value `x` and the base
    // `kNoMove` for no move, a column without an objective cost never written
    // (empty without the option).  Not while a launch runs.
    struct State {
        static constexpr std::int64_t kNoMove = std::numeric_limits<std::int64_t>::min();
        std::int32_t last_move = -1;
        double objective = 0.0;
        std::int32_t objective_weight = 0;
        double target = std::numeric_limits<double>::infinity();
        std::vector<std::int64_t> tabu_up, tabu_down;
        std::int64_t last_small = -1;
        std::vector<double> x, cand_value;
        std::vector<std::int64_t> cand_base, cand_bonus;
        std::vector<double> lift_value, break_value;
        std::vector<std::int64_t> lift_base, break_base, break_bonus;
        std::vector<std::uint8_t> refresh;
        std::vector<double> lhs, lhs_comp;
        std::vector<std::int32_t> weight_left, weight_right;
        std::vector<std::int32_t> violated, violated_pos;
        std::vector<std::uint8_t> violated_bit;
        // The last step's local-minimum escapes (#418), stale unless it was
        // at one: escapes 1-3's best scores (the violated row's MTM, the
        // breakthrough, the satisfied-row MTM; `kNoMove` for none or not
        // run), and which gave the move (1-3, 0 for none).
        std::array<std::int64_t, 3> escape_base{kNoMove, kNoMove, kNoMove};
        std::array<std::int64_t, 3> escape_bonus{kNoMove, kNoMove, kNoMove};
        std::int32_t escape_taken = 0;
    };
    [[nodiscard]] bool read_state(std::int32_t climber, State& out, std::string& error) const;

private:
    struct Impl;
    explicit GridClimber(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpu_fj
