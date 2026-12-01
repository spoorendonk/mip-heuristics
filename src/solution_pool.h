#pragma once

#include "parallel/HighsSpinMutex.h"
#include "rng.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

inline constexpr int kPoolCapacity = 10;

// Diversity-aware insertion constants.
// Accept a solution within this fraction of best objective if it adds diversity.
inline constexpr double kDiversityObjTolerance = 0.10;
// Minimum Hamming distance (as fraction of integer vars) to qualify as diverse.
inline constexpr double kDiversityMinHammingFrac = 0.05;

// The diversity radius (#313): cuOpt's start value and `population_size`, and
// an update rule of our own, since cuOpt's is called from nowhere.  The radius
// widens by `kRadiusStep` once an admission leaves more than `kRadiusWidenFill`
// of the capacity, if enough members survive it, and narrows by the same when
// evictions leave fewer: max(`kRadiusKeepMin`, capacity / 4) of them.
inline constexpr int kRadiusPoolCapacity = 32;
inline constexpr int kRadiusStep = 2;
inline constexpr double kRadiusWidenFill = 0.75;
inline constexpr int kRadiusKeepMin = 4;

// `mip_heuristic_pool_radius`: no radius, cuOpt's start value throughout (what
// cuOpt runs), or the adapted one.
enum class RadiusMode : std::uint8_t { kOff = 0, kFixed = 1, kAdaptive = 2 };

// Relative margin an offer must clear to count as having moved the pool's
// best objective, with an absolute floor of the same size (issue #116).
//
// Deliberately not a re-use of `kDiversityObjTolerance`: that one is an
// *admission* band — how far below best a structurally different solution
// may sit and still be worth keeping — so reading it as an improvement
// test would call a 9%-worse solution an improvement.  This is the margin
// `bench/analyze_presolve_probe.py`'s `improving_offers` reconstructs an
// improvement trajectory with, copied on purpose: the shipped patience
// defaults are p95 inter-improvement gaps measured under that definition,
// and a gate resetting on a different one is not the gate they calibrate.
inline constexpr double kImprovementObjMargin = 1e-9;

// Whether `obj` is better than `than` by more than `kImprovementObjMargin`,
// relative with an absolute floor of the same size.  Every finite `obj`
// clears a `than` of +inf.
[[nodiscard]] bool clears_margin(double obj, double than);

// Thread-safe solution pool. Keeps top-K solutions sorted by objective.
//
// Each entry's solution is held through a `shared_ptr` to an immutable
// vector, so the pool lock covers decisions and pointer moves only: every
// O(ncol) copy, crossover and Hamming scan runs outside it, on pointers taken
// under it (#180).  A caller sharing one pool across many threads otherwise
// pays every copy as lock wait on every operation.
// Supports restart strategies: guided crossover, neighborhood crossover,
// and biased copy.  When an integer mask is set, insertion is
// diversity-aware: an offer whose integer part matches an entry's can only
// replace that entry (#204), and solutions that don't improve the worst
// objective can still enter the pool if they are structurally different
// from existing entries (measured by Hamming distance on integer variables).
class SolutionPool {
public:
    struct Snapshot {
        bool has_solution;
        double best_objective;
    };

    using SolutionPtr = std::shared_ptr<const std::vector<double>>;

    struct Entry {
        double objective;
        std::vector<double> solution;
        // Per-entry provenance tag (one of the kSolutionSource* constants
        // from HiGHS's HighsMipSolverData.h).  Carried so the shared pool
        // can attribute each solution to the heuristic that produced it,
        // rather than falling back on the generic kSolutionSourceHeuristic
        // tag.
        int source;
    };

    // One entry, by pointer.  The vector is never written once inserted, so
    // a reference stays valid, and unchanged, after the pool evicts it.
    struct EntryRef {
        double objective;
        int source;
        SolutionPtr solution;
        // The pool's own index of the entry, for its distances and hash.
        int slot = -1;
    };

    // How spread out the members are (`diversity`).
    struct Diversity {
        int capacity = 0;
        RadiusMode mode = RadiusMode::kOff;
        int members = 0;
        int num_integers = 0;
        // The similarity radius, 0 without one: two points are similar when
        // they differ in fewer integer columns.  Then how often it widened
        // and narrowed.
        int radius = 0;
        int widened = 0;
        int narrowed = 0;
        // Over all pairs, in integer columns; 0 below two members.
        double mean_distance = 0.0;
    };

    // Lower objectives are better: every objective offered is in the
    // `ProblemView`'s minimisation form (#170).
    //
    // A `mode` other than `kOff` replaces admission rules 0 to 2 below by
    // cuOpt's (#313).  The radius comes from the integer mask, so without one
    // it changes nothing.
    explicit SolutionPool(int capacity, RadiusMode mode = RadiusMode::kOff);

    // Set the integer variable mask.  Must be called before diversity-aware
    // insertion can take effect.  is_integer[j] == true iff variable j is
    // integer.  Thread-safe (acquires lock), except that with a radius it
    // must come before the first offer: the members' hashes and distances,
    // and an offer's own hash, are taken under the mask of their time.
    void set_integer_mask(std::vector<bool> mask);

    // What one offer did to the pool.  Two facts, because they are two
    // questions with different answers and #116 is about not confusing
    // them: `accepted` is the admission policy's verdict — is this worth
    // keeping? — and `improved_best` is whether the offer moved the best
    // objective the solve knows, which the pool tracks as a monotone
    // watermark rather than as its own front entry (see `try_add`).
    //
    // `accepted && !improved_best` is the ordinary case, not an edge one:
    // the pool admits every offer with a new integer part while it fills,
    // and structurally diverse near-best solutions afterwards.
    // Measured over 233 instances at 16 workers, FPR earns ~3.3 M
    // acceptances against 590 incumbent improvements.  So a staleness gate
    // reading `accepted` is reading the admission policy rather than the
    // heuristic's productivity, and cannot be calibrated (issue #116);
    // gates read `improved_best`, while `[Heur] found` and
    // `[HeurSol] accepted` keep reporting `accepted`.
    //
    // `improved_best` implies `accepted`: an offer that beats the best
    // beats the worst too, so it takes the standard replacement path, and
    // an offer that moves the watermark replaces its twin, if it has one.
    //
    // `crowded` says the radius alone refused the offer (#432): a similar
    // member it does not beat, or the widening its own admission triggered.
    // Never set without a radius, for a twin by hash, or for a full pool's
    // refusal on the objective.
    struct AddResult {
        bool accepted = false;
        bool improved_best = false;
        bool crowded = false;
    };

    // Try to add a solution.  What happens to an accepted one beyond the
    // pool is `SolutionSink::on_accept`'s business, outside this lock.
    // `source` is one of the kSolutionSource* constants and is stored on
    // the inserted entry for later provenance-aware flushing.
    // Insertion policy, with an integer mask set, full or not:
    //   0. If the offer's rounded integer columns match an entry's (a twin,
    //      #204): replace that entry if obj is better than it by more than
    //      `kImprovementObjMargin`, or moves the watermark (`improved_best`
    //      below), else refuse.  So copies of one integer
    //      assignment, ulp-lower ones included, cannot fill the slots, while
    //      a real improvement on an assignment still lands.
    // Otherwise, while the pool is filling, insert; when it is full:
    //   1. If obj improves on worst: replace worst (standard).
    //   2. Else if obj is within kDiversityObjTolerance of best and Hamming
    //      diversity exceeds kDiversityMinHammingFrac: replace the most
    //      similar entry *other than the best*, which is never evicted —
    //      this path admits solutions that do not even beat the worst
    //      entry, so it must not be able to spend the best one on one of
    //      them.  Diversity itself is still measured against every entry,
    //      the best included.
    //
    // `improved_best` is decided against `best_seen_`, the best objective
    // this pool has ever accepted, read under the same hold of the pool
    // lock — the only place that comparison is race-free: a worker cannot
    // ask the solver for the pre-offer incumbent without racing
    // `addIncumbent` (see `ProblemView::incumbent`, #98), and two workers
    // offering concurrently would otherwise both read the same "before".
    // Deliberately not `entries_.front()`: rule 2 above can evict the
    // front entry, so the pool's best objective goes backwards where the
    // solve's never does.
    //
    // Without a mask, rule 0 and rule 2 do not apply.
    //
    // `Admission::kAlways` is for a new incumbent of the solve (#333): it is
    // never refused for want of diversity, so rule 2 becomes "replace the
    // worst entry", which is never the best while the pool holds two.  Rule
    // 0 still applies: a twin the point does not beat by the margin already
    // holds its integer assignment, and a second copy would only crowd the
    // pool.
    //
    // With a radius (#313), after cuOpt's `add_solution`: distance is Hamming
    // on the rounded integer columns, and two points are similar when fewer
    // than `radius` of them differ.
    //   - A full pool refuses an offer that does not beat its worst entry.
    //   - An offer whose integer columns hash as an entry's, and that does
    //     not beat that entry by the margin, is refused without a scan.
    //   - The first similar entry, best first, decides: the offer must beat
    //     it by the margin, then evicts every similar entry, else it is
    //     refused.  With none similar it is inserted, evicting the worst
    //     entry when full.
    //   - An incumbent (`kAlways`, or an offer that moves the watermark) is
    //     admitted whatever is similar to it, unless it is a twin it does
    //     not beat.  The best entry is evicted only by an offer that beats
    //     it.
    //   - With `kAdaptive` every admission may widen or narrow the radius
    //     (`adapt_radius`), from the offers and what HiGHS made of the crowded
    //     ones (`kAlways`, #432): no clock and no draw.
    //
    // Either way, an offer no path can admit on its objective alone is
    // refused under the lock before its point is read, copied or anything is
    // allocated (#328); with a radius, a twin by its hash after one read of
    // the point, before any copy or allocation.
    //
    // `accepted` says the pool holds the point when the call returns: with
    // `kAdaptive`, an offer dropped by the widening it triggered was not.
    //
    // The scan for twins, or for rule 2 and the radius the full Hamming scan,
    // runs outside the lock, on a pointer snapshot of the entries, and its verdict is applied only
    // if the pool has not changed since (`generation_`); otherwise the decision is taken again
    // against the new entries, rescanning only the ones the earlier scan has not seen.  So each
    // offer is decided exactly as one hold of the lock over the whole decision would decide it.
    enum class Admission { kPolicy, kAlways };
    [[nodiscard]] AddResult try_add(double obj, SolutionPtr sol, int source,
                                    Admission admission = Admission::kPolicy);

    // The same, for a caller holding the vector: it is copied into a
    // `shared_ptr` only when the offer is not refused outright.
    [[nodiscard]] AddResult try_add(double obj, const std::vector<double>& sol, int source);

    // Atomically snapshot feasibility and current best objective.
    Snapshot snapshot();

    // Which restart `get_restart` hands out (#189).  `kMixed` is the
    // three-strategy draw below, and the default.  `kBestOnly` is always a
    // copy of the best entry, drawing nothing from `rng`: ReXi (Mexi &
    // Rehfeldt, Sect. 2.3) restarts its local search "from the best
    // incumbent in the pool".  The policy is the caller's to pass:
    // LocalMIP's own fallback to its sink's pool, when a `RestartSource`
    // answers false, is `kMixed` unless `HeuristicBudget::restart` asks
    // otherwise (#200), and `rebuild_restart_point` passes `kBestOnly` for
    // FJ and LocalMIP alike.
    enum class RestartPolicy { kMixed, kBestOnly };

    // Get a restart solution via one of three strategies (roll order):
    //   [0.0, 0.4)  — guided crossover: keep agreed integer values, coin-flip
    //                  disagreements.
    //   [0.4, 0.7)  — neighborhood crossover: better parent provides base,
    //                  coin-flip only on disagreeing integers.
    //   [0.7, 1.0)  — biased copy toward better entries.
    //
    // Post-crossover repair is handled naturally by the calling heuristic,
    // which treats the restart as an initial solution and runs its own
    // feasibility restoration. LocalMIP (`src/local_mip.cpp`) and
    // `rebuild_restart_point` are the callers left: FPR, fpr_lp and Scylla
    // all called this too until issue
    // #122 found that the value they fed as an FPR fix-and-propagate seed
    // was unread on every path and removed those three call sites.
    bool get_restart(Rng& rng, std::vector<double>& out,
                     RestartPolicy policy = RestartPolicy::kMixed);

    // Return sorted entries (best first). Caller should hold no lock.  The
    // vectors are copied outside the pool lock.
    std::vector<Entry> sorted_entries();

    // The entries by pointer, best first, into `out`, reusing its capacity:
    // the lock covers pointer copies only, so a steady-state caller neither
    // allocates nor copies a vector.
    void entry_refs(std::vector<EntryRef>& out);

    // Copy only the best entry's solution vector into `out`, outside the
    // pool lock, which covers one pointer copy (vs `sorted_entries`,
    // which copies the whole pool, every vector but one of them unused).  Returns false when the
    // pool is empty, with `out` untouched.  Preferred entry point when the caller only needs the
    // top-ranked warm-start.
    bool copy_best(std::vector<double>& out);

    // The best entry's solution by pointer, or null while the pool is empty;
    // the lock covers one pointer copy.  Entries are immutable and a held
    // pointer keeps its vector alive, so a caller can tell by identity
    // whether the best has moved since it last looked (#324).
    [[nodiscard]] SolutionPtr best_ref();

    int size();

    // Whether admission goes by the radius (#313): a mode other than `kOff`.
    [[nodiscard]] bool has_radius() const { return mode_ != RadiusMode::kOff; }

    // Whether `a` and `b` round alike on every integer column, as twins do;
    // always, when there is none.  Takes the lock for the mask.
    [[nodiscard]] bool same_integers(const std::vector<double>& a,
                                     const std::vector<double>& b) const;

    // The members' spread, for a log line at a dispatch's end: with a radius
    // from the distances on record, else measured on pointers taken under the
    // lock, O(members^2 * integer columns).
    [[nodiscard]] Diversity diversity();

    // Test seam: called by `try_add` between a scan and the hold
    // of the lock that applies it, on the offering thread with no lock
    // held, so a test can move the pool mid-scan deterministically and
    // check the verdict is re-decided.  Set it before any concurrent use;
    // production never sets it.
    void set_scan_hook_for_test(std::function<void()> hook) { scan_hook_ = std::move(hook); }

    // The restart strategies `get_restart` dispatches between, and two of
    // the recombination operator's arms (`recombine::RecombineOperator`);
    // see `get_restart` for the roll ranges.  Called outside the lock, on
    // vectors whose pointers were taken under it.
    static void guided_crossover(const std::vector<bool>& mask, const std::vector<double>& sol_a,
                                 const std::vector<double>& sol_b, Rng& rng,
                                 std::vector<double>& out);
    static void neighborhood_crossover(const std::vector<bool>& mask,
                                       const std::vector<double>& sol_better,
                                       const std::vector<double>& sol_other, Rng& rng,
                                       std::vector<double>& out);

private:
    // The integer columns twice: the flag array the crossovers test column
    // by column, and the ascending index list the Hamming scan iterates, so
    // a scan skips the continuous columns rather than testing each (#195).
    struct IntegerColumns {
        std::vector<bool> mask;
        std::vector<int> index;
    };
    using MaskPtr = std::shared_ptr<const IntegerColumns>;

    // One offer's scan across its attempts, outside the lock.
    struct Scan;

    // Whether the offer can be refused without reading its point; takes the
    // lock.  `mask` gets the current mask, for the hash.
    [[nodiscard]] bool refused_outright(double obj, Admission admission, MaskPtr& mask);

    // With a radius: hashes `sol`'s integer columns into `hash`, takes the
    // lock and says whether an entry refuses the offer as its twin.
    [[nodiscard]] bool refused_as_twin(double obj, const IntegerColumns& mask,
                                       const std::vector<double>& sol, std::uint64_t& hash);

    // Lock held, with a radius: whether an entry hashing to `hash` refuses an
    // offer at `obj` that does not move the watermark.
    [[nodiscard]] bool hash_refuses(double obj, std::uint64_t hash) const;

    // The rest of `try_add`, for a finite point whose integer columns hash to
    // `hash` (0 without a radius).
    [[nodiscard]] AddResult decide(double obj, SolutionPtr sol, int source, Admission admission,
                                   std::uint64_t hash);

    // Lock held, with `dists` to every entry up to the first refusal: make
    // room for an offer at `obj`, or refuse it.
    [[nodiscard]] bool make_room(const std::vector<int>& dists, double obj, bool unconditional,
                                 std::vector<SolutionPtr>& evicted);

    // Lock held, after an admission, with what it evicted: widen or narrow
    // the radius, dropping the members a wider one calls similar to a better
    // one.  The entry in slot `keep_slot`, when not negative, stays whatever
    // the radius says.
    void adapt_radius(int keep_slot, std::vector<SolutionPtr>& evicted);

    // Lock held: a slot for a new entry hashing to `hash`, its distances
    // taken from `scan`.
    int take_slot(std::uint64_t hash, const Scan& scan);

    // Lock held: remove entry `idx`, parking its vector in `evicted`.
    void drop(std::ptrdiff_t idx, std::vector<SolutionPtr>& evicted);

    // Hamming distance on the integer columns `index` lists, over the
    // columns both vectors have.
    static int hamming_distance(const std::vector<int>& index, const std::vector<double>& a,
                                const std::vector<double>& b);

    // Whether column `j` is integer, tolerating a mask shorter than the
    // solution vector (or empty, which is how a pool built without
    // integrality information behaves).
    [[nodiscard]] static bool is_integer_col(const std::vector<bool>& mask, int j);

    // The entry index the biased copy draws.  Caller holds mtx_.
    static int biased_index(Rng& rng, int pool_size);

    mutable HighsSpinMutex mtx_;
    std::vector<EntryRef> entries_;  // sorted best first
    int capacity_;
    // Never null; replaced, never written, so a scan outside the lock reads
    // the one it took.
    MaskPtr integer_mask_;
    // Bumped on every change to `entries_` or `integer_mask_`, so a
    // scan taken outside the lock can tell whether it still
    // describes the pool (see `try_add`).
    std::uint64_t generation_ = 0;
    std::function<void()> scan_hook_;
    // The radius (#313), under mtx_ but for the mode.
    RadiusMode mode_;
    int radius_ = 1;
    int widened_ = 0;
    int narrowed_ = 0;
    std::vector<std::uint64_t> hashes_;  // by slot
    std::vector<int> distances_;         // by slot pair, capacity^2
    std::vector<int> free_slots_;
    std::vector<int> kept_;  // `adapt_radius`'s scratch
    // Best objective ever accepted, and whether anything has been.  The
    // predicate `improved_best` is decided against, under mtx_; monotone
    // by construction, unlike `entries_.front()` — see `try_add`.
    double best_seen_ = 0.0;
    bool has_best_seen_ = false;
};
