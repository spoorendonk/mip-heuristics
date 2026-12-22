#include "repair_search.h"

#include "fpr_core.h"
#include "heuristic_common.h"
#include "lp_data/HConst.h"
#include "prop_engine.h"
#include "walksat.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

// SyncChanges(E, R): transfer domain deductions from R to E (paper Fig. 5
// line 13, Sect. 5.1).  Exposed (not in the anonymous namespace below,
// declared in repair_search.h) for direct unit testing (issue #125) --
// this is the paper's own named function and every other caller reaches it
// only through repair_search().
//
// Sect. 5.1's case analysis, unified across the binary/non-binary split the
// prose makes (verified equivalent -- see the two dedicated tests in
// tests/test_repair_search.cpp):
//
//   - E already fixed to `ev.val`: if R's domain still contains `ev.val`
//     the two domains agree and there is nothing to do ("leave it as
//     is"); otherwise R has ruled `ev.val` out (e.g. clique propagation
//     on a repair move), so E is *re-fixed* to R's domain -- a flip, in
//     the binary case, and its direct generalization (nearest reachable
//     point) otherwise.  This is the case the pre-#125 code skipped
//     entirely (`if (E.var(j).fixed) continue;`), making the paper's
//     motivating binary swap unreachable.
//   - E unfixed, R's domain a superset of E's (`Dr ⊇ D`): nothing to
//     sync.
//   - E unfixed, non-empty intersection: tighten D to D ∩ Dr (paper case
//     1).
//   - E unfixed, disjoint intervals: fix to the endpoint of Dr closer to
//     D (paper case 2; worked example D=[1,3], Dr=[4,5] -> 4).  This is
//     the case the pre-#125 code got wrong by calling `tighten_lb`/
//     `tighten_ub`, which validates against E's *current* bounds and
//     therefore always rejects a value outside them -- the very
//     definition of "disjoint" -- so `sync_changes` returned false and
//     the node was dropped instead of repaired.
//
// The two "re-fix / fix past the current domain" branches use
// `PropEngine::refix`, not `fix()`: both target a value outside E's
// *current* domain by construction (that is what makes them the
// override cases rather than the refine cases), and `fix()` validates
// against exactly that current domain.  See `refix`'s own doc comment.
//
// Cognitive complexity 34 (threshold 25).  Kept whole: SyncChanges(E, R) from Fig. 5 line 13, the
// domain-transfer case analysis unifying the binary and non-binary cases the paper's prose splits.
// Decomposing it would move work across a worker's inner loop, and the closeout takes no unmeasured
// performance risk; the standards also rank fidelity to the reference algorithm above mechanical
// extraction.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool sync_changes(PropEngine& E, const PropEngine& R) {
    bool any_seeded = false;
    const double feastol = E.feastol();
    for (HighsInt j = 0; j < E.ncol(); ++j) {
        const auto& rv = R.var(j);
        const auto& ev = E.var(j);
        // R's effective domain for j: a single point if R has fixed it
        // (regardless of whether R's own vs_[j].lb/ub were narrowed --
        // R.fix() does not narrow them, so the raw bounds can understate
        // what R has actually decided).
        const double r_lb = rv.fixed ? rv.val : rv.lb;
        const double r_ub = rv.fixed ? rv.val : rv.ub;

        if (ev.fixed) {
            if (ev.val >= r_lb - feastol && ev.val <= r_ub + feastol) {
                continue;  // domains agree -- leave as is
            }
            const double target = (ev.val < r_lb) ? r_lb : r_ub;
            if (!E.refix(j, target)) {
                return false;
            }
            E.seed_worklist(j);
            any_seeded = true;
            continue;
        }

        // E unfixed.  Dr ⊇ D means R hasn't restricted this column at
        // all relative to what E already knows -- nothing to sync.
        if (r_lb <= ev.lb + feastol && r_ub >= ev.ub - feastol) {
            continue;
        }

        const double new_lb = std::max(ev.lb, r_lb);
        const double new_ub = std::min(ev.ub, r_ub);
        if (new_lb <= new_ub + feastol) {
            // Case 1: non-empty intersection -- tighten D to D ∩ Dr.
            // `new_lb`/`new_ub` are within E's current [ev.lb, ev.ub] by
            // construction, so `fix()`'s current-domain validation is the
            // right (and sufficient) check here.
            if (new_ub - new_lb < feastol) {
                if (!E.fix(j, (new_lb + new_ub) * 0.5)) {
                    return false;
                }
                E.seed_worklist(j);
            } else {
                if (new_lb > ev.lb + feastol && !E.tighten_lb(j, new_lb)) {
                    return false;
                }
                if (new_ub < ev.ub - feastol && !E.tighten_ub(j, new_ub)) {
                    return false;
                }
            }
            any_seeded = true;
        } else {
            // Case 2: disjoint intervals -- fix to the endpoint of Dr
            // closer to D.  The target is outside E's current domain by
            // definition, hence `refix`.
            const double target = (r_lb > ev.ub) ? r_lb : r_ub;
            if (!E.refix(j, target)) {
                return false;
            }
            E.seed_worklist(j);
            any_seeded = true;
        }
    }
    if (any_seeded) {
        // Budget exhaustion (issue #127) and deadline expiry (#151) are
        // both sound-but-incomplete, not verdicts; only a proven
        // inconsistency fails the sync.  An expiry deliberately does *not*
        // propagate outward through this `bool`: the only thing a `false`
        // can mean to `repair_search` is "prune this node", which is the
        // exact misreading #127 and #151 exist to prevent.  Promptness is
        // already covered one level up -- the RepairSearch loop polls the
        // same deadline on every node, so an expiry costs at most the
        // remainder of the node it fired in.
        if (E.propagate(-1) == PropResult::kInfeasible) {
            return false;
        }
    }
    return true;
}

// MoveToDisjunction (paper Sect. 5.1, last paragraph, verbatim):
//
//   "In the non-binary case, a repair move is always a shift s and the
//    shifted interval [a, b] in D is always contained in the interval
//    [c, d] in Dr, by construction. We compute the gaps to the left and
//    to the right w.r.t. to [c, d], i.e., l = a - c and r = d - b, and
//    the disjunction is then as follows: if l <= r, we impose
//    x_j <= b \/ x_j >= b, otherwise x_j <= a \/ x_j >= a."
//
// Both sides of each disjunction naming the *same* endpoint is not a
// printing error, and reading it as one is what issue #131's first
// attempt got wrong.  `x_j <= v \/ x_j >= v` is a complete point split:
// it covers the whole line, it leaves the shifted interval intact in
// exactly one child, and choosing *which* endpoint to split at is the
// only thing the two gaps are computed for -- the split lands on the
// endpoint whose far side is the *smaller* gap, so the child that does
// not hold [a, b] gets the larger one.  The overlapping reading this
// code shipped first (`x <= b \/ x >= a` when l <= r, `x <= a \/ x >= b`
// otherwise) turns the second case into a cover with a **hole**: since
// a <= b, the open interval (a, b) is in neither child, and the move
// value sits exactly there whenever the incumbent point is interior to
// D -- so the branch that was supposed to encode the repair move
// excluded it from both children.
//
// Which child is `preferred` is not in the text.  We take the one that
// holds [a, b] -- `x <= b` when the split is at b, `x >= a` when it is
// at a -- by analogy with the binary case, where the paper does say the
// preferred branch is the move itself ("a repair move fixes x_j = b_j on
// the preferred branch, and the other side of the disjunction is simply
// x_j = 1 - b_j").
//
// **`[a, b]` is the SHIFTED interval (issue #131).**  This used to read
// `E.var(var).lb/.ub` -- the node's *current* domain -- so the chosen
// move reached the disjunction only through the binary branch and was
// ignored entirely for every other column.  Both branches then said
// "tighten to a bound R already has", `sync_changes` had nothing to
// transfer, and a RepairSearch node on a general-integer variable cost
// two propagation fixpoints and moved nothing.  What shifts is the
// *interval*, not the value -- Sect. 5, "in general we do not shift just
// values, but intervals" -- so the whole of D translates by `s`, keeping
// its width, which is what separates this from `[move_val, move_val]`.
// A fixed column's D is the singleton at its value, because `fix()`
// leaves `[lb, ub]` wide (see `PropEngine::shift_domain`, which reads D
// the same way).
//
// **Deviation: the containment is asserted by the paper and is not true
// here.**  Sect. 5.1 has [a, b] inside [c, d] "by construction", but
// `walksat_select_move` clips a shift to the column's *structural*
// bounds rather than to R's current domain, so the translate can leave
// [c, d] -- and then the split point lies outside R's domain, where one
// child is a bound R already satisfies and the other is refuted on the
// spot, so the node moves nothing.  Clipping [a, b] back into [c, d]
// restores the paper's precondition; it is our repair of a gap in the
// reference, not something the reference asks for.  Reachable only when
// the width is zero and the incumbent point has drifted off a fixed
// column's value (which `apply_move` does, since it writes `solution`
// and not E): for a positive width, `width(D) <= width(Dr)` -- which
// `sync_changes` maintains and a shift preserves -- forces the endpoint
// the gap test selects to be the one still inside [c, d].
//
// The binary test below stays on the *raw* `[lb, ub] == [0, 1]`, not on
// D: a decision-fixed binary keeps wide bounds and must still take the
// flip branch, which is what makes the paper's clique swap available.  A
// binary whose domain has been narrowed to a singleton -- by AC-3
// auto-fix, or by `PropEngine::refix` since #125 -- falls through to the
// point split, which fixes it to the flipped value on one child and
// re-imposes its current value on the other: correct, but a node dearer
// than the flip form.
std::pair<RepairBranch, RepairBranch> move_to_disjunction(const PropEngine& E, const PropEngine& R,
                                                          HighsInt var, double cur_val,
                                                          double move_val) {
    const VarState& ev = E.var(var);

    // Binary: fix to move_val vs fix to 1-move_val
    if (ev.lb == 0.0 && ev.ub == 1.0 && E.is_int(var)) {
        double alt = (move_val < 0.5) ? 1.0 : 0.0;
        return {{var, move_val, true, false}, {var, alt, true, false}};
    }

    // D, the node's current interval for this column, and Dr = [c, d].
    const double d_lb = ev.fixed ? ev.val : ev.lb;
    const double d_ub = ev.fixed ? ev.val : ev.ub;
    const VarState& rv = R.var(var);
    const double c = rv.fixed ? rv.val : rv.lb;
    const double d = rv.fixed ? rv.val : rv.ub;

    // [a, b]: D translated by the repair move's shift, clipped into
    // [c, d].  Clipping is monotone, so a <= b survives it.
    const double shift = move_val - cur_val;
    const double a = std::max(c, std::min(d, d_lb + shift));
    const double b = std::max(c, std::min(d, d_ub + shift));

    const double left_gap = a - c;
    const double right_gap = d - b;

    if (left_gap <= right_gap) {
        // "if l <= r, we impose x_j <= b \/ x_j >= b"
        return {{var, b, false, false},  // tighten_ub(b) — holds [a, b]
                {var, b, false, true}};  // tighten_lb(b) — the larger gap
    }
    // "otherwise x_j <= a \/ x_j >= a"
    return {{var, a, false, true},    // tighten_lb(a) — holds [a, b]
            {var, a, false, false}};  // tighten_ub(a) — the larger gap
}

// BacktrackBestOpen: re-seat the search on the lowest-violation open
// node, discarding the open nodes beneath it.  Declared in
// repair_search.h -- see the doc comment there for why the discard is
// what the paper's "at the cost of giving up on completeness" names, and
// why clamping the two backtracks instead would hide the defect rather
// than fix it (issue #158).
size_t backtrack_best_open(std::vector<RepairSearchNode>& Q) {
    if (Q.empty()) {
        return 0;
    }
    auto best =
        std::ranges::min_element(Q, [](const RepairSearchNode& a, const RepairSearchNode& b) {
            return a.violation < b.violation;
        });
    const auto p = static_cast<size_t>(best - Q.begin());
    // By value, not by reference: the compaction loop below writes into
    // `Q` (never at index `p`, since `out` starts past it), and a
    // reference into a container being rewritten is the kind of aliasing
    // that survives review and not a refactor.
    const RepairSearchNode ref = Q[p];

    // A node is *deeper* than the promoted node B (`ref`) iff any one of
    // its eight undo marks exceeds B's.  Its state was recorded on a
    // trail that a backtrack to B's marks unwinds away, so after the jump
    // its marks name a prefix that no longer exists: popping it either
    // grows a stack through `resize` or replays an unrelated one.
    // `e_pq_mark` is -1 on every node when E has no domain PQ, and
    // `e_act_mark` when E has no activities, so neither discriminates in
    // that case.
    auto deeper_than_best = [&ref](const RepairSearchNode& n) {
        return n.e_vs_mark > ref.e_vs_mark || n.e_sol_mark > ref.e_sol_mark ||
               n.e_pq_mark > ref.e_pq_mark || n.e_act_mark > ref.e_act_mark ||
               n.r_vs_mark > ref.r_vs_mark || n.r_sol_mark > ref.r_sol_mark ||
               n.sol_undo_mark > ref.sol_undo_mark || n.lhs_undo_mark > ref.lhs_undo_mark;
    };

    // The scan covers the **whole** of Q, not the suffix after `p`, and
    // that is load-bearing rather than defensive.  Q is sorted while the
    // invariant holds, which would make the prefix vacuous -- but this
    // function is the only thing that breaks the sort, and it runs many
    // times in one search.  A previous jump swapped its own B to the
    // back and left that B's deeper former neighbours to its left; once
    // B is popped and its children pushed at the new, lower live marks,
    // those older nodes sit *before* shallower ones.  The next jump can
    // then promote a node with deeper nodes on its left, and a
    // suffix-only scan leaves exactly the node that later pops into the
    // `resize`-grows path this issue is about.  Scanning all of Q is what
    // makes the post-condition below hold rather than merely hold on the
    // fixtures.
    size_t out = 0;
    size_t new_p = 0;
    for (size_t i = 0; i < Q.size(); ++i) {
        if (i != p && deeper_than_best(Q[i])) {
            continue;
        }
        if (i == p) {
            new_p = out;
        }
        Q[out] = Q[i];
        ++out;
    }
    const size_t dropped = Q.size() - out;
    Q.resize(out);

    // Safe after the truncation, and it preserves sortedness.  Q is
    // sorted on entry (this function is the only thing that can break
    // that, and the full scan above is what makes it restore it, so the
    // property is inductive), so a survivor sitting *after* B is both
    // >= B by sortedness and <= B by the filter -- it carries B's own
    // marks.  Moving B past that tail is therefore mark-neutral, and the
    // survivors before B are shallower and stay put.
    std::iter_swap(Q.begin() + static_cast<std::ptrdiff_t>(new_p), Q.end() - 1);
    return dropped;
}

namespace {

// Apply a branch to R: fix or tighten, then propagate.
// Returns false only on a proven inconsistency; budget exhaustion
// (issue #127) and deadline expiry (#151) each leave R sound but
// incomplete and neither fails the branch -- a `false` here prunes, and
// neither truncation refutes anything.  As in `sync_changes` above, an
// expiry is not signalled outward: the loop below polls the same deadline
// once per node, which bounds the wait at the rest of one node.
bool apply_branch_to_r(PropEngine& R, const RepairSearchNode& node) {
    if (node.var < 0) {
        return true;  // root node — no branch
    }
    bool ok;
    PropResult pr = PropResult::kFixpoint;
    if (node.is_fix) {
        ok = R.fix(node.var, node.val);
        if (ok) {
            pr = R.propagate(node.var);
        }
    } else if (node.is_lb) {
        ok = R.tighten_lb(node.var, node.val);
        if (ok) {
            pr = R.propagate(-1);
        }
    } else {
        ok = R.tighten_ub(node.var, node.val);
        if (ok) {
            pr = R.propagate(-1);
        }
    }
    ok = ok && pr != PropResult::kInfeasible;
    return ok;
}

}  // namespace

// Cognitive complexity 82 (threshold 25).  Kept whole: RepairSearch from Fig. 5 in full, including
// the secondary backtracks and the e_pq_mark / e_act_mark threading that keeps E's domain PQ and
// row activities consistent.
// Decomposing it would move work across a worker's inner loop, and the
// closeout takes no unmeasured performance risk; the standards also rank
// fidelity to the reference algorithm above mechanical extraction.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool repair_search(PropEngine& E, std::vector<double>& solution, std::vector<double>& lhs_cache,
                   const double* col_lb, const double* col_ub, const double* row_lo,
                   const double* row_hi, HighsInt repair_iterations, double repair_noise,
                   bool repair_track_best, Rng& rng, size_t& effort_out, FprScratch& scratch,
                   const Deadline& deadline, RepairSearchStats* stats,
                   HighsInt progress_threshold) {
    // Counters go somewhere unconditionally; `local_stats` is the sink when
    // the caller does not want them, which keeps the two increment sites
    // below free of null checks.
    RepairSearchStats local_stats;
    RepairSearchStats& st = (stats != nullptr) ? *stats : local_stats;
    const HighsInt ncol = E.ncol();
    const HighsInt nrow = E.nrow();
    const double feastol = E.feastol();
    const HighsInt* csc_start = E.csc_start();
    const HighsInt* csc_row = E.csc_row();
    const double* csc_val = E.csc_val();

    auto viol = [&](HighsInt i, double lhs) -> double {
        return row_violation(lhs, row_lo[i], row_hi[i]);
    };
    auto is_violated = [&](HighsInt i, double lhs) -> bool {
        return lhs > row_hi[i] + feastol || lhs < row_lo[i] - feastol;
    };

    // --- Violated set (reuses WalkSatScratch buffers; never runs concurrently
    // with walksat_repair — the two functions are alternative Phase 3 paths
    // at the same call site in fpr_attempt). ---
    auto& violated = scratch.walksat.violated;
    auto& violated_pos = scratch.walksat.violated_pos;
    violated.clear();
    if (std::cmp_less(violated_pos.size(), nrow)) {
        violated_pos.assign(nrow, -1);
    } else {
        std::fill(violated_pos.begin(), violated_pos.begin() + nrow, -1);
    }
    if (violated.capacity() < static_cast<size_t>(nrow)) {
        violated.reserve(nrow);
    }

    auto add_violated = [&](HighsInt i) {
        if (violated_pos[i] != -1) {
            return;
        }
        violated_pos[i] = static_cast<HighsInt>(violated.size());
        violated.push_back(i);
    };
    auto remove_violated = [&](HighsInt i) {
        HighsInt pos = violated_pos[i];
        if (pos == -1) {
            return;
        }
        HighsInt last = violated.back();
        violated[pos] = last;
        violated_pos[last] = pos;
        violated.pop_back();
        violated_pos[i] = -1;
    };
    auto rebuild_violated = [&]() {
        for (auto vi : violated) {
            violated_pos[vi] = -1;
        }
        violated.clear();
        for (HighsInt i = 0; i < nrow; ++i) {
            if (is_violated(i, lhs_cache[i])) {
                add_violated(i);
            }
        }
    };

    // --- Initialize total violation and violated set ---
    double total_viol = 0.0;
    for (HighsInt i = 0; i < nrow; ++i) {
        total_viol += viol(i, lhs_cache[i]);
    }
    rebuild_violated();
    if (violated.empty()) {
        effort_out = 0;
        return true;
    }

    // --- Solution/LHS undo stacks (reuse WalkSatScratch buffers) ---
    auto& sol_undo = scratch.walksat.sol_undo;
    auto& lhs_undo = scratch.walksat.lhs_undo;
    sol_undo.clear();
    lhs_undo.clear();

    // apply_move updates solution, lhs_cache, total_viol, and violated set
    // incrementally (O(column_degree) instead of O(nrow)).
    auto apply_move = [&](HighsInt var, double new_val, size_t& effort) {
        double old_val = solution[var];
        sol_undo.push_back({var, old_val});
        solution[var] = new_val;
        double delta = new_val - old_val;
        effort += csc_start[var + 1] - csc_start[var];
        for (HighsInt p = csc_start[var]; p < csc_start[var + 1]; ++p) {
            HighsInt row = csc_row[p];
            double old_v = row_violation(lhs_cache[row], row_lo[row], row_hi[row]);
            lhs_undo.push_back({row, lhs_cache[row]});
            lhs_cache[row] += csc_val[p] * delta;
            double new_v = row_violation(lhs_cache[row], row_lo[row], row_hi[row]);
            total_viol += new_v - old_v;

            bool was = violated_pos[row] != -1;
            bool now = is_row_violated(lhs_cache[row], row_lo[row], row_hi[row], feastol);
            if (was && !now) {
                remove_violated(row);
            } else if (!was && now) {
                add_violated(row);
            }
        }
    };

    auto backtrack_sol_lhs = [&](HighsInt s_mark, HighsInt l_mark) {
        for (HighsInt u = static_cast<HighsInt>(sol_undo.size()) - 1; u >= s_mark; --u) {
            solution[sol_undo[u].idx] = sol_undo[u].old_val;
        }
        sol_undo.resize(s_mark);
        for (HighsInt u = static_cast<HighsInt>(lhs_undo.size()) - 1; u >= l_mark; --u) {
            lhs_cache[lhs_undo[u].idx] = lhs_undo[u].old_val;
        }
        lhs_undo.resize(l_mark);
    };
    double best_viol = total_viol;
    auto& best_solution = scratch.repair_best_solution;
    auto& best_lhs = scratch.repair_best_lhs;
    if (repair_track_best) {
        best_solution.assign(solution.begin(), solution.end());
        best_lhs.assign(lhs_cache.begin(), lhs_cache.end());
    } else {
        best_solution.clear();
        best_lhs.clear();
    }

    // --- Secondary engine R from global bounds ---
    // Reused across calls via FprScratch to eliminate the per-call allocation
    // (vs_/solution_/prop_in_wl_/undo reserves) that mirrors the primary
    // engine's reuse pattern.  Guard: R is always constructed from E's
    // problem-data pointers, so any cached R built against a prior E is
    // safe to reuse iff every pointer E exposes still matches.  Since E
    // is itself pooled with a pointer-identity guard in fpr_attempt, the
    // only way to invalidate R mid-solve is to swap E's underlying
    // problem data — which implies fpr_attempt already re-emplaced E;
    // in that case R's guard below also mismatches and R is re-emplaced.
    auto& engine_r_opt = scratch.repair_prop_engine_r;
    const bool r_valid =
        engine_r_opt.has_value() && engine_r_opt->ncol() == ncol && engine_r_opt->nrow() == nrow &&
        engine_r_opt->ar_start() == E.ar_start() && engine_r_opt->ar_index() == E.ar_index() &&
        engine_r_opt->ar_value() == E.ar_value() && engine_r_opt->csc_start() == E.csc_start() &&
        engine_r_opt->csc_row() == E.csc_row() && engine_r_opt->csc_val() == E.csc_val() &&
        engine_r_opt->col_lb() == col_lb && engine_r_opt->col_ub() == col_ub &&
        engine_r_opt->row_lo() == row_lo && engine_r_opt->row_hi() == row_hi &&
        engine_r_opt->integrality() == E.integrality() && engine_r_opt->feastol() == feastol;
    if (r_valid) {
        engine_r_opt->reset();
    } else {
        engine_r_opt.emplace(ncol, nrow, E.ar_start(), E.ar_index(), E.ar_value(), E.csc_start(),
                             E.csc_row(), E.csc_val(), col_lb, col_ub, row_lo, row_hi,
                             E.integrality(), feastol);
    }
    // NOLINT rationale: `R` is the paper's own symbol for this object
    // (Fig. 5), used under that name in the surrounding prose in
    // fpr_core.h, repair_search.h and fpr_strategies.h, and — for the
    // primary engine — as the parameter name of repair_search() itself.
    // Lower-casing only the locals would split one symbol across two
    // spellings; renaming the documentation too would cost the mapping
    // back to the paper, which the standards rank above naming.
    // NOLINTNEXTLINE(readability-identifier-naming)
    PropEngine& R = *engine_r_opt;

    // Arm both engines' internal fixpoint polls (issue #151) with this
    // call's deadline, on the reuse path as much as on the construction
    // path.  E is armed too, not only R: `sync_changes` propagates on E,
    // and a standalone caller (a unit test, or any future one that does
    // not come through `fpr_attempt_begin`'s `acquire_engine`) would
    // otherwise leave that half of every node unbounded.
    E.set_deadline(deadline);
    R.set_deadline(deadline);

    size_t total_effort = 0;
    size_t e_effort_baseline = E.effort();
    size_t r_effort_baseline = R.effort();
    HighsInt nodes_without_progress = 0;

    // --- DFS stack (paper Fig. 5, lines 3-4).  Reused across calls via
    // scratch to avoid per-call allocations. ---
    // NOLINT rationale: `Q` is the paper's own symbol for this object
    // (Fig. 5), used under that name in the surrounding prose in
    // fpr_core.h, repair_search.h and fpr_strategies.h, and — for the
    // primary engine — as the parameter name of repair_search() itself.
    // Lower-casing only the locals would split one symbol across two
    // spellings; renaming the documentation too would cost the mapping
    // back to the paper, which the standards rank above naming.
    // NOLINTNEXTLINE(readability-identifier-naming)
    auto& Q = scratch.repair_dfs_stack;
    Q.clear();
    const HighsInt root_e_pq = E.pq_initialized() ? E.pq_mark() : -1;
    const HighsInt root_e_act = E.activities_initialized() ? E.act_mark() : -1;
    Q.push_back({-1, 0.0, true, false, E.vs_mark(), E.sol_mark(), root_e_pq, root_e_act,
                 R.vs_mark(), R.sol_mark(), 0, 0, total_viol});

    HighsInt nodes_visited = 0;

    // What this call charges its caller: the WalkSAT move counters plus
    // both engines' propagation effort, which is where the bulk of a node
    // goes (one AC-3 fixpoint on `R` in apply_branch_to_r, one on `E` in
    // sync_changes).  Reported only -- it is no longer also a gate (issue
    // #156): the node limit is the effort governor here, since each of a
    // node's two fixpoints already answers to `kPropagateBudgetPerNnz`.
    auto effort_spent = [&]() -> size_t {
        return total_effort + (E.effort() - e_effort_baseline) + (R.effort() - r_effort_baseline);
    };
    // The wall clock joins the node gate (issue #117).  Polled on every
    // node rather than on a cadence: `repair_iterations` is 50, so fifty
    // clock reads is the whole cost, while one node is two propagation
    // fixpoints — the reason this loop can outlive a time limit at all.
    while (!Q.empty() && nodes_visited < repair_iterations && !deadline.expired()) {
        RepairSearchNode node = Q.back();
        Q.pop_back();
        ++nodes_visited;
        ++st.nodes_visited;

        // The mark-ordering invariant, observed rather than asserted
        // (issue #158): a node may only ever restore *downward*, so
        // every one of its eight marks must sit at or below the
        // corresponding live stack.  A node that fails this restores to
        // a state the trail no longer holds, and both backtracks answer
        // an over-large target with a `resize` that grows the stack into
        // value-initialized entries -- see `RepairSearchStats::
        // mark_overshoots`.  Checked in Release too, because that is
        // where the tests run; the cost is eight integer compares
        // against a node worth two propagation fixpoints.
        if (node.e_vs_mark > E.vs_mark() || node.e_sol_mark > E.sol_mark() ||
            (E.pq_initialized() && node.e_pq_mark > E.pq_mark()) ||
            (E.activities_initialized() && node.e_act_mark > E.act_mark()) ||
            node.r_vs_mark > R.vs_mark() || node.r_sol_mark > R.sol_mark() ||
            std::cmp_greater(node.sol_undo_mark, sol_undo.size()) ||
            std::cmp_greater(node.lhs_undo_mark, lhs_undo.size())) {
            ++st.mark_overshoots;
        }

        // Restore parent state (paper lines 7-8).  Pass `node.e_pq_mark`
        // explicitly: when E was `init_domain_pq`'d in Phase 2 (any
        // dynamic-var strategy), omitting the PQ undo target here leaves
        // E's heap inconsistent with vs_ across backtracks — a subsequent
        // `pq_notify` triggered by the new branch's E.fix/tighten then
        // erases a var that's no longer in the heap.  R has no PQ active
        // (repair_search never calls init_domain_pq on R), so the default
        // -1 there is harmless.  `node.e_act_mark` likewise: Phase 2
        // arms E's activities under a `kLoosedyn` value strategy (the
        // curated `kStratLocks` RepairSearch config among them), and
        // `sync_changes` updates them on each fix/tighten, so they must
        // unwind with `vs_` (#474).  R never arms them.
        if (node.e_act_mark >= 0 && node.e_act_mark < E.act_mark()) {
            ++st.activity_unwinds;
        }
        backtrack_sol_lhs(node.sol_undo_mark, node.lhs_undo_mark);
        E.backtrack_to(node.e_vs_mark, node.e_sol_mark, node.e_act_mark, node.e_pq_mark);
        R.backtrack_to(node.r_vs_mark, node.r_sol_mark);
        total_viol = node.violation;
        rebuild_violated();

        // Apply branch to R, propagate (paper lines 8-10)
        if (!apply_branch_to_r(R, node)) {
            continue;  // infeasible — prune (paper lines 11-12)
        }

        // SyncChanges R→E (paper line 13)
        if (!sync_changes(E, R)) {
            continue;  // E infeasible after sync
        }

        // Apply branch to solution/lhs (our extension for complete-assignment)
        // apply_move updates total_viol and violated set incrementally.
        if (node.var >= 0) {
            if (node.is_fix) {
                apply_move(node.var, node.val, total_effort);
            } else {
                // A bound branch moves the point only through what
                // `sync_changes` transferred into E, so the clamp has to
                // read the interval E actually holds: `fix()` leaves
                // `[lb, ub]` wide on a column it fixed, so a column the
                // sync fixed inside its own bounds would otherwise clamp
                // against a domain the search no longer believes and the
                // move would be dropped (issue #131 -- the same reading
                // `move_to_disjunction` and `PropEngine::shift_domain`
                // take of a fixed column's interval).
                const VarState& bv = E.var(node.var);
                double cur = solution[node.var];
                double new_lb = bv.fixed ? bv.val : bv.lb;
                double new_ub = bv.fixed ? bv.val : bv.ub;
                double clamped = std::max(new_lb, std::min(new_ub, cur));
                if (std::abs(clamped - cur) > feastol) {
                    apply_move(node.var, clamped, total_effort);
                    ++st.bound_branch_moves;
                }
            }
        }

        if (violated.empty()) {
            // Feasible! (paper lines 15-16)
            effort_out = effort_spent();
            return true;
        }

        // Update best state (paper line 17)
        if (total_viol < best_viol - feastol) {
            best_viol = total_viol;
            if (repair_track_best) {
                best_solution.assign(solution.begin(), solution.end());
                best_lhs.assign(lhs_cache.begin(), lhs_cache.end());
            }
            nodes_without_progress = 0;
        } else {
            ++nodes_without_progress;
        }

        // FindRepairMove: WalkSAT on current solution (paper line 20)
        HighsInt pick = std::uniform_int_distribution<HighsInt>(
            0, static_cast<HighsInt>(violated.size()) - 1)(rng);
        HighsInt row = violated[pick];

        auto move = walksat_select_move(row, solution.data(), lhs_cache.data(), col_lb, col_ub, E,
                                        repair_noise, rng, total_effort, scratch.walksat);
        if (move.var < 0) {
            continue;  // no valid move (paper lines 21-22)
        }

        // MoveToDisjunction (paper lines 24-26)
        auto [preferred, alternative] =
            move_to_disjunction(E, R, move.var, solution[move.var], move.val);

        // Save current state marks
        HighsInt cur_e_vs = E.vs_mark();
        HighsInt cur_e_sol = E.sol_mark();
        HighsInt cur_r_vs = R.vs_mark();
        HighsInt cur_r_sol = R.sol_mark();
        auto cur_sol = static_cast<HighsInt>(sol_undo.size());
        auto cur_lhs = static_cast<HighsInt>(lhs_undo.size());

        // Push alternative first (explored second), then preferred (explored first)
        const HighsInt cur_e_pq = E.pq_initialized() ? E.pq_mark() : -1;
        const HighsInt cur_e_act = E.activities_initialized() ? E.act_mark() : -1;
        Q.push_back({alternative.var, alternative.val, alternative.is_fix, alternative.is_lb,
                     cur_e_vs, cur_e_sol, cur_e_pq, cur_e_act, cur_r_vs, cur_r_sol, cur_sol,
                     cur_lhs, total_viol});
        Q.push_back({preferred.var, preferred.val, preferred.is_fix, preferred.is_lb, cur_e_vs,
                     cur_e_sol, cur_e_pq, cur_e_act, cur_r_vs, cur_r_sol, cur_sol, cur_lhs,
                     total_viol});

        // Check progress -- jump to the best open node if stuck (paper
        // Fig. 5 lines 18-19, Sect. 5.1: "if we detect that we are not
        // making enough progress in the current subtree, we backtrack
        // directly to the most promising open node").  This gate is the
        // only thing that changes the shape of Q (issue #130).  Until
        // #130 the same `BacktrackBestOpen` also ran unconditionally, so
        // the node popped next was the lowest-violation open node on
        // every step and the search was best-first rather than the
        // paper's DFS-with-occasional-jumps; the gate could not change
        // anything.
        //
        // **A jump gives the abandoned subtree up; it does not reorder
        // it** (issue #158).  Every open node restores its parent state
        // by replaying an undo trail down to a mark, so the marks along
        // Q have to stay non-decreasing front-to-back for a pop to
        // unwind downward -- and a permutation that merely moved the
        // best node to the back left the strictly-deeper open nodes
        // stranded above a trail the search then unwound beneath them,
        // corrupting engine state when one was later popped.  So
        // `backtrack_best_open` discards them, which is also what
        // Sect. 5.1 describes when it prices the jump: "we backtrack
        // directly to the most promising open node, at the cost of
        // giving up on completeness".  A permutation gives up no
        // completeness at all.  `st.nodes_abandoned_by_jump` counts what
        // this costs; `st.mark_overshoots`, checked at the pop site
        // above, is the invariant it buys.
        //
        // **The position is deliberate and is not the figure's line
        // order.**  Q is a LIFO stack, so a promotion made where lines
        // 18-19 sit -- before this node's two children are pushed at
        // lines 24-26 -- is immediately buried under them and resurfaces
        // only once their whole subtree has been explored: precisely the
        // "inability to escape a wrong subtree without exploring it all"
        // Sect. 5.1 gives as the jump's reason to exist, and why it says
        // to backtrack *directly*.  Promoting after the pushes is what
        // makes the promoted node the one popped next.
        //
        // Consequence worth naming: a node that reaches neither push --
        // refuted by R, refuted by the sync, or offering no repair move
        // -- never jumps.  The two refutation paths `continue` before
        // `nodes_without_progress` is even touched; a node with no move
        // increments it and leaves the jump to the next node that does
        // push.
        if (nodes_without_progress >= progress_threshold) {
            st.nodes_abandoned_by_jump += backtrack_best_open(Q);
            nodes_without_progress = 0;
            ++st.best_open_jumps;
        }
    }

    // Fig. 5 line 27 ends the search by backtracking to the best open node
    // and returning the state E associated with it.  This restores the
    // best state *visited* instead -- the (solution, lhs_cache) snapshot
    // line 17's improvement test took -- and that is a **choice, not a
    // necessity**: every `RepairSearchNode` carries a complete set of
    // restore marks (`e_vs_mark`, `e_sol_mark`, `e_pq_mark`, `e_act_mark`,
    // `r_vs_mark`, `r_sol_mark`, `sol_undo_mark`, `lhs_undo_mark`), which is exactly
    // what the head of the loop above replays on every iteration, so line
    // 27 is implementable here verbatim.
    //
    // That last claim holds *because* the mark-ordering invariant is
    // maintained (issue #158), and not otherwise: replaying an open
    // node's marks is only meaningful while they sit at or below the
    // live stacks, which is precisely what `backtrack_best_open`'s
    // discard restores after a jump.  Under the pre-#158 permutation an
    // open node's marks could exceed them, and line 27 would then
    // restore a state the trail no longer holds.
    //
    // The reason for the choice is that the best visited state is at
    // least as good, under the paper's own line-17 measure, and needs no
    // re-walk: a node's recorded `violation` is the total violation of
    // the state that pushed it, i.e. some visited node's post-move total,
    // so every open node's violation is >= `best_viol` by construction.
    // With `repair_track_best` false no snapshot was ever taken, so
    // nothing is restored and the caller keeps whatever assignment the
    // last expanded node left behind.
    if (repair_track_best && best_viol < total_viol) {
        solution.assign(best_solution.begin(), best_solution.end());
        lhs_cache.assign(best_lhs.begin(), best_lhs.end());
        rebuild_violated();
    }

    effort_out = effort_spent();
    return violated.empty();
}
