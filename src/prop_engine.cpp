#include "prop_engine.h"

#include "lp_data/HConst.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
// Per-call matrix-access budget for `PropEngine::propagate`, in units of
// coefficient accesses per nonzero of the model (issue #127).
//
// The paper (Sect. 6) imposes "a number of matrix accesses of at most 100
// times the number of nonzeros in the presolved model" -- but as a
// deterministic *stopping rule for the whole heuristic*, not a per-call
// cap and not an infeasibility verdict. Our scope differs on purpose: the
// paper's whole-run budget is already covered here by the per-call DFS
// slice every caller sizes from its effort option and by the wall-clock
// `Deadline` (#117), both of which bound the DFS across every
// `propagate()` call it makes.  (Not `cfg.max_effort`: that is the
// one-shot `fpr_attempt` wrapper's gate, and under the lifecycle API the
// slice is the gate -- see issue #156.)
// This constant is what remains once exhaustion is no longer a verdict --
// a per-call safety valve against a single AC-3 fixpoint pass pathologically
// failing to converge (see the geometric-decay construction in
// tests/test_prop_engine.cpp), borrowing the paper's own multiplier as a
// starting scale so one call cannot itself burn an entire slice's budget
// before the outer gates ever get polled -- not a literal accounting of the
// paper's "matrix accesses": `prop_work` below counts only Pass 1's scan of
// each row popped from the worklist, once; it does not count Pass 2's
// rescan of that same range, `update_activities`' per-changed-column scan,
// or `seed_worklist`'s per-changed-column row scan, so real coefficient
// accesses per call run roughly 2-3x the counted `prop_work`.  The sorted
// row (#415) has no Pass 1: it counts 1 at the pop and each entry read.
constexpr size_t kPropagateBudgetPerNnz = 100;

// How much counted `prop_work` one fixpoint may do between two polls of the
// wall-clock deadline (issue #151).
//
// It is deliberately an *absolute* constant in the same units as
// `kPropagateBudgetPerNnz * nnz` gates, and deliberately independent of that
// constant: the point of the fix is that raising the work cap must no longer
// be able to raise the deadline's overrun.  Independent of `nnz`, too, but
// only up to one row's length -- `prop_work` grows a whole row at a time and
// Pass 1/2 treat a row as indivisible, so the residual is 255 + `rowlen`
// counted units, and `rowlen` is O(ncol) on a model with a dense row. #127's raise
// from `10 * nnz` to `100 * nnz` did exactly that, taking the worst case
// between two FPR DFS polls from ~`160 * nnz` counted accesses to
// ~`1600 * nnz` -- unbounded in the model size, in the one regime where the
// cap actually binds (propagation that converges slowly, which is real for
// continuous columns).
//
// 256 balances the two costs, on estimates rather than measurement (none
// of the figures in this paragraph has been profiled): a clock read is on
// the order of 20-30 ns, and 256 counted units is 2-3x that many real
// coefficient accesses (see `kPropagateBudgetPerNnz` above for why the
// counter undercounts), so the poll should cost an armed loop low single
// digits of percent and an un-armed one nothing at all. Below the smallest
// per-call budget the tests exercise
// (`100 * nnz` with `nnz = 4`, the halving model), which is what lets a
// fixpoint be stopped by the clock rather than by the budget.
constexpr size_t kPropagateDeadlinePollWork = 256;
}  // namespace

PropEngine::PropEngine(HighsInt ncol, HighsInt nrow, const HighsInt* ar_start,
                       const HighsInt* ar_index, const double* ar_value, const HighsInt* csc_start,
                       const HighsInt* csc_row_p, const double* csc_val_p, const double* col_lb,
                       const double* col_ub, const double* row_lo, const double* row_hi,
                       const HighsVarType* integrality, double feastol)
    : ncol_(ncol),
      nrow_(nrow),
      ar_start_(ar_start),
      ar_index_(ar_index),
      ar_value_(ar_value),
      col_start_(csc_start),
      col_row_(csc_row_p),
      col_val_(csc_val_p),
      col_lb_(col_lb),
      col_ub_(col_ub),
      row_lo_(row_lo),
      row_hi_(row_hi),
      integrality_(integrality),
      feastol_(feastol),
      nnz_(static_cast<size_t>(ar_start[nrow])),
      vs_(ncol),
      solution_(ncol, 0.0),
      prop_in_wl_(nrow, 0) {
    // DFS + propagation can push many more than ncol undo entries (every
    // bound tightening pushes one). Over-reserve to reduce reallocation
    // churn in the hot path; the memory cost is bounded and transient.
    vs_undo_.reserve(static_cast<size_t>(4) * static_cast<size_t>(ncol));
    sol_undo_.reserve(static_cast<size_t>(4) * static_cast<size_t>(ncol));
    prop_worklist_.reserve(nrow);
    // Preallocate domain-PQ storage (vector-backed indexed heap replaces
    // the prior std::set; reserve here so subsequent reset() cycles reuse
    // this allocation).
    domain_pq_.reserve(ncol);
    reset();
}

// --- IndexedMinHeap implementation -----------------------------------------
void IndexedMinHeap::reserve(HighsInt ncol) {
    pos_.assign(ncol, kNotPresent);
    heap_.reserve(ncol);
}

void IndexedMinHeap::clear() {
    for (const auto& entry : heap_) {
        pos_[entry.var] = kNotPresent;
    }
    heap_.clear();
}

void IndexedMinHeap::insert(double key, HighsInt var) {
    const auto idx = static_cast<HighsInt>(heap_.size());
    heap_.push_back({key, var});
    pos_[var] = idx;
    sift_up(idx);
}

void IndexedMinHeap::erase(HighsInt var) {
    const HighsInt idx = pos_[var];
    const auto last_idx = static_cast<HighsInt>(heap_.size()) - 1;
    pos_[var] = kNotPresent;
    if (idx == last_idx) {
        heap_.pop_back();
        return;
    }
    // Move last entry into the hole, then re-heapify from there.
    heap_[idx] = heap_[last_idx];
    pos_[heap_[idx].var] = idx;
    heap_.pop_back();
    // The moved entry might be smaller than its new parent or larger than a
    // child — try both directions (at most one will do work).
    if (idx > 0 && entry_less(heap_[idx], heap_[(idx - 1) / 2])) {
        sift_up(idx);
    } else {
        sift_down(idx);
    }
}

void IndexedMinHeap::update(HighsInt var, double new_key) {
    const HighsInt idx = pos_[var];
    const double old_key = heap_[idx].key;
    heap_[idx].key = new_key;
    if (new_key < old_key) {
        sift_up(idx);
    } else if (new_key > old_key) {
        sift_down(idx);
    }
    // Exact tie on key: position still satisfies heap property (tiebreak by
    // var is unchanged), so no sift needed.
}

void IndexedMinHeap::sift_up(HighsInt idx) {
    const Entry entry = heap_[idx];
    while (idx > 0) {
        const HighsInt parent = (idx - 1) / 2;
        if (!entry_less(entry, heap_[parent])) {
            break;
        }
        heap_[idx] = heap_[parent];
        pos_[heap_[idx].var] = idx;
        idx = parent;
    }
    heap_[idx] = entry;
    pos_[entry.var] = idx;
}

void IndexedMinHeap::sift_down(HighsInt idx) {
    const Entry entry = heap_[idx];
    const auto size = static_cast<HighsInt>(heap_.size());
    while (true) {
        const HighsInt left = (2 * idx) + 1;
        if (left >= size) {
            break;
        }
        const HighsInt right = left + 1;
        HighsInt smallest = left;
        if (right < size && entry_less(heap_[right], heap_[left])) {
            smallest = right;
        }
        if (!entry_less(heap_[smallest], entry)) {
            break;
        }
        heap_[idx] = heap_[smallest];
        pos_[heap_[idx].var] = idx;
        idx = smallest;
    }
    heap_[idx] = entry;
    pos_[entry.var] = idx;
}
// --- end IndexedMinHeap implementation -------------------------------------

void PropEngine::reset() {
    // Reset variable states to global bounds and solution values to 0. We
    // re-derive from col_lb_/col_ub_ (the problem-data pointers, unchanged
    // across reset) rather than replaying vs_undo_ because the previous
    // attempt may have finished on a non-backtracked path (e.g. found a
    // complete assignment) and the undo stacks do not fully unwind in that
    // case.
    for (HighsInt j = 0; j < ncol_; ++j) {
        vs_[j].lb = col_lb_[j];
        vs_[j].ub = col_ub_[j];
        vs_[j].val = 0.0;
        vs_[j].fixed = false;
        solution_[j] = 0.0;
    }
    vs_undo_.clear();
    sol_undo_.clear();
    // Clear worklist membership flags that might still be set from the
    // previous attempt's propagation. Iterating prop_worklist_ is cheapest
    // when the worklist is non-empty; if it's already empty this is a
    // no-op.
    for (HighsInt i : prop_worklist_) {
        prop_in_wl_[i] = 0;
    }
    prop_worklist_.clear();
    // Activity tracking is opt-in (caller must invoke init_activities() if
    // needed). Dropping the size signals "not initialized" to downstream
    // code via activities_initialized(). Capacity is preserved so the next
    // init_activities() call does not reallocate.
    min_activity_.clear();
    max_activity_.clear();
    act_undo_.clear();
    pq_active_ = false;
    domain_pq_.clear();
    pq_undo_.clear();
    // Zero the accumulated propagation effort so the Phase 1-2 DFS gate
    // -- the per-call slice, measured as a delta from each call's own
    // starting effort -- starts each attempt fresh. Without this, a
    // second fpr_attempt call on the same PropEngine would see effort
    // already at or above the previous attempt's total and exit the DFS
    // loop immediately.
    prop_work_ = 0;
}

bool PropEngine::fix(HighsInt j, double value) {
    if (value < vs_[j].lb - feastol_ || value > vs_[j].ub + feastol_) {
        return false;
    }
    value = std::max(vs_[j].lb, std::min(vs_[j].ub, value));
    if (is_int(j)) {
        value = std::round(value);
    }
    VarState old_vs = vs_[j];
    vs_undo_.emplace_back(j, old_vs);
    sol_undo_.emplace_back(j, solution_[j]);
    vs_[j].fixed = true;
    vs_[j].val = value;
    solution_[j] = value;
    update_activities(j, old_vs);
    pq_notify(j, old_vs);
    return true;
}

bool PropEngine::refix(HighsInt j, double value) {
    // Structural bounds, not the current (possibly narrower or, for a
    // decision-fixed column, possibly stale-wide) vs_[j] range -- see the
    // header comment on why refix() deliberately overrides rather than
    // refines the current domain.
    if (value < col_lb_[j] - feastol_ || value > col_ub_[j] + feastol_) {
        return false;
    }
    value = std::max(col_lb_[j], std::min(col_ub_[j], value));
    if (is_int(j)) {
        value = std::round(value);
    }
    VarState old_vs = vs_[j];
    vs_undo_.emplace_back(j, old_vs);
    sol_undo_.emplace_back(j, solution_[j]);
    // Narrow to a coherent singleton, unlike fix() -- see header comment.
    vs_[j].lb = value;
    vs_[j].ub = value;
    vs_[j].fixed = true;
    vs_[j].val = value;
    solution_[j] = value;
    update_activities(j, old_vs);
    pq_notify(j, old_vs);
    return true;
}

bool PropEngine::shift_domain(HighsInt j, double delta) {
    const VarState old_vs = vs_[j];
    // A fixed column's effective interval is the singleton at its value --
    // `fix()` deliberately leaves `[lb, ub]` wide, so reading the bounds
    // here would translate an interval the search does not actually hold.
    const double cur_lb = old_vs.fixed ? old_vs.val : old_vs.lb;
    const double cur_ub = old_vs.fixed ? old_vs.val : old_vs.ub;
    if (cur_lb <= -kHighsInf || cur_ub >= kHighsInf) {
        return false;
    }
    double new_lb = cur_lb + delta;
    double new_ub = cur_ub + delta;
    if (new_lb < col_lb_[j] - feastol_ || new_ub > col_ub_[j] + feastol_) {
        return false;
    }
    // Numerical hygiene only -- the caller's clip already put the interval
    // inside the structural bounds, and clamping can only ever shrink it,
    // never widen it past what the check above accepted.
    new_lb = std::max(new_lb, col_lb_[j]);
    new_ub = std::min(new_ub, col_ub_[j]);
    if (new_lb > new_ub + feastol_) {
        return false;
    }

    vs_undo_.emplace_back(j, old_vs);
    sol_undo_.emplace_back(j, solution_[j]);
    vs_[j].lb = new_lb;
    vs_[j].ub = new_ub;
    if (old_vs.fixed || new_ub - new_lb < feastol_) {
        double val = (new_lb + new_ub) * 0.5;
        if (is_int(j)) {
            val = std::round(val);
        }
        vs_[j].fixed = true;
        vs_[j].val = val;
        solution_[j] = val;
    }
    update_activities(j, old_vs);
    pq_notify(j, old_vs);
    return true;
}

bool PropEngine::tighten_lb(HighsInt j, double new_lb) {
    if (is_int(j)) {
        new_lb = std::ceil(new_lb - feastol_);
    }
    new_lb = std::max(new_lb, col_lb_[j]);
    if (new_lb > vs_[j].ub + feastol_) {
        return false;
    }
    if (new_lb <= vs_[j].lb + feastol_) {
        return true;  // no tightening
    }
    VarState old_vs = vs_[j];
    vs_undo_.emplace_back(j, old_vs);
    sol_undo_.emplace_back(j, solution_[j]);
    vs_[j].lb = new_lb;
    // Auto-fix if domain becomes singleton
    if (!vs_[j].fixed && vs_[j].ub - vs_[j].lb < feastol_) {
        double val = (vs_[j].lb + vs_[j].ub) * 0.5;
        if (is_int(j)) {
            val = std::round(val);
        }
        vs_[j].fixed = true;
        vs_[j].val = val;
        solution_[j] = val;
    }
    update_activities(j, old_vs);
    pq_notify(j, old_vs);
    seed_worklist(j);
    return true;
}

bool PropEngine::tighten_ub(HighsInt j, double new_ub) {
    if (is_int(j)) {
        new_ub = std::floor(new_ub + feastol_);
    }
    new_ub = std::min(new_ub, col_ub_[j]);
    if (new_ub < vs_[j].lb - feastol_) {
        return false;
    }
    if (new_ub >= vs_[j].ub - feastol_) {
        return true;  // no tightening
    }
    VarState old_vs = vs_[j];
    vs_undo_.emplace_back(j, old_vs);
    sol_undo_.emplace_back(j, solution_[j]);
    vs_[j].ub = new_ub;
    // Auto-fix if domain becomes singleton
    if (!vs_[j].fixed && vs_[j].ub - vs_[j].lb < feastol_) {
        double val = (vs_[j].lb + vs_[j].ub) * 0.5;
        if (is_int(j)) {
            val = std::round(val);
        }
        vs_[j].fixed = true;
        vs_[j].val = val;
        solution_[j] = val;
    }
    update_activities(j, old_vs);
    pq_notify(j, old_vs);
    seed_worklist(j);
    return true;
}

void PropEngine::seed_worklist(HighsInt j) {
    const HighsInt kbeg = col_start_[j];
    const HighsInt kend = col_start_[j + 1];
    const HighsInt* __restrict col_row = col_row_;
    char* __restrict in_wl = prop_in_wl_.data();
    for (HighsInt p = kbeg; p < kend; ++p) {
        HighsInt i = col_row[p];
        if (in_wl[i] == 0) {
            in_wl[i] = 1;
            prop_worklist_.push_back(i);
        }
    }
}

// Cognitive complexity 92 (threshold 25).  Kept whole: the AC-3 bound-propagation fixpoint; the
// branch structure is the row/column activity case analysis and it runs per DFS node. Decomposing
// it would move work across a worker's inner loop, and the closeout takes no unmeasured performance
// risk; the standards also rank fidelity to the reference algorithm above mechanical extraction.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
PropResult PropEngine::propagate(HighsInt fixed_var) {
    // Hoist raw pointers once so the tight loop doesn't re-load member
    // fields on every iteration. All of these arrays are read-only (the
    // problem data) except vs_/solution_, which we mutate via vs_data and
    // also push undo entries for.
    const HighsInt* __restrict ar_start = ar_start_;
    const HighsInt* __restrict ar_index = ar_index_;
    const double* __restrict ar_value = ar_value_;
    const double* __restrict col_lb = col_lb_;
    const double* __restrict col_ub = col_ub_;
    const double feastol = feastol_;
    VarState* __restrict vs_data = vs_.data();
    char* __restrict in_wl = prop_in_wl_.data();

    if (fixed_var >= 0) {
        // Seed only the rows containing the just-fixed variable (AC-3).
        // Clear stale prop_in_wl_ flags before clearing the worklist.
        for (HighsInt wi : prop_worklist_) {
            in_wl[wi] = 0;
        }
        prop_worklist_.clear();
        const HighsInt cbeg = col_start_[fixed_var];
        const HighsInt cend = col_start_[fixed_var + 1];
        const HighsInt* __restrict col_row = col_row_;
        for (HighsInt p = cbeg; p < cend; ++p) {
            HighsInt i = col_row[p];
            if (in_wl[i] == 0) {
                in_wl[i] = 1;
                prop_worklist_.push_back(i);
            }
        }
    }
    // When fixed_var == -1, assume prop_worklist is already seeded by caller.

    size_t prop_work = 0;
    const size_t prop_budget = kPropagateBudgetPerNnz * nnz_;
    // Cadence counter for the wall-clock poll (issue #151).  SIZE_MAX when
    // no deadline is armed, so the comparison can never fire, no clock is
    // ever read, and an un-armed engine pays one integer compare per row.
    size_t next_deadline_poll = deadline_.timer != nullptr ? kPropagateDeadlinePollWork
                                                           : std::numeric_limits<size_t>::max();

    const HighsInt sorted_row = activities_initialized() ? sorted_row_ : -1;

    // Abandon the fixpoint where it stands, booking what it spent.  The
    // sorted row's refutation below takes the same steps.  Shared by the two
    // truncating exits -- #127's work budget and #151's
    // deadline -- because the soundness argument is identical for both:
    // row `i` was only *counted*, never processed (Pass 1/2 below never ran
    // for it), so no bound was tightened, no undo entry pushed, and no
    // activity/PQ update skipped for it.  The remaining worklist entries
    // reference rows whose contents are untouched since they were last
    // seeded, so dropping them here (mirroring the infeasibility exit
    // below) leaves every applied deduction exactly as valid as it was when
    // made -- the engine is a legitimate partial-propagation state, not a
    // corrupted one (see tests/test_prop_engine.cpp for the
    // reset-equivalence and backtrack checks that pin this).
    auto truncate = [&](PropResult why) {
        prop_work_ += prop_work;
        for (HighsInt wi : prop_worklist_) {
            in_wl[wi] = 0;
        }
        prop_worklist_.clear();
        return why;
    };

    while (!prop_worklist_.empty()) {
        HighsInt i = prop_worklist_.back();
        prop_worklist_.pop_back();
        in_wl[i] = 0;
        const HighsInt kbeg = ar_start[i];
        const HighsInt kend = ar_start[i + 1];
        const bool sorted = i == sorted_row;
        prop_work += sorted ? size_t{1} : static_cast<size_t>(kend - kbeg);
        if (prop_work > prop_budget) {
            return truncate(PropResult::kBudgetExhausted);
        }
        // The clock is polled here and nowhere else in this function: at
        // the same point as the budget check, so both truncations leave the
        // identical engine state.  Deliberately *not* on entry -- an entry
        // poll would put one clock read on every DFS node however small its
        // fixpoint, and it would make `propagate` able to return having
        // charged nothing, which is the "every begin runs at least one
        // propagate round (>0 ops)" premise `fpr.cpp`'s no-progress guard
        // reasons from.  A caller that wants to stop before propagating has
        // its own poll (`fpr_core.cpp`, `repair_search.cpp`).
        if (prop_work >= next_deadline_poll) {
            if (deadline_.expired()) {
                return truncate(PropResult::kDeadlineExpired);
            }
            next_deadline_poll = prop_work + kPropagateDeadlinePollWork;
        }

        // Pass 1: compute row aggregates (fixed_sum, min_act, max_act) and
        // count unfixed entries. Pull the coefficient, index, and VarState
        // into locals to keep the inner loop read-dominated.
        double fixed_sum = 0.0;
        double min_act = 0.0;
        double max_act = 0.0;
        HighsInt num_unfixed = 0;
        double sorted_slack = 0.0;

        if (sorted) {
            // The maintained minimum, fixed columns included, stands in for
            // Pass 1's `fixed_sum + min_act`; an infinite one tightens
            // nothing, as in the full scan.
            if (min_ninf_[i] > 0) {
                continue;
            }
            min_act = min_activity_[i];
            sorted_slack = row_hi_[i] - min_act;
            if (sorted_slack < -feastol) {
                return truncate(PropResult::kInfeasible);
            }
        } else {
            for (HighsInt k = kbeg; k < kend; ++k) {
                const HighsInt j = ar_index[k];
                const double a = ar_value[k];
                const VarState& vj = vs_data[j];
                if (vj.fixed) {
                    fixed_sum += a * vj.val;
                } else {
                    ++num_unfixed;
                    if (a > 0) {
                        min_act += a * vj.lb;
                        max_act += a * vj.ub;
                    } else {
                        min_act += a * vj.ub;
                        max_act += a * vj.lb;
                    }
                }
            }

            if (num_unfixed == 0) {
                continue;
            }
        }

        const bool has_upper = row_hi_[i] < kHighsInf;
        const bool has_lower = row_lo_[i] > -kHighsInf;
        const double row_hi_i = row_hi_[i];
        const double row_lo_i = row_lo_[i];

        // Pass 2: tighten bounds on each unfixed variable. We re-access
        // vs_data[j] here because the first pass only reads; we need a
        // mutable reference for bound tightening.
        for (HighsInt k = kbeg; k < kend; ++k) {
            const HighsInt j = ar_index[k];
            VarState& vj = vs_data[j];
            if (sorted) {
                ++prop_work;
                if (std::abs(ar_value[k]) * (col_ub[j] - col_lb[j]) <= sorted_slack) {
                    break;
                }
            }
            if (vj.fixed) {
                continue;
            }
            const double a = ar_value[k];
            if (std::abs(a) < 1e-15) {
                continue;
            }

            const double old_lb = vj.lb;
            const double old_ub = vj.ub;
            const bool is_integer = integrality_[j] != HighsVarType::kContinuous;

            double min_others;
            double max_others;
            if (a > 0) {
                min_others = min_act - (a * old_lb);
                max_others = max_act - (a * old_ub);
            } else {
                min_others = min_act - (a * old_ub);
                max_others = max_act - (a * old_lb);
            }

            double new_lb = old_lb;
            double new_ub = old_ub;

            if (has_upper) {
                const double bound = row_hi_i - fixed_sum - min_others;
                if (a > 0) {
                    new_ub = std::min(new_ub, bound / a);
                } else {
                    new_lb = std::max(new_lb, bound / a);
                }
            }

            if (has_lower) {
                const double bound = row_lo_i - fixed_sum - max_others;
                if (a > 0) {
                    new_lb = std::max(new_lb, bound / a);
                } else {
                    new_ub = std::min(new_ub, bound / a);
                }
            }

            if (is_integer) {
                new_lb = std::ceil(new_lb - feastol);
                new_ub = std::floor(new_ub + feastol);
            }

            new_lb = std::max(new_lb, col_lb[j]);
            new_ub = std::min(new_ub, col_ub[j]);

            if (new_lb > new_ub + feastol) {
                prop_work_ += prop_work;
                // Clear stale worklist markers on infeasibility too
                for (HighsInt wi : prop_worklist_) {
                    in_wl[wi] = 0;
                }
                prop_worklist_.clear();
                return PropResult::kInfeasible;
            }

            const bool tighter_lb = new_lb > old_lb + feastol;
            const bool tighter_ub = new_ub < old_ub - feastol;
            bool changed = false;
            VarState pre_change_vs = vj;

            if (tighter_lb || tighter_ub) {
                vs_undo_.emplace_back(j, pre_change_vs);
                sol_undo_.emplace_back(j, solution_[j]);
                if (tighter_lb) {
                    vj.lb = new_lb;
                }
                if (tighter_ub) {
                    vj.ub = new_ub;
                }
                changed = true;
            }

            if (!vj.fixed && vj.ub - vj.lb < feastol) {
                if (!changed) {
                    vs_undo_.emplace_back(j, pre_change_vs);
                    sol_undo_.emplace_back(j, solution_[j]);
                }
                double val = (vj.lb + vj.ub) * 0.5;
                if (is_integer) {
                    val = std::round(val);
                }
                vj.fixed = true;
                vj.val = val;
                solution_[j] = val;
                changed = true;
            }

            if (changed) {
                update_activities(j, pre_change_vs);
                pq_notify(j, pre_change_vs);
                seed_worklist(j);
            }
        }
    }
    prop_work_ += prop_work;
    return PropResult::kFixpoint;
}

void PropEngine::backtrack_to(HighsInt vs_mark_target, HighsInt sol_mark_target,
                              HighsInt act_mark_target, HighsInt pq_mark_target) {
    for (HighsInt u = static_cast<HighsInt>(vs_undo_.size()) - 1; u >= vs_mark_target; --u) {
        vs_[vs_undo_[u].first] = vs_undo_[u].second;
    }
    vs_undo_.resize(vs_mark_target);
    for (HighsInt u = static_cast<HighsInt>(sol_undo_.size()) - 1; u >= sol_mark_target; --u) {
        solution_[sol_undo_[u].first] = sol_undo_[u].second;
    }
    sol_undo_.resize(sol_mark_target);
    // Restore row activities
    if (act_mark_target >= 0) {
        for (HighsInt u = static_cast<HighsInt>(act_undo_.size()) - 1; u >= act_mark_target; --u) {
            const ActUndo& undo = act_undo_[u];
            min_finite_[undo.row] = undo.old_min_finite;
            max_finite_[undo.row] = undo.old_max_finite;
            min_ninf_[undo.row] = undo.old_min_ninf;
            max_ninf_[undo.row] = undo.old_max_ninf;
            publish_activity(undo.row);
        }
        act_undo_.resize(act_mark_target);
    }
    // Restore domain priority queue by replaying undo entries in reverse.
    // Each entry stores the exact PQ key before and after the change, so
    // we don't depend on vs_ state during replay.  Collapse the
    // erase-then-insert pair into a single update() when both old and new
    // states had the var in the PQ (the common bound-tightening case).
    if (pq_mark_target >= 0) {
        for (HighsInt u = static_cast<HighsInt>(pq_undo_.size()) - 1; u >= pq_mark_target; --u) {
            auto& undo = pq_undo_[u];
            if (undo.is_present && undo.was_present) {
                if (undo.old_dom != undo.new_dom) {
                    domain_pq_.update(undo.var, undo.old_dom);
                }
            } else if (undo.is_present) {
                domain_pq_.erase(undo.var);
            } else if (undo.was_present) {
                domain_pq_.insert(undo.old_dom, undo.var);
            }
        }
        pq_undo_.resize(pq_mark_target);
    }
    // Clear stale worklist entries that may reference now-reverted state.
    for (HighsInt wi : prop_worklist_) {
        prop_in_wl_[wi] = 0;
    }
    prop_worklist_.clear();
}

HighsInt PropEngine::vs_mark() const {
    return static_cast<HighsInt>(vs_undo_.size());
}

HighsInt PropEngine::sol_mark() const {
    return static_cast<HighsInt>(sol_undo_.size());
}

HighsInt PropEngine::act_mark() const {
    return static_cast<HighsInt>(act_undo_.size());
}

namespace {

// One column's contribution to a row's [min, max] activity.
struct Contribution {
    double lo;
    double hi;
};

// A stored zero coefficient contributes nothing, whatever the bound: `0 * inf`
// is NaN, and the core's `make_problem` keeps explicit zeros.
Contribution contribution(const VarState& vs, double a) {
    if (a == 0.0) {
        return {0.0, 0.0};
    }
    if (vs.fixed) {
        return {a * vs.val, a * vs.val};
    }
    if (a > 0) {
        return {a * vs.lb, a * vs.ub};
    }
    return {a * vs.ub, a * vs.lb};
}

void add_contribution(double c, double& finite, HighsInt& ninf) {
    if (std::isinf(c)) {
        ++ninf;
    } else {
        finite += c;
    }
}

// What a row's side publishes: its finite sum, or an infinity once any
// contribution to it is infinite.
double published_min(HighsInt ninf, double finite) {
    return ninf > 0 ? -kHighsInf : finite;
}

double published_max(HighsInt ninf, double finite) {
    return ninf > 0 ? kHighsInf : finite;
}

// Replace `old_c` by `new_c` in one side of a row's activity.  Both finite
// is the common case and keeps the single `+=` of the difference, so a model
// without an infinite bound accumulates exactly the sums it always did.
void replace_contribution(double old_c, double new_c, double& finite, HighsInt& ninf) {
    const bool old_inf = std::isinf(old_c);
    const bool new_inf = std::isinf(new_c);
    if (!old_inf && !new_inf) {
        finite += (new_c - old_c);
        return;
    }
    if (old_inf) {
        --ninf;
    } else {
        finite -= old_c;
    }
    add_contribution(new_c, finite, ninf);
}

}  // namespace

void PropEngine::publish_activity(HighsInt i) {
    min_activity_[i] = published_min(min_ninf_[i], min_finite_[i]);
    max_activity_[i] = published_max(max_ninf_[i], max_finite_[i]);
}

void PropEngine::init_activities() {
    min_activity_.assign(nrow_, 0.0);
    max_activity_.assign(nrow_, 0.0);
    min_finite_.assign(nrow_, 0.0);
    max_finite_.assign(nrow_, 0.0);
    min_ninf_.assign(nrow_, 0);
    max_ninf_.assign(nrow_, 0);
    act_undo_.clear();
    act_undo_.reserve(static_cast<size_t>(4) *
                      static_cast<size_t>(ncol_));  // grows with nnz touched during DFS

    for (HighsInt i = 0; i < nrow_; ++i) {
        for (HighsInt k = ar_start_[i]; k < ar_start_[i + 1]; ++k) {
            const Contribution c = contribution(vs_[ar_index_[k]], ar_value_[k]);
            add_contribution(c.lo, min_finite_[i], min_ninf_[i]);
            add_contribution(c.hi, max_finite_[i], max_ninf_[i]);
        }
        publish_activity(i);
    }
}

void PropEngine::update_activities(HighsInt j, const VarState& old_vs) {
    if (min_activity_.empty()) {
        return;
    }

    const VarState& new_vs = vs_[j];
    const HighsInt kbeg = col_start_[j];
    const HighsInt kend = col_start_[j + 1];
    const HighsInt* __restrict col_row = col_row_;
    const double* __restrict col_val = col_val_;
    double* __restrict min_a = min_activity_.data();
    double* __restrict max_a = max_activity_.data();
    double* __restrict min_fin = min_finite_.data();
    double* __restrict max_fin = max_finite_.data();
    HighsInt* __restrict min_ninf = min_ninf_.data();
    HighsInt* __restrict max_ninf = max_ninf_.data();

    for (HighsInt p = kbeg; p < kend; ++p) {
        const HighsInt i = col_row[p];
        const double a = col_val[p];
        const Contribution old_c = contribution(old_vs, a);
        const Contribution new_c = contribution(new_vs, a);
        // Component comparisons, not a delta: the same infinite contribution
        // before and after compares equal and skips the row.
        if (old_c.lo != new_c.lo || old_c.hi != new_c.hi) {
            act_undo_.push_back({i, min_ninf[i], max_ninf[i], min_fin[i], max_fin[i]});
            replace_contribution(old_c.lo, new_c.lo, min_fin[i], min_ninf[i]);
            replace_contribution(old_c.hi, new_c.hi, max_fin[i], max_ninf[i]);
            min_a[i] = published_min(min_ninf[i], min_fin[i]);
            max_a[i] = published_max(max_ninf[i], max_fin[i]);
        }
    }
}

void PropEngine::init_domain_pq() {
    domain_pq_.clear();
    pq_undo_.clear();
    pq_undo_.reserve(4 * static_cast<size_t>(ncol_));
    for (HighsInt j = 0; j < ncol_; ++j) {
        if (is_int(j) && !vs_[j].fixed) {
            domain_pq_.insert(vs_[j].ub - vs_[j].lb, j);
        }
    }
    pq_active_ = true;
}

HighsInt PropEngine::pq_top() const {
    if (domain_pq_.empty()) {
        return -1;
    }
    return domain_pq_.top_var();
}

HighsInt PropEngine::pq_mark() const {
    return static_cast<HighsInt>(pq_undo_.size());
}

void PropEngine::pq_notify(HighsInt j, const VarState& old_vs) {
    if (!pq_active_) {
        return;
    }
    if (!is_int(j)) {
        return;
    }

    double old_dom = old_vs.ub - old_vs.lb;
    bool was_present = !old_vs.fixed;
    bool is_present = !vs_[j].fixed;
    double new_dom = vs_[j].ub - vs_[j].lb;

    // Log undo with both old and new state
    pq_undo_.push_back({j, old_dom, new_dom, was_present, is_present});

    // Apply the transition.  `update(var, new_key)` handles the common
    // "still in PQ but key changed" case without the erase+insert pair
    // the std::set version required.
    if (was_present && is_present) {
        if (old_dom != new_dom) {
            domain_pq_.update(j, new_dom);
        }
    } else if (was_present) {
        domain_pq_.erase(j);
    } else if (is_present) {
        domain_pq_.insert(new_dom, j);
    }
}
