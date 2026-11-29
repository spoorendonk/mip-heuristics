#pragma once

#include "fj_personas.h"
#include "heuristic_context.h"
#include "lp_data/HConst.h"
#include "util/HighsInt.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

// FJ's equality substitution lanes (#387; cuOpt's `use_equality_substitution`,
// `structure.cpp` `make_equality_reduced_climber` and `loop.cpp`
// `try_equality_substituted_solve`): with `mip_heuristic_fj_personas`, a
// slot on lane 4, 8 or 12 eliminates columns through the model's exact
// equalities, after its persona's start and bound propagation, and every
// worker of the slot searches the reduced model instead; each find is lifted
// back and checked against the slot's own model before it reaches the sink.

// Whether `slot` substitutes (cuOpt's `lane % 4 == 0`), but lane 0, vanilla
// FJ here.  Each such lane propagates its bounds first, as cuOpt's do.
constexpr bool lane_substitutes(size_t slot) {
    const size_t lane = lane_of(slot);
    return lane != 0 && lane % 4 == 0;
}
static_assert(lane_substitutes(4) && lane_substitutes(8) && lane_substitutes(12) &&
              lane_propagates(4) && lane_propagates(8) && lane_propagates(12));

// The reduction's cap, standing in for cuOpt's `min(0.75 s, 0.15 × the
// lane's time)`: `kSubstitutionEffortCap` units, about 0.75 s at the
// precedence start's 4e8 a second, or `kSubstitutionLaneShareNum /
// kSubstitutionLaneShareDen` of what the worker's effort has left, whichever
// is less (`substitution_effort_cap`).
inline constexpr size_t kSubstitutionEffortCap = 300'000'000;
inline constexpr size_t kSubstitutionLaneShareNum = 15;
inline constexpr size_t kSubstitutionLaneShareDen = 100;
// cuOpt's fill limit: the reduced rows may hold at most this many times the
// model's nonzeros, or `kSubstitutionChainFill` times on a cumulative-chain
// scheduling model.
inline constexpr int64_t kSubstitutionFill = 2;
inline constexpr int64_t kSubstitutionChainFill = 8;
// cuOpt's literal: a coefficient, or an integer row's side, past this
// magnitude rejects the pivot (or makes the row non-integer).
inline constexpr double kSubstitutionMaxCoef = 1e12;
// cuOpt's cumulative-chain test: more than half the columns binary, no
// column in more than `kChainMaxDegree` rows, more than
// `kChainEqualityShare` of the rows equalities, and at least
// `kChainMinRows` unit-difference rows covering half the other columns.
inline constexpr HighsInt kChainMaxDegree = 4;
inline constexpr double kChainEqualityShare = 0.75;
inline constexpr HighsInt kChainMinRows = 16;

// One eliminated column: `column = constant + Σ coef · x[col]` over `terms`,
// sorted by column.
struct EqualitySubstitution {
    HighsInt column = -1;
    double constant = 0.0;
    std::vector<std::pair<HighsInt, double>> terms;
};

// The reduced model and the way back.  `view` points into this object's own
// vectors, so it is neither copied nor moved.
struct EqualityReduction {
    EqualityReduction() = default;
    EqualityReduction(const EqualityReduction&) = delete;
    EqualityReduction& operator=(const EqualityReduction&) = delete;

    // In elimination order; lifting runs them backwards.
    std::vector<EqualitySubstitution> substitutions;
    // Reduced column `j` is the slot's column `retained[j]`.
    std::vector<HighsInt> retained;

    std::vector<double> col_lower, col_upper, row_lower, row_upper, col_cost;
    std::vector<HighsVarType> integrality;
    std::vector<HighsInt> ar_start, ar_index;
    std::vector<double> ar_value;
    // The rows column-wise, which the precedence and network starts read
    // (#392), as cuOpt's child builds its column index.
    CscMatrix csc;
    // The reduced model, `offset` the slot's plus the eliminated columns'
    // constants' cost; no locks, which no FJ worker or lane start reads.
    ProblemView view;
};

size_t substitution_effort_cap(const StartBudget& budget);

// cuOpt's `make_equality_reduced_climber` on `problem`, the slot's model
// (its propagated domains): each equality, shortest first, eliminates one
// column — never a binary (integer on [0, 1] at `problem`'s domains, within
// `feastol`) or a fixed one; a
// coefficient of ±1, or for an integer column one equal to the gcd of an
// all-integer row and its side, so every lifted value stays integral — by
// rewriting every other row it is in, the equality kept as a row bounding
// the rest by the pivot's domain.  A pivot is rejected when a rewritten
// entry is not finite or past `kSubstitutionMaxCoef`, a rewritten side is
// not finite (sides have no magnitude cap, as cuOpt's have none), or the
// rows would exceed the fill limit.  Charged one unit per entry read or merged,
// to `substitution_effort_cap` or the deadline, which stops it keeping the
// pivots it made, as cuOpt's does, and one per reduced nonzero for the
// column-wise copy, past the cap.  Null when nothing was eliminated, an
// emptied row is infeasible, a cost leaves the finite range, or nothing is
// left to search.  Reads the view only; safe on any thread.
std::unique_ptr<EqualityReduction> reduce_equalities(const ProblemView& problem,
                                                     StartBudget& budget);

// `start`, a point of the slot's model, as a reduced one: the retained
// columns', each integer one rounded, clamped into `domains` (the reduced
// model's); empty stays empty, and a point too short for the retained
// columns becomes empty, the bound start.
void project_start(const EqualityReduction& reduction, const LaneDomains& domains,
                   std::vector<double>& start);

// cuOpt's `lift_equality_substituted_assignment`: `reduced` back in the
// slot's model, into `out`; each eliminated column from its substitution
// (compensated sum), last first, then clamped into its domain and rounded
// if integer.  True only if every column lies in `problem`'s bounds
// (`feastol`) and is integral where it must be, and every row of `problem`
// holds within `feastol`.
bool lift_solution(const EqualityReduction& reduction, const ProblemView& problem,
                   std::span<const double> reduced, std::vector<double>& out);
