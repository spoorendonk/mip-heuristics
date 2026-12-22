#pragma once

#include <cstdint>
#include <vector>

class HighsMipSolver;
// Both declarations below take it by const reference only, so the
// definition — `deadline.h`, which pulls in two HiGHS headers — is the
// calling translation unit's include, not this header's.  Same reason
// `HighsMipSolver` above has never been included here.
struct Deadline;

// ---------------------------------------------------------------------------
// LP reference solutions
// ---------------------------------------------------------------------------
//
// Both solves take the solve's wall-clock `deadline` and hand the
// sub-solver what is left of it (capped at 30 s), returning empty without
// constructing a `Highs` at all once it has passed.  `Deadline::remaining()`
// is 0.0 there, and 0.0 is not a limit that can be passed on: HiGHS's LP
// presolve guards its own timeout on `time_limit > 0` (`Highs.cpp`), so 0.0
// removes that guard, while simplex guards on `< kHighsInf` (`HEkk.cpp`)
// and IPM on `>= 0.0` (`ipx/control.cc`) — neither excludes 0.0, so both
// read it as a finite limit already passed.  Neither is what a caller
// means by it; see `deadline.h` for the full shape.
//
// An empty return therefore means "no reference available" — from an
// expired clock or from a failed solve alike, and the caller cannot tell
// which by looking at it.  That is why `fpr_lp`'s setup polls the deadline
// around these calls rather than testing the vector (issue #118): before
// it did, an expiry here was silently absorbed by the `lp_ptr` fallback and
// the setup went on to build all ten variable orders.

// Solve the LP relaxation without objective using IPX with centring (no
// crossover, no presolve) to obtain the analytic center, as HiGHS's root
// one is computed. Returns col_value vector, and sets `centred` when
// centring succeeded.  Adds the LP iterations spent (simplex + IPM +
// crossover) to `lp_iterations` so the caller can charge them against the
// shared B&B heuristic budget.
std::vector<double> compute_analytic_center(const HighsMipSolver& mipsolver,
                                            const Deadline& deadline, int64_t& lp_iterations,
                                            bool& centred);

// Solve the LP relaxation without objective using simplex to obtain a vertex.
// Adds the LP iterations spent to `lp_iterations` as above.
std::vector<double> compute_zero_obj_vertex(const HighsMipSolver& mipsolver,
                                            const Deadline& deadline, int64_t& lp_iterations);
