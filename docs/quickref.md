# Quick reference

How to run HiGHS with the heuristics, as a command or from Python, and what it prints.

| Need | Entry point |
|---|---|
| Build the CLI | `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)`, then `./build/bin/highs` (CMake 3.25+ and a C++23 compiler, such as GCC 13+; the first build fetches and patches HiGHS; [Development](development.md)) |
| Install for Python | `pip install git+https://github.com/spoorendonk/mip-heuristics` (compiles the patched HiGHS: a few minutes, C++23 compiler), then `from mip_heuristics import Highs`; highspy's API under another name |
| Solve a file | `./build/bin/highs model.mps`: the shipped heuristic defaults |
| Set a heuristic option | an options file, `./build/bin/highs --options_file run.opts model.mps`; the options are not command-line flags |
| Set it from Python | `h.setOptionValue("mip_heuristic_fj_effort", 0.0)`, as any HiGHS option |
| List the options and defaults | `mip_heuristics.options.heuristic_options()`, read from the solver; [Options](options.md) says what each does |
| Use from C++ | link the `highs` target this build makes (`add_subdirectory` or `FetchContent`); the core library and its headers: [C++ reference](cpp.md) |
| All the docs as text | <https://spoorendonk.dk/mip-heuristics/llms.txt>, <https://spoorendonk.dk/mip-heuristics/llms-full.txt> |

- **Selection is the budget.** A heuristic runs only if its
  `mip_heuristic_<name>_effort` is above zero; there is no other switch.
  FeasibilityJump also needs upstream's `mip_heuristic_run_feasibility_jump`
  left at `true`. The defaults run FJ, FPR and LocalMIP.
- **Units.** Effort and patience are multiples of `nnz << 10`, vanilla
  HiGHS's own FeasibilityJump limit: `effort = 1.0` is one vanilla FJ budget.
  `mip_heuristic_fpr_lp_effort` is the exception: a share of B&B's RENS/RINS
  LP-iteration envelope.
  Patience is the improvement-free effort a heuristic tolerates; `0` means no
  patience gate.
- **Patched or not.** A patched binary prints
  `mip-heuristics patch active (custom MIP presolve heuristics; spoorendonk/mip-heuristics)`
  as the third line of its log header. Nothing else tells it from an
  unpatched build of the same tag.
- **What a run prints.** At `log_dev_level = 3` each heuristic of the
  presolve chain, and `fpr_lp`, writes one `[Heur]` line per dispatch (its effort, its stop reason, the
  incumbents it found), and each accepted solution a `[HeurSol]` line;
  [Options](options.md#observability) has their fields. Incumbents found by
  the heuristics show on HiGHS's usual display lines.
- **Exit status.** HiGHS's own. An options file with a key HiGHS does not
  know stops the run with exit 255, before solving.
  `mip_heuristic_presolve_only = true` stops after the heuristics, reports
  `Solution limit reached` with no dual bound, and exits `1` (or `0`, when
  presolve alone solves the model).

## Mistakes that pass silently

- **The same options file on vanilla HiGHS.** An unpatched HiGHS knows no
  `mip_heuristic_<name>_effort` and stops; one that sets only upstream's own
  options runs, without the heuristics. The log header's third line says
  which binary ran.
- **Zeroing every effort is not vanilla HiGHS.** It also turns off
  FeasibilityJump, which upstream runs; compare against a separately built
  unpatched HiGHS.
- **Two runs differ.** The heuristics run on HiGHS's worker pool without a
  barrier, so two runs of one command differ even at one seed. `threads = 1`
  with a fixed `random_seed` makes a run repeatable on one binary, unless
  early FJ, the GPU race, long-lived slots or a binding time limit is in play
  ([Results](results.md#the-reproducible-recipe)).
- **Scylla, ruin-and-repair, recombination, `fpr_lp` and early FJ ship off.**
  Leaving their options alone runs none of them; each takes a positive effort.
