# Engine rules

The two layers of the code, the order of the presolve chain, and the rules no change to them may break; read it before you change anything under `src/` or `third_party/highs_patch/`, or bump the HiGHS tag. The long form, with each mechanism explained, is `dev/internals.md`.

## The patch

HiGHS v1.16.1 (`GIT_TAG` in `cmake/FetchHiGHS.cmake`) is patched by `third_party/highs_patch/apply_patch.cmake`. **Bump `PATCH_VERSION` on any change to inserted text and clean-rebuild**: configure a fresh build directory, or delete `build/_deps/highs-src`, `build/_deps/highs-subbuild` and `build/CMakeCache.txt` and re-configure. A warm push worktree (`hooks.localCiWorktree`) must be removed too. Older patch layouts are refused, not upgraded.

A HiGHS bump can reject option names silently: read "Bumping the HiGHS tag" in `dev/internals.md` first.

## The two layers

- **`mip_heuristics_core`** (STATIC): FJ, LocalMIP, ruin-and-repair, recombination, FPR's search, `SolutionPool`/`SolutionSink`, the runner scaffold and the model view (`heuristic_context.h`). It needs no `HighsMipSolver`; the `core_boundary` test enforces that. A new core file, headers included, goes in the core target's list in `CMakeLists.txt`.
- **`mip_heuristics`** (OBJECT, injected into `highs`): the adapter, which is `mode_dispatch`, `IncumbentSink`, `long_lived`, `early_heuristics`, `effort_ledger`, `highs_context.h`, FPR's dispatch, `fpr_lp`, Scylla and `ContestedPdlp`.

The presolve chain is FJ, FPR, LocalMIP, Scylla, ruin, recombine, in that order (`kChain` in `src/mode_dispatch.cpp`), each on continuous parallel workers; `fpr_lp` runs at dive time inside the RENS/RINS LP-iteration envelope. A heuristic runs only if its `mip_heuristic_<name>_effort` is above zero (FJ also needs upstream's `mip_heuristic_run_feasibility_jump`).

## Rules no change may break

- Workers read `problem.incumbent`, never `mipdata->incumbent`.
- `compute_var_order` and clique-table reads run on the dispatching thread only.
- `terminated()` is for the seat holder only; `past_deadline()` is safe on any thread.
- **The effort ledger is not thread-safe.** Call `charge_presolve` and `charge_dive` from the dispatching thread with every parallel region joined. Charging from a worker corrupts `heuristic_lp_iterations`, which decides whether RENS/RINS run at all, silently and irreproducibly.
- **Never mutate HiGHS solver state.** No `const_cast` on `HighsOptions`, no overriding or restoring options, and no writing an upstream `HighsMipSolverData` counter outside `src/effort_ledger`.
- Beside running B&B, only the solving thread calls `trySolution` or reads `mipdata` or `model_`. A long-lived thread queues through `LongLivedSink` and the drain installs; it reads the presolved arrays only through the slots' view, frozen until `performRestart` joins it (`long_lived_owner.h`).
- **The headers the patch includes into HiGHS's own sources (`fpr_lp.h`, `mode_dispatch.h`, `long_lived.h`, `early_heuristics.h`) stay C++11, with everything they include**: HiGHS compiles its sources at C++11, not this project's C++23. What needs more goes in a header of its own, as `fpr_lp_arms.h` does.
