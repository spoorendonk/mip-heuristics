<!-- wcp: CLAUDE.md base=45f6a643367b type=cpp-python -->
# Project: mip-heuristics

MIP primal heuristics (FJ, FPR, LocalMIP, Scylla, ruin-and-repair, recombination, `fpr_lp`) compiled into HiGHS, which is fetched at build time and patched. They run around presolve, at dive time and, long-lived, beside B&B.

This file holds what every session needs. **Read the matching doc before changing the code it covers**; its rules bind as this file's do:

| Doc | Covers |
|---|---|
| `dev/internals.md` | integration model and core boundary; bumping the HiGHS tag (silently rejected option names); each heuristic; dispatch and its threading rules; `contested_pdlp`; shared utilities |
| `dev/options.md` | the patch's HiGHS options; patience; the wall-clock deadline; `[Sequential]` / `[Heur]` / `[HeurSol]`; what a micro-optimization is priced against; every tunable `constexpr` |
| `dev/benchmarking.md` | `mipfeas`, the vanilla baseline, killed runs, configs, tuning subsets, the release archive, reproducibility |
| `dev/development.md` | the long form of the CMake, test, hook and build rules; the documentation site and what each page holds; the Python package; the GPU build |
| `docs/quickref.md` | using the solver rather than working on it |

Issues, reviews, pushing, scratch and runs follow wcp's shared and group rules where wcp is installed.

## Build & Test

`.githooks/pre-push` runs the three tagged blocks as the local CI, in a fresh worktree at the pushed commit. They are the one definition of a full run: keep them executable as written, and keep the tags.

```clean
rm -rf build
```

```build
cmake -B build -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_REQUIRE_LINT=ON && cmake --build build -j"$(nproc)"
```

```test
ctest --test-dir build --output-on-failure -j"$(nproc)"
```

By hand, after `uv sync` (the pinned dev tools and the docs group, into `.venv`):

```bash
ctest --test-dir build -LE 'lint|python' --output-on-failure      # fast loop
ctest --test-dir build -R "execution-mode: flugpl objective"      # one test by name
./build/mip_heuristics_tests "[mode-matrix]"                      # one Catch2 tag
./build/bin/highs build/_deps/highs-src/check/instances/egout.mps # objective 568.1007; the patch's line is third in the header
.venv/bin/clang-format -i <files>                                 # nothing formats on save or at commit
```

- On a shared machine, builds, the suite and pushes take the lock (`xk lock -- CMD`, Linux only); `git config hooks.localCiCpus 0-3` caps the push's jobs.
- A push skips the local CI only when it changes nothing but `LICENSE`, `.gitignore` and Markdown that no test reads. CLAUDE.md, README.md, `dev/options.md` and everything under `docs/` count as code.
- **Use the venv's clang tools, not PATH**: the pinned 22.1.8 pair is what the gates run, and another major formats differently.
- The lint gates (`clang_format`, `clang_tidy`, label `lint`) are ctest tests over `src/` and `tests/`. Set `MIP_HEURISTICS_REQUIRE_LINT=ON`: the default failure mode is silent, a suite that passes having linted nothing. **Never work around a tidy finding by widening `cmake/clang_tidy_gate.py`'s filter.**
- **A commit touching `src/gpu/`, a `.cu`/`.cuh` file or the CUDA CMake runs the GPU tree's suite before review** and says so in its body; pre-push is CPU-only. Commands: `dev/development.md`, GPU build.
- The gate skips `docs_build` on a host without doxygen: build the site by hand before landing a docs change (`uv run --only-group docs sphinx-build -W -b html docs build/docs/html`).

## Architecture

HiGHS v1.16.1 is patched by `third_party/highs_patch/apply_patch.cmake`. **Bump `PATCH_VERSION` on any change to inserted text and clean-rebuild**: configure a fresh build directory, or delete `build/_deps/highs-src`, `build/_deps/highs-subbuild` and `build/CMakeCache.txt` and re-configure. A warm push worktree (`hooks.localCiWorktree`) must be removed too. Older patch layouts are refused, not upgraded.

- **`mip_heuristics_core`** (STATIC): FJ, LocalMIP, ruin-and-repair, recombination, FPR's search, `SolutionPool`/`SolutionSink`, the runner scaffold and the model view (`heuristic_context.h`). It needs no `HighsMipSolver`; the `core_boundary` test enforces that. A new core file, headers included, goes in the core target's list in `CMakeLists.txt`.
- **`mip_heuristics`** (OBJECT, injected into `highs`): the adapter — `mode_dispatch`, `IncumbentSink`, `long_lived`, `early_heuristics`, `effort_ledger`, `highs_context.h`, FPR's dispatch, `fpr_lp`, Scylla, `ContestedPdlp`.

The presolve chain is FJ → FPR → LocalMIP → Scylla → ruin → recombine (`kChain` in `src/mode_dispatch.cpp`), each on continuous parallel workers; `fpr_lp` runs at dive time inside the RENS/RINS LP-iteration envelope. A heuristic runs only if its `mip_heuristic_<name>_effort` is above zero (FJ also needs upstream's `mip_heuristic_run_feasibility_jump`).

Rules no change may break:

- Workers read `problem.incumbent`, never `mipdata->incumbent`.
- `compute_var_order` and clique-table reads run on the dispatching thread only.
- `terminated()` is for the seat holder only; `past_deadline()` is safe on any thread.
- **The effort ledger is not thread-safe.** Call `charge_presolve` and `charge_dive` from the dispatching thread with every parallel region joined. Charging from a worker corrupts `heuristic_lp_iterations`, which decides whether RENS/RINS run at all, silently and irreproducibly.
- **Never mutate HiGHS solver state.** No `const_cast` on `HighsOptions`, no overriding or restoring options, and no writing an upstream `HighsMipSolverData` counter outside `src/effort_ledger`.
- Beside running B&B, only the solving thread calls `trySolution` or reads `mipdata` or `model_`. A long-lived thread queues through `LongLivedSink` and the drain installs; it reads the presolved arrays only through the slots' view, frozen until `performRestart` joins it (`long_lived_owner.h`).
- Headers inserted into HiGHS's own sources (`fpr_lp.h`, `mode_dispatch.h`, `long_lived.h`) stay C++11.

## C++

- C++23 with modern features (`std::expected`, concepts, ranges, `constexpr`); `#pragma once`; minimal includes, forward-declare where possible.
- Formatting is Google's, **naming is not** (`.clang-tidy` enforces it): functions, locals, parameters and namespaces `lower_case`; classes `CamelCase`; private members with a **trailing** `_`; file-scope, static, class and `constexpr` constants `kCamelCase`; files `snake_case.h`/`.cpp`. Read `.clang-tidy`'s comments before changing a check.
- **Hot loops use flat `std::vector` plus index arrays.** No `std::map`, `std::set`, `std::unordered_*` or `std::list` on a per-attempt or per-step path, and no allocation inside a worker's step loop; `reserve()` known sizes.
- **No O(n) scan** where an incremental structure exists or is cheap to keep: hold an index list beside the flag array and iterate that.
- Pass by `const&` or `std::span`; no vector copies across the runner boundary.
- Profile before micro-optimizing, and price the gain against the presolve chain's ~4% of a solve (`dev/options.md`, Observability). Don't trade speed for "clean code".
- On a complexity warning, split along independent responsibilities, not mechanically. Where the domain is the complexity, say why in a comment and suppress it there.

## CMake

- One root `CMakeLists.txt`, FetchContent for dependencies.
- **Consumable as a subproject.** The consumer-facing targets `highs` and `mip_heuristics_core` go **above** the early `return()` behind `MIP_HEURISTICS_BUILD_TESTS`; anything development-only goes below it. Set HiGHS's switches as normal variables, never `CACHE FORCE`. A parent's HiGHS patches go through `MIP_HEURISTICS_EXTRA_HIGHS_PATCHES`, and empty must leave the patch command byte-identical.
- `-Werror=unused-result` and `-Werror=switch` go on every library and test target of ours and stay off HiGHS's.
- Keep path-valued defines off target-wide compile definitions, or ccache misses across worktrees.
- Don't tighten the HiGHS git-hash comparisons in `bench/` into equality: `GIT_SHALLOW` changes the hash's width.

## Testing

- Catch2 v3, not GoogleTest: `TEST_CASE("name", "[tag]")` in `tests/`. Instances are HiGHS's own `check/instances/`, through `instances_dir()`; characterization tests pin known optimal objectives.
- Keep `ctest --progress` and `CMAKE_INSTALL_MESSAGE=LAZY`.
- **A test that flakes under `ctest -j$(nproc)`**: (1) take the clock out of the fixture; (2) assert the mechanism (a one-sided effort bound needs nothing more); (3) only then tag it `[serial]`, a reserved tag with its own `catch_discover_tests` call and `RUN_SERIAL`, the two specs partitioning the suite exactly. A *differential* effort bound (`effort(T) < effort(5T)`) is two-sided, so it is a (3) case; assert the fact it infers instead (`[Heur] stopped_by=`). **Never widen a constant** to stop a flake.
- `[libstdcxx-stream]`, `[gpu]` and `[no-device]` are reserved tags too: `dev/development.md`.

## Docs

- **Every page under `docs/` and the README read as finished at the commit, and stay short** (bullets, tables, near one-liners; each fact once): no issue or PR numbers, no commit hashes (release tags only), no development status. Every code fence names its language. The README never mentions agents or LLMs. History goes to `CHANGELOG.md` and the issues, contributor detail to `dev/`. Update the page when the behaviour it describes moves.
- **Every number from runs is written by a committed script** from committed per-run rows (`bench/headline/`, `bench/hard25/`, `bench/ablation_fprlp/`) and checked by a ctest. Only setup facts and code constants are typed by hand. Regenerate, never edit by hand:

| Content (its ctest) | Command |
|---|---|
| `docs/options.md` (`options_doc`) | `.venv/bin/python bench/options_doc.py --dump build/options_dump --doc docs/options.md --patch third_party/highs_patch/apply_patch.cmake --write` |
| results tables, README and `docs/results.md` (`results_tables`) | `.venv/bin/python bench/analyze_results.py --check README.md docs/results.md --write` |
| figure alt text, README and `docs/index.md` (`figure_numbers`) | `.venv/bin/python docs/figures/make_figure.py check --write README.md docs/index.md` |
| numbers in `docs/method.md` (`method_numbers`) | `.venv/bin/python bench/method_numbers.py --write` |

- Option descriptions live in `_patch_options` in `apply_patch.cmake` and read as finished text too. A new option also needs its table in `GROUPS` in `bench/options_doc.py`.
- `docs/cpp.md`'s `GIT_TAG` is the latest release (`docs_cpp_pin`).
- **A `CHANGELOG.md` entry is due in the commit that adds or removes a `mip_heuristic_*` option, changes an option's default, or changes what a default run does**: under `## Unreleased`, in `### Added` / `### Changed` / `### Removed`, linking the issues and saying what a default run now does. Measurements stay in the issues.
- `dev/options.md` documents every tunable `constexpr` by symbol, **never by line number**; `docs_parameter_references` fails when a documented constant is renamed.

## Benchmarking

`bench/run_benchmark.py` runs instances, `bench/analyze_results.py` scores them; `dev/benchmarking.md` is the protocol.

- The benchmark is **`mipfeas`** (233 MIPLIB 2017 instances, primal integral); `PLATO` is the results host, not a name for it.
- **Don't pass `--threads`** unless asked: one thread collapses each heuristic to a single worker, which is reproducible but not what the chain does.
- **The vanilla baseline is always a separately built unpatched binary** (`--vanilla-binary`); zeroing every effort is an ablation, never a baseline.
- Never edit a byte of a generated output (instance lists, captured tables).

## Working Rules

- Be terse. Navigate by LSP, then narrow Grep, then sliced Read; bound the output.
- **Follow the agreed plan.** If it should change, or the approach is not working, say so; don't switch silently. Implement everything specified: no TODO placeholders or stubs.
- **Match references exactly** (paper, pseudocode, open source): no early exits, caps or shortcuts that change behaviour, every edge case kept, heuristic approximations only when asked. Where the reference is ambiguous, take a reading, implement it, and record it in a comment beside the code (and in `dev/options.md` if it is a parameter).
- **Verify an API, flag or method exists** before using it; check current docs, not training data. Fix the root cause of a lint or type finding rather than suppressing it.
- **A refactor lowers net LoC.** No new abstraction with exactly one implementor. Delete dead code in the commit that orphans it.
- **When this file let a mistake through, fix it in the same commit.** Keep it to rules and current behaviour, under ~15 KB: detail goes to `dev/`, history to the issue that owns it.

## Git, Hooks and the Review Receipt

Trunk-based, linear history: commit to `main`, push when the local gates pass. A feature branch is optional, cut from an up-to-date `main`, short-lived, rebased or squashed, and deleted after landing. Commits are Conventional Commits, subject ≤72 characters, the why over the what. After a push, close each issue it resolved. GitHub Actions is a weekly check-up nothing waits on.

Code is reviewed before it lands: commit, have one fresh reviewer read the commits, fix, at most two rounds; the last round's fix is confirmed against its findings, not reviewed again. Then, on a clean tree, record the receipt `pre-push` asks for and push it with the commit, by its id:

```sh
sha=$(git rev-parse HEAD)
branch=$(git symbolic-ref --short HEAD)
git update-ref "refs/reviews/$sha" "$sha"
xk lock -- git push --atomic origin "$sha:refs/heads/$branch" "refs/reviews/$sha"   # without `xk lock --` on macOS
```

A later commit needs its own receipt. Never push `HEAD` or a branch name as the source, and commit nothing until the push returns: git resolves a name late, so a commit made meanwhile would land unreviewed.

- `.githooks/` holds the hooks as plain shell that calls no wcp: `commit-msg` (format), `pre-commit` (checks clang-format, ruff and mypy, rewrites nothing), `pre-push` (linear history, receipt, local CI). **A fresh clone is not gated until `cmake -B build` or `wcp init` sets `core.hooksPath`.**
- `pre-push` carries this project's own edit (the Markdown that counts as code): never replace it with wcp's copy whole (`wcp init --force`).
- **Never use `--no-verify`** unless asked. Fix the cause, or change the hook deliberately and commit that.
- The hooks' and this file's `wcp:` lines stay: `wcp doctor` (read-only; run it after a pull or before editing either) reads them to tell an edit from an old version. If `wcp` is not on PATH, say so rather than installing it.
