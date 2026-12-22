<!-- wcp: CLAUDE.md base=45f6a643367b type=cpp-python -->
## Quick reference

From a fresh clone on Linux, with a C++23 compiler, CMake 3.25 or later and uv:

```bash
uv sync  # the pinned clang pair, ruff, mypy, pytest and the docs group, into .venv, before configuring
cmake -B build -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_REQUIRE_LINT=ON  # also points an unset core.hooksPath at .githooks
cmake --build build -j"$(nproc)"  # the first build fetches, patches and compiles HiGHS
ctest --test-dir build --output-on-failure -j"$(nproc)"  # the gate's suite
ctest --test-dir build -LE 'lint|python' --output-on-failure  # fast loop: no lint, no Python package build
ctest --test-dir build -R "execution-mode: flugpl objective"  # one test by name
./build/mip_heuristics_tests "[mode-matrix]"  # one Catch2 tag
./build/bin/highs build/_deps/highs-src/check/instances/egout.mps  # Optimal, primal bound 568.1
.venv/bin/clang-format -i <files>  # nothing formats on save or at commit
```

The `highs` run prints `mip-heuristics patch active` as its log's third line. Options go in an options file (`docs/quickref.md`).

# Project: mip-heuristics

MIP primal heuristics (FJ, FPR, LocalMIP, Scylla, ruin-and-repair, recombination, `fpr_lp`) compiled into HiGHS, which is fetched at build time and patched. They run around presolve, at dive time and, long-lived, beside B&B.

This file holds what every session needs. **Read the matching page before the work it names**; its rules bind as this file's do:

- Before you change anything under `src/` or `third_party/highs_patch/`: `dev/engine-rules.md` (layers, chain order, threading and solver-state rules).
- Before you write C++: `dev/cpp-style.md` (naming, data structures, hot loops).
- Before you change one heuristic, dispatch, `contested_pdlp` or a shared utility, or bump the HiGHS tag: its section of `dev/internals.md`.
- Before you add, rename or retune an option or a tunable `constexpr`, or touch patience, the deadline or the `[Heur]` log lines: its section of `dev/options.md`.
- Before you run, score or archive a benchmark, or edit `bench/`: `dev/benchmarking.md`; `bench/README.md` lists the scripts.
- Before you edit CMake, a test, a hook, the Python package or GPU code: that section of `dev/development.md`.
- Before you edit `docs/`, the README or an option's description: `dev/development.md`, Documentation site.
- To use the solver rather than work on it: `docs/quickref.md`.

Issues, reviews, pushing, scratch and runs follow wcp's shared and group rules where wcp is installed.

## Architecture

`dev/engine-rules.md` has the layers and all the rules. The ones that break silently:

- **Bump `PATCH_VERSION` on any change to the text `apply_patch.cmake` inserts, and clean-rebuild.**
- **The effort ledger is not thread-safe**: charge it from the dispatching thread only, with every parallel region joined.
- **Never mutate HiGHS solver state**: no `const_cast` on `HighsOptions`, no overriding or restoring options, and no writing an upstream `HighsMipSolverData` counter outside `src/effort_ledger`.
- Workers read `problem.incumbent`, never `mipdata->incumbent`. Beside running B&B, only the solving thread calls `trySolution` or reads `mipdata` or `model_`.
- Hot loops use flat `std::vector` plus index arrays: no node-based containers and no allocation inside a worker's step loop, and no O(n) scan where an incremental structure is cheap to keep.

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

- On a shared machine, builds, the suite and pushes take the lock (`xk lock -- CMD`, Linux only); `git config hooks.localCiCpus 0-3` caps the push's jobs.
- A push skips the local CI only when it changes nothing but `LICENSE`, `.gitignore` and Markdown that no test reads. AGENTS.md, README.md, `dev/options.md` and everything under `docs/` count as code.
- **Use the venv's clang tools, not PATH**: another major version than the pinned one formats differently.
- The lint gates are ctest tests (label `lint`) over `src/` and `tests/`. Set `MIP_HEURISTICS_REQUIRE_LINT=ON`: the default failure mode is silent, a suite that passes having linted nothing. **Never work around a tidy finding by widening `cmake/clang_tidy_gate.py`'s filter.**
- **A commit touching `src/gpu/`, a `.cu`/`.cuh` file or the CUDA CMake runs the GPU tree's suite before review** and says so in its body; pre-push is CPU-only. Commands: `dev/development.md`, GPU build.
- The gate skips `docs_build` on a host without doxygen: build the site by hand before landing a docs change.

## Testing

- Catch2 v3, in `tests/`. The reserved tags (`[serial]`, `[libstdcxx-stream]`, `[gpu]`, `[no-device]`) are explained in `dev/development.md`, Testing.
- **A test that flakes under `ctest -j$(nproc)`**: (1) take the clock out of the fixture; (2) assert the mechanism: a one-sided effort bound is safe, a differential one (`effort(T) < effort(5T)`) is not; (3) only then tag it `[serial]`. **Never widen a constant** to stop a flake.

## Docs

- The README and `docs/` read as finished text: no issue numbers, commit hashes or development status. Numbers from runs and the option tables are generated by scripts: never edit them by hand.
- A push to `main` that changes the site's sources publishes the site.
- **A `CHANGELOG.md` entry is due in the commit that adds or removes a `mip_heuristic_*` option, changes an option's default, or changes what a default run does**: under `## Unreleased`, in `### Added` / `### Changed` / `### Removed`, linking the issues and saying what a default run now does. Measurements stay in the issues.

## Benchmarking

- **Don't pass `--threads`** unless asked: one thread collapses each heuristic to a single worker.
- **The vanilla baseline is always a separately built unpatched binary** (`--vanilla-binary`); zeroing every effort is an ablation, never a baseline.
- Never edit a byte of a generated output (instance lists, captured tables).

## Working Rules

- Be terse. Navigate by LSP, then a narrow search, then a sliced read. `dev/options.md`, `dev/internals.md` and `apply_patch.cmake` are 120 to 310 KB each, in paragraphs of several kilobytes: never read one whole.
- **Linux first.** The code must be right on Linux. A macOS-only failure gets a small portable fix. There is no Windows work.
- **Follow the agreed plan.** If it should change, or is not working, say so; don't switch silently. Implement everything specified: no TODO placeholders or stubs.
- **Match references exactly** (paper, pseudocode, open source): no early exits, caps or shortcuts that change behaviour, every edge case kept, heuristic approximations only when asked. Where the reference is ambiguous, take a reading, implement it, and record it in a comment beside the code (and in `dev/options.md` if it is a parameter).
- **Verify an API, flag or method exists** before using it; check current docs, not training data. Fix the root cause of a lint or type finding rather than suppressing it.
- **A refactor lowers net LoC.** No new abstraction with exactly one implementor. Delete dead code in the commit that orphans it.
- **When this file let a mistake through, fix it in the same commit.** Keep it to rules and current behaviour, at most 10,000 bytes: detail goes to `dev/`, history to the issue that owns it. `CLAUDE.md` is a symlink to this file.

## Git, Hooks and the Review Receipt

Trunk-based, linear history: commit to `main`, push when the local gates pass. A feature branch is optional, cut from an up-to-date `main`, short-lived, rebased or squashed, and deleted after landing. Commits are Conventional Commits, subject at most 72 characters, the why over the what. After a push, close each issue it resolved. GitHub Actions is a weekly check-up nothing waits on.

Code is reviewed before it lands: commit, have one fresh reviewer read the commits, fix, at most two rounds; the last round's fix is confirmed against its findings, not reviewed again. Then, on a clean tree, record the receipt `pre-push` asks for and push it with the commit, by its id:

```sh
sha=$(git rev-parse HEAD)
branch=$(git symbolic-ref --short HEAD)
git update-ref "refs/reviews/$sha" "$sha"
xk lock -- git push --atomic origin "$sha:refs/heads/$branch" "refs/reviews/$sha"   # without `xk lock --` on macOS
```

A later commit needs its own receipt. Never push `HEAD` or a branch name as the source, and commit nothing until the push returns: a commit made meanwhile would land unreviewed.

- `.githooks/` holds `commit-msg` (format), `pre-commit` (checks clang-format, ruff and mypy, rewrites nothing) and `pre-push` (linear history, receipt, local CI). **A fresh clone is not gated until `cmake -B build` or `wcp init` sets `core.hooksPath`.**
- **Never use `--no-verify`** unless asked. Fix the cause, or change the hook deliberately and commit that.
- `pre-push` carries this project's own edit: never replace it with wcp's copy whole (`wcp init --force`). Also keep the `wcp:` lines in the hooks and in this file (`dev/development.md`, Development Workflow). If `wcp` is not on PATH, say so rather than installing it.
