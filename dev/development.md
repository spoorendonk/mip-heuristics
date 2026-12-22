# Development

Building, testing and working on the code: CMake, the tests, the workflow, the documentation site, the Python package and the GPU build.

## Code Navigation

Prefer narrow queries over full-file reads:

1. **LSP** for symbol questions — `goToDefinition`, `hover`, `documentSymbol`, `workspaceSymbol`. Use before `Read`.
2. **Grep** with `-n` and a small `head_limit` (start at 20); raise only if inconclusive.
3. **Read** with `offset`/`limit` for a slice around the hit. Full-file `Read` is fine under ~200 lines or when structure matters.

Know the symbol → LSP. Know a string, not its location → Grep. Full-file Read is the last mile. This is a preference, not a prohibition: shelling out to `grep`/`rg` is fine when the built-in can't do the job (filtering a pipe like `git log | grep`, or a session without the `Grep` tool). What matters is bounding output, not which binary produces it.

Setup: install `clangd-lsp@claude-plugins-official` plus `clangd` (`apt install clangd`, or from LLVM). `.clangd` points at `build/compile_commands.json`, produced by `CMAKE_EXPORT_COMPILE_COMMANDS ON`.


## CMake

- `set(CMAKE_EXPORT_COMPILE_COMMANDS ON)` for clang-tidy.
- Use FetchContent for dependencies.
- A single root `CMakeLists.txt`, with modules in `cmake/`; per-directory files would only add indirection.
- `-Werror=unused-result` and `-Werror=switch` go on every library and test target of ours and stay off HiGHS's.
- Keep path-valued defines off target-wide compile definitions, or ccache misses across worktrees (*Development Workflow*, below).
- **Consumable as a subproject.** `highs` and `mip_heuristics_core` are the consumer-facing targets, and a parent's `FetchContent` / `add_subdirectory` gets no tests, lint gates or hooks of ours: tests, Catch2, the bench and docs checks and the lint gates sit behind `MIP_HEURISTICS_BUILD_TESTS` (default `PROJECT_IS_TOP_LEVEL`, via an early `return()` in the root file), hook installation defaults the same way, and `MIP_HEURISTICS_INSTRUMENT` follows `MIP_HEURISTICS_BUILD_TESTS`. HiGHS's own extra targets (`highs-bin`, `highs_extras`, CPack, install rules) still come along — they are upstream's. Consumer-facing targets go **above** that `return()`; anything development-only goes below it. Set HiGHS's switches (`BUILD_TESTING`, `BUILD_SHARED_LIBS`, …) as normal variables, never `CACHE FORCE`, which would overwrite the parent's. A parent's own HiGHS patches go through `MIP_HEURISTICS_EXTRA_HIGHS_PATCHES` (scripts run after ours in the same `PATCH_COMMAND`, each hashed into it, in `cmake/FetchHiGHS.cmake`); empty must leave the patch command byte-identical, and no consumer's patch content lives here.

## Testing (Catch2 v3)

- `TEST_CASE("name", "[tag]")` with `[tag]` filters, in `tests/`. Not GoogleTest.
- Instances come from HiGHS's own `check/instances/` (path injected as the `INSTANCES_DIR` compile definition on `tests/test_paths.cpp` alone); read them through `instances_dir()`. Characterization tests pin known optimal objectives.
- `ctest --progress` collapses the running list and `CMAKE_INSTALL_MESSAGE=LAZY` suppresses install chatter. Don't remove these.
- **`[libstdcxx-stream]` is a reserved tag**: it marks a case that pins what one seed draws. Our engine (`Rng`) is portable, but `std::uniform_int_distribution` and `std::shuffle` over it are implementation-defined, and libc++ draws other values (`uniform_real` and `bernoulli` agree). Where the standard library is libc++ (configure's `MIP_HEURISTICS_LIBCXX`, i.e. macOS), `CMakeLists.txt` appends `~[libstdcxx-stream]` to every `TEST_SPEC`; with libstdc++ (Linux, the gate) nothing is left out. Tag a case only for that reason, never for a failure that a different seed would not explain: FJ finding nothing on egout under arm64 was FMA contraction, fixed by `-ffp-contract=off` on our targets, not a tag.
- **Building on macOS** (Apple clang, libc++) needs `brew install cmake coreutils doxygen` (ccache optional) and uv, then `uv sync`. coreutils is there for `nproc`, which macOS does not ship: the gate's blocks, which the pre-push hook runs, and the README's build lines take their job count from `nproc`, and on Linux the hook pins the local CI to `hooks.localCiCpus` with taskset, which `nproc` follows and `getconf` would not, so don't replace it. The build works, with two things skipped there and nowhere else: those cases, and `core_boundary`, since upstream unity-builds `libhighs` on Apple and it reads the archive by source-named member. Our targets build with `-ffp-contract=off` (a no-op on baseline x86-64), so arm64 rounds as Linux does. The tidy gate sets `SDKROOT` from `xcrun` itself, since the pinned PyPI clang-tidy finds no SDK on its own. Linux stays the platform the gate is written for.
- **`[serial]` is a reserved tag**, and it is the *last* resort for a timing-dependent test. `CMakeLists.txt` registers the tagged cases through their own `catch_discover_tests` call carrying `TEST_SPEC "[serial]"` and `PROPERTIES RUN_SERIAL TRUE`, beside a second call taking `TEST_SPEC "~[serial]"` for everything else; the two specs must partition the suite exactly (verify with `ctest -N | wc -l` and a `uniq -d` over the names). Give each call its own `TEST_LIST` name.

  Order of preference when a test flakes under `ctest -j$(nproc)`: **(1) take the clock out of the fixture** — e.g. HiGHS's free-format MPS reader spends `time_limit` as its own *parse* budget, so write the option *after* `readModel`, as `build_bare_mipsolver` in `tests/test_common.h` does; **(2) assert the mechanism** — a one-sided effort bound like `effort < attempt_cap` only gets easier under starvation, so it needs nothing; **(3) only then tag it**, for a wait nothing in the code can bound. **The load-safety of an effort bound is a property of its *shape*, not of the quantity it names**: a *differential* form such as `effort(T) < effort(5T)` is two-sided and fails if the longer run is descheduled harder, so it is a (3) case even though it is an effort assertion. Prefer recording the fact the comparison infers: `tests/test_deadline.cpp`'s `require_clock_bound` used that form to certify a dispatch clock-bound, and now asserts the `[Heur] stopped_by=deadline` the runner records (#303), which is (2).

  **Never widen a constant** to stop a flake — a tuned threshold is the same test with a longer fuse. `RUN_SERIAL`, not `RESOURCE_LOCK`: these need an unloaded machine, not mutual exclusion, and neither excludes load from outside ctest, which is why (1) and (2) beat (3) whenever available.

## Development Workflow

```
plan (non-trivial) → implement → test → /code-review → push to main
```

Nothing formats on save or at commit. `pre-commit` (wcp's) only **checks**: `clang-format --dry-run -Werror` over every tracked C/C++ file, against the major version `.clang-format-version` pins, plus `ruff format --check`, `ruff check` and `mypy` through `uv run`, each skipped loudly when it cannot run. It rewrites nothing and runs no tests, so format before committing:

```
.venv/bin/clang-format -i <files>                       # normalize in place
.venv/bin/clang-format --dry-run --Werror <files>       # check only, non-zero if unformatted
```

**Use the venv's clang tools, not PATH.** The pinned 22.1.8 pair lives in `.venv/bin`, which is the exact path `cmake/Lint.cmake` searches; a different major version formats differently and fails the `clang_format` ctest gate. Both hooks put the main checkout's `.venv/bin` first on PATH for the same reason. `pyproject.toml`'s `[project]` is the Python package (below, *Python package*), but uv never builds it (`package = false`): `uv sync` installs the toolchain and the package's runtime dependency, it carries `requires-python`, so the committed `uv.lock` is the same on every interpreter, and the dev dependency group is the whole Python toolchain. mypy reads `[tool.mypy]`, which names `bench`, `cmake` and `python` and excludes the build trees, whose `_deps` hold HiGHS's and Catch2's own Python; the weekly GitHub run repeats the check.

The hooks are wcp's, in `.githooks/` (AGENTS.md, Git, Hooks and the Review Receipt), plain shell that calls no wcp. `pre-push` carries this project's own edit, the Markdown that counts as code (AGENTS.md, README.md, `dev/options.md` and everything under `docs/`): never replace it with wcp's copy whole (`wcp init --force`). The hooks' and AGENTS.md's `wcp:` lines stay, because `wcp doctor` (read-only; run it after a pull or before editing either) reads them to tell an edit from an old version. `cmake -B build` also points `core.hooksPath` at them (option `MIP_HEURISTICS_INSTALL_GIT_HOOKS`, ON as the top-level project), leaving an existing `.githooks` value alone and warning rather than clobbering a hooksPath someone else set. `.claude/` is gitignored and not part of the published artifact; `wcp init` writes its permission rules and statusline. A new Claude Code hook must read its file path and command from the hook JSON **on stdin**, never `$CLAUDE_FILE_PATH` (unset by Claude Code — a hook reading it no-ops silently rather than failing). The clang-format and clang-tidy gates deliberately live outside the hooks, as ctest tests labelled `lint` (also run by the weekly GitHub check-up), so a fresh clone still runs them.

**A push is a clean build and the full suite, in a fresh worktree** under `~/.cache/local-ci`, not in this checkout: it leaves `build/` alone, so pushing during a benchmark no longer deletes the binary under it, but it does load the machine for the length of a HiGHS build. On a shared machine take the lock and cap it: `xk lock -- git push ...`, with `git config hooks.localCiCpus 0-3` in the clone so `-j"$(nproc)"` follows the pin. xk runs on Linux only and refuses on macOS, where the push is the same line without `xk lock --`. ccache makes the second worktree's build cheap only because no compile command carries a worktree-specific path: the user-level `base_dir` rewrites path *arguments*, not `-D` values, so `INSTANCES_DIR` is defined only on `tests/test_paths.cpp` and read through `instances_dir()`. Keep new path-valued defines off target-wide compile definitions.

**The local gates are the gate**: `pre-commit` for formatting, ruff and mypy (a `--no-verify` commit skips them, which is why it is forbidden), the pre-push run for the build and the whole ctest suite, pytest included. GitHub Actions (`ci.yml`) is a weekly check-up — `schedule` once a week plus manual `workflow_dispatch`, no `push` or `pull_request` trigger — and nothing waits on it. A red weekly run is a bug to file, not a block on landing. GitHub disables a schedule after 60 days without repository activity; re-enable it with `gh workflow enable ci.yml`.


## Build Commands

```bash
# Dev tools, once per checkout: pyproject.toml's dev group (the pinned clang
# pair, ruff, mypy, pytest) into `.venv`.  `.venv/bin` is the exact path
# cmake/Lint.cmake searches; without it the gates are never registered and
# ctest reports green having linted nothing.  pytest must be there too — the
# root CMakeLists prefers `.venv/bin/python`, so a venv without it unregisters
# `bench_python_tests` rather than falling back to the system interpreter.
# pre-commit's `uv run` installs the same group, so the hook and the setup
# cannot disagree; a venv made with pip instead is one `uv run` may rebuild.
uv sync

# Configure (from repo root)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_REQUIRE_LINT=ON

# Build
cmake --build build -j$(nproc)

# Run all tests, lint gates included
cd build && ctest --output-on-failure

# Fast inner loop: everything except the two lint gates
cd build && ctest -LE 'lint|python' --output-on-failure

# Run a single test by name
cd build && ctest -R "execution-mode: flugpl objective" --output-on-failure

# Run tests matching a Catch2 tag
cd build && ./mip_heuristics_tests "[mode-matrix]"
```

The first build fetches and compiles HiGHS via FetchContent, which dominates it. Two things keep the *clean* rebuild that `pre-push` forces cheap:

- **ccache**, wired in `CMakeLists.txt` **ahead of** `include(cmake/FetchHiGHS.cmake)` so HiGHS's own targets inherit the launcher — a target reads the property at creation, so setting it afterwards would cache our four object files and miss the tree worth caching. It does not weaken the clean-rebuild guarantee, because ccache keys on source content and a differently-patched tree misses. `-DMIP_HEURISTICS_CCACHE=OFF` opts out; a missing ccache is a status message, not an error. The launcher does **not** appear in `compile_commands.json`, so `cmake/clang_tidy_gate.py` and `.clangd` are unaffected — re-check that if the CMake version moves.
- **`GIT_SHALLOW ON`** on both `FetchContent_Declare` calls. One visible consequence: git sizes its abbreviated hash by object count, so a shallow tree's banner reads `Githash 04024d70` where a full clone reads `04024d701f` — the same commit at a different width. `same_build` in `check_vanilla_equivalence.py` compares the hash by prefix and `normalize_log` masks its width; `make_archive.py` records one hash per config. **Do not "tighten" either into an equality check.**

**The lint gates are ctest tests**, labelled `lint`: `clang_format` and `clang_tidy`, registered by `cmake/Lint.cmake` over `src/` and `tests/` only. They add roughly 30 s to a full `ctest` run — `ctest -LE 'lint|python'` is the fast loop while iterating, and the full suite is the gate. `MIP_HEURISTICS_REQUIRE_LINT=ON` turns a missing tool or a wrong major version into a *configure* failure instead of a warning that scrolls past; CI sets it, and so should you, because the default failure mode is silent. Tool versions are part of the contract: clang-format's output changes between major releases, so the pinned 22.1.8 pair from PyPI is what the gate is written against. clang-tidy's own exit status is unusable here — HiGHS's `HighsMipWorker.h` contains a construct clang rejects as a parse error and GCC accepts — so `cmake/clang_tidy_gate.py` wraps it and judges first-party diagnostics itself. **Never work around a tidy finding by widening that wrapper's filter.**


## Documentation site

The site at <https://spoorendonk.dk/mip-heuristics/> is built with Sphinx (MyST, the Furo theme) from `docs/`: `docs/index.md` pulls in the README from its `<!-- docs:start -->` line, after the title and before the subtitle and badges, so the site shows the badges but not the title twice; between `<!-- figure:start -->` and `<!-- figure:end -->` it puts its own light and dark figure in place of the README's `<picture>`, whose relative paths do not resolve on the site, so a README edit keeps those three markers. Next to it are the other `docs/*.md` but `docs/README.md` (the source papers, which stays a page of the repository), and a C++ reference, the Doxygen XML of the four headers a caller of `mip_heuristics_core` includes, rendered by Breathe. It also writes `llms.txt` and `llms-full.txt`. Build it with `doxygen` on PATH:

```bash
uv run --only-group docs sphinx-build -W -b html docs build/docs/html
```

`-W` turns warnings into errors; the build is warning-free. `--only-group docs` installs the Sphinx packages into the venv without building anything.

### Writing rules

- **Every page under `docs/` and the README read as finished at the commit, and stay short** (bullets, tables, near one-liners; each fact once): no issue or PR numbers, no commit hashes (release tags only), no development status. Every code fence names its language. The README never mentions agents or LLMs. History goes to `CHANGELOG.md` and the issues, contributor detail to `dev/`. Update the page when the behaviour it describes moves.
- Option descriptions live in `_patch_options` in `apply_patch.cmake` and read as finished text too. A new option also needs its table in `GROUPS` in `bench/options_doc.py`.
- `docs/cpp.md`'s `GIT_TAG` is the latest release (`docs_cpp_pin`).

### Generated numbers and tables

**Every number from runs is written by a committed script** from committed per-run rows (`bench/headline/`, `bench/hard25/`, `bench/ablation_fprlp/`) and checked by a ctest. Only setup facts and code constants are typed by hand. Regenerate, never edit by hand:

| Content (its ctest) | Command |
|---|---|
| `docs/options.md` (`options_doc`) | `.venv/bin/python bench/options_doc.py --dump build/options_dump --doc docs/options.md --patch third_party/highs_patch/apply_patch.cmake --write` |
| results tables, README and `docs/results.md` (`results_tables`) | `.venv/bin/python bench/analyze_results.py --check README.md docs/results.md --write` |
| figure alt text, README and `docs/index.md` (`figure_numbers`) | `.venv/bin/python docs/figures/make_figure.py check --write README.md docs/index.md` |
| numbers in `docs/method.md` (`method_numbers`) | `.venv/bin/python bench/method_numbers.py --write` |

### What each page holds

| Page | Holds |
|---|---|
| `README.md` | the landing page, ~150 lines: problem, method, the results table, usage, citing. The link card in `docs/conf.py` reads its figure's alt text. |
| `docs/quickref.md` | Terminal (every command once), Python and C++ blocks, and bullets for the output lines and exit status only |
| `docs/options.md` | a short intro and the patch's options as the solver writes them, one table per heuristic |
| `docs/results.md` | setup, known issues, the tables, the reproduce commands; the hard-25 table leads here and in the README |
| `docs/method.md` | short math and `{pcode}` pseudocode per heuristic, and the feature table; its run numbers sit between `<!-- num:NAME -->` markers |
| `docs/cpp.md` | the CMake use and the core's API |

### Rendering, the gate and publishing

The pseudocode is sphinxcontrib-pseudocode with MathJax 3 and pseudocode.js vendored in `docs/_static/`; `-W` misses a block that fails to typeset, so look at the page. `bench/ablation_fprlp/runs.csv`, behind the Method page's numbers, is written by `bench/analyze_ablation_c.py rows`.

The gate keeps it warning-free: the ctest test `docs_build` (label `docs`) runs the same build, into the build directory's `docs/html`, when configure finds `doxygen` and the venv's Python has the `docs` group, and a push changing the README or a file under `docs/` runs the gate. Without either, configure warns and the test is not registered, so on a host without doxygen the gate skips the site: build it by hand, on a host that has doxygen, before landing a docs change. On macOS `brew install doxygen` is enough; `uv sync` installs the `docs` group beside `dev`. A README link to a repository file that is not a page is an absolute GitHub URL, since the site has no copy of it; a relative one fails the build.

The `docs` workflow (`.github/workflows/docs.yml`) builds and deploys the site to GitHub Pages; it runs on a push to `main` that changes what the site is built from (`docs/`, the README, the documented headers, `pyproject.toml` and `uv.lock`, or the workflow itself), on a release tag (`v` and a digit, `v[0-9]*`), or by hand (`gh workflow run docs.yml`). Pages is set to deploy from Actions, and the repository's `github-pages` environment allows `main` and tags matching `v*`: GitHub creates it allowing the default branch only, so without the tag rule a release-tag run builds and its deploy is refused. It only builds and deploys, runs no tests, and never runs on another branch or a pull request: the local gate stays the CI. A header added to `CPP_HEADERS` in `docs/conf.py` goes into the workflow's `paths` too. The sidebar and `llms.txt` name the version the site was built from, read from `git describe` over the release tags: the tag for a tag deploy, or `main (after v0.1.11, abc1234)` for a build from main.


## Python package

`pip install .` (or the git URL, README *Use from Python*) builds the root `CMakeLists.txt` through scikit-build-core with `MIP_HEURISTICS_PYTHON=ON` and the tests and hook installation off (`[tool.scikit-build.cmake.define]` in `pyproject.toml`). The switch, in `cmake/FetchHiGHS.cmake`, sets upstream's `HIPO_PYTHON` so HiGHS adds `highspy/`, turns PIC on for our objects, and refuses `MIP_HEURISTICS_CUDA`; `cmake/Python.cmake` installs highspy's Python files, its stubs (with `highspy.` respelled `mip_heuristics.`) and `_core` into `mip_heuristics/`, under the one install component the wheel takes, and fails the configure if a HiGHS bump changes highspy's file list. `python/mip_heuristics/options.py` joins them through `wheel.packages`. The version is `git describe`'s, via setuptools-scm.

To try it by hand, run `pip install .` in a venv of your own, then `python -c "import mip_heuristics.options as o; print(o.heuristic_options())"`.

The ctest test `python_package` (label `python`) is the smoke test: `python/tests/run_package_smoke.py` makes a clean venv under the build directory, `pip install`s the source tree into it, which fetches, patches and builds HiGHS a second time, and runs `python/tests/test_python_package.py` there. It adds a HiGHS build to the gate, holding 4 of ctest's slots and capping its build at 4 jobs (`CMAKE_BUILD_PARALLEL_LEVEL`) so it does not starve the timing-sensitive tests beside it; `ctest -LE 'lint|python'` leaves it out of a fast loop. Configure skips it with a warning when the Python it would use has no `venv`/`ensurepip`. The wheel carries HiGHS's `LICENSE.txt` (as `HIGHS_LICENSE.txt`) and `THIRD_PARTY_NOTICES.md` beside this repository's licence, since `_core` contains HiGHS.

The command line has its own smoke test, the ctest test `cli_smoke` (`cmake/cli_smoke.cmake`, run with `cmake -P`, so no Python is needed). It runs the build's `highs` (upstream's `highs-bin`) on `egout` as the README's Usage does: bare, which must print the patch's line third in the log header; with an options file asking only for the `[Heur]` trace, which must show FJ, FPR and LocalMIP running in presolve; and with README's own options file (FJ and LocalMIP off) plus the trace, which must show FPR alone. Every run must solve to optimality. A tree with no `highs-bin` (`MIP_HEURISTICS_PYTHON` on, which sets upstream's `HIPO_PYTHON`, or `BUILD_CXX_EXE` off) does not register it, and configure warns. The wheel ships no `highs` executable, so a pip user has the Python API but not this command.


## GPU build

GPU acceleration: `-DMIP_HEURISTICS_CUDA=ON` enables CUDA for the PDLP solver used by Scylla. It **requires `CUDA_HOME`** to be exported (HiGHS's `FindCUDAConf.cmake` derives `CMAKE_CUDA_PATH` from it and uses that for the cudart/cublas/cusparse `find_library` hints and for HiGHS's CUDA include directory), and it **fails the configure** if nvcc or `CUDA_HOME` are missing, or if the `HConfig.h` HiGHS generates doesn't come out GPU-enabled — it does *not* fall back to CPU. That's deliberate: GPU vs CPU is a compile-time `#ifdef CUPDLP_CPU` in HiGHS's `CupdlpWrapper.cpp` with no runtime override, so a silent fallback yields a CPU binary indistinguishable from a GPU one at the command line. Build GPU into a separate tree (`cmake -B build-gpu -DMIP_HEURISTICS_CUDA=ON`) and confirm with `ldd build-gpu/bin/highs | grep -E 'cudart|cublas|cusparse'`. Omit the flag for a CPU build.

The same flag builds the GPU feasibility jump's device code (#210): the `mip_heuristics_gpu` OBJECT target, `src/gpu/*.cu`, injected into `highs` like the adapter. Its pieces split by what they need:

- **Host half in the core.** Whatever needs no CUDA header (`src/gpu/host_model.cpp`, which turns a `ProblemView` into the POD `GridModelData`, its columns as `FjWorker` feeds `addVar`) is plain C++ in `mip_heuristics_core`, built, tested and clang-tidied in every tree.
- **Device half in `.cu`.** Only code that needs `cuda_runtime.h` is a `.cu` file, and it includes nothing C++23: `gpu_fj_model.h` and the grid climber's `grid_climber.h` (#317; its `device_bytes` is inline host arithmetic, tested in every tree) and `grid_model.h` (#389) are its whole interface (`device_internal.cuh` is shared between the `.cu` files only, and `grid_internal.cuh` between the grid climber's). `.cu` files are clang-formatted but not clang-tidied (nvcc's flags and the CUDA SDK are outside what the pinned clang-tidy parses), so nvcc's own warnings are errors there (`--Werror=all-warnings`, and the host compiler's through `-Xcompiler=-Wall,-Wextra,-Werror`). `--fmad=false` is the device side of `-ffp-contract=off`, so device arithmetic stays bitwise the host's (`[gpu]` tests compare them).
- **Toolkit.** The grid climber's conditional graph nodes (`periodic_if_due`, #426) are written against CUDA 13's graph API (13.3 here): 12.x spells `cudaGraphAddNode`, `cudaStreamGetCaptureInfo` and `cudaStreamUpdateCaptureDependencies` without edge data. The configure refuses an older toolkit.
- **Architectures.** `MIP_HEURISTICS_CUDA_ARCHITECTURES` (default `native`, the building machine's GPU) sets the device code's targets; pass a list such as `86` to build for another machine. HiGHS's cuPDLP sets its own.
- **Tests.** Device cases are tagged `[gpu]`, compiled only under `MIP_HEURISTICS_HAS_GPU_FJ` (defined on the test target in a GPU tree), registered `RUN_SERIAL` by their own `catch_discover_tests` call, and fail rather than skip without a usable device. A case also tagged `[no-device]` wants none: a call of its own runs it with `CUDA_VISIBLE_DEVICES` empty, and outside ctest it skips. Every other partition sees the device (PDLP is cuPDLP-C on it), and where CUDA finds one the long-lived defaults are the GPU FJ race, so a case outside `[gpu]` that solves with FJ pins the CPU ones (`cpu_long_lived_defaults`; the shared solve helpers do it before their `configure`). The test binary's listener (`test_gpu_warmup.cpp`) refuses a case outside `[gpu]` that starts the race, ending the run non-zero with its name.

**Pre-push builds only the CPU tree**, so nothing GPU-side gates a push by itself. A commit that touches `src/gpu/`, a `.cu`/`.cuh` file or the `MIP_HEURISTICS_CUDA` CMake runs the GPU tree's full suite before review, and says so in its commit body:

    export CUDA_HOME=/usr/local/cuda
    xk lock -- cmake -B build-gpu -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_CUDA=ON -DMIP_HEURISTICS_REQUIRE_LINT=ON
    xk lock -- cmake --build build-gpu -j4
    xk lock -- ctest --test-dir build-gpu --output-on-failure -j4
    ldd build-gpu/bin/highs | grep cudart

That suite tidies the `[gpu]` cases, which a CPU tree compiles out.

## Build Options

| Flag | Default | Description |
|------|---------|-------------|
| `-DCMAKE_BUILD_TYPE=Release` | — | Optimized build. The heuristics are unusable at `-O0`. |
| `-DMIP_HEURISTICS_REQUIRE_LINT=ON` | `OFF` | Turn a missing or wrong-major-version clang tool into a **configure failure** instead of a warning. CI sets it; so should you — the default failure mode is a gate that silently checks nothing. |
| `-DMIP_HEURISTICS_INSTRUMENT=OFF` | follows `MIP_HEURISTICS_BUILD_TESTS` | Compile out the LocalMIP warm-start and deadline-poll counters. They are read by five tests, so on a fresh cache they are on wherever the tests are built and off as a subproject; turn them off at top level only when measuring their overhead in a production build. |
| `-DMIP_HEURISTICS_BUILD_TESTS=ON` | top-level only | Build and register the Catch2 suite, the bench and docs checks and the lint gates. On when this is the top-level project, off as a subproject. |
| `-DMIP_HEURISTICS_INSTALL_GIT_HOOKS=OFF` | top-level only | Leave this checkout's `core.hooksPath` alone. On when this is the top-level project, off as a subproject. |
| `-DMIP_HEURISTICS_CUDA=ON` | `OFF` | Build the GPU tree: HiGHS's cuPDLP GPU backend, which Scylla's PDLP uses, and the GPU FeasibilityJump that `mip_heuristic_fj_gpu` races. Requires `CUDA_HOME` exported; **fails the configure** rather than falling back to CPU. See [GPU build](#gpu-build). |
| `-DMIP_HEURISTICS_CUDA_ARCHITECTURES=<list>` | `native` | The GPU FJ device code's targets, in a `MIP_HEURISTICS_CUDA` build: `native` is the building machine's GPU; pass a list such as `86` to build for another. HiGHS's cuPDLP sets its own. |
| `-DMIP_HEURISTICS_EXTRA_HIGHS_PATCHES=<a.cmake;b.cmake>` | empty | A parent project's own HiGHS patch scripts (absolute paths), run in list order after the built-in patch in the same fetch patch step, each as `cmake -DSOURCE_DIR=<HiGHS tree> -DPATCH_SCRIPT_SHA=<its SHA-256> -P <script>`. See [As a subproject](#as-a-subproject). |

## As a subproject

A parent project can pull this in with `FetchContent` (or `add_subdirectory`) and link the patched HiGHS library:

```cmake
include(FetchContent)
FetchContent_Declare(mip_heuristics
    GIT_REPOSITORY https://github.com/spoorendonk/mip-heuristics.git
    GIT_TAG        <commit>)
FetchContent_MakeAvailable(mip_heuristics)

target_link_libraries(my_solver PRIVATE highs)
```

`highs` (alias `highs::highs`) is the consumer-facing target: HiGHS v1.16.1 with the patch applied and the heuristics' objects compiled into it — both the core and the HiGHS adapter — built static. Installed, it links on its own: `pkg-config --libs highs` or a plain `-lhighs` needs nothing else of ours. Its interface carries HiGHS's include directories, so `#include "Highs.h"` works as is. As a subproject this project registers nothing of its own: no tests, bench or lint checks in the parent's ctest, no `lint` target, the fetched checkout's git hooks config left alone, and the instrumentation counters compiled out. HiGHS's own extra targets still come along as upstream defines them (`highs-bin`, the `highs_extras` library, CPack and install rules). `BUILD_TESTING`, `BUILD_SHARED_LIBS` and the other HiGHS switches are set only in this project's scope, so the parent's own values stand.

`mip_heuristics_core` is the heuristics without the solver: FJ, LocalMIP and FPR's search, the solution pool and the runner scaffold, which need no `HighsMipSolver`. Link it to run those workers on your own threads, on a model you own (for example one read with `Highs::readModel`): `make_problem(const HighsLp&, ProblemStorage&, feastol, epsilon)` in `heuristic_context.h` builds the view they search, or says why it cannot (a malformed model, one infeasible on its face, or a semi-continuous or semi-integer column), rounding integer bounds inward on the way, and a `SolutionSink` subclass receives what they find. To keep one FJ or LocalMIP worker running on a thread you own until you stop it, call `fj::run_until_stopped` or `local_mip::run_until_stopped` with a stop flag in the `ExecutionContext`, a budget from `make_until_stopped_budget`, and an optional `RestartSource` that a stalled worker restarts from before the sink's own pool (contract in `heuristic_context.h`); for FJ, setting the budget's `fj_stall_ends_run` instead ends the run once FJ makes no progress on violations or objective for the worker's patience, one run as in SCIP's feasjump but with HiGHS's own FJ stall rule (any new fewest violated rows restarts it), read at FJ's 500000-effort callback, so no run stalls before 500000 effort units in; for LocalMIP, `local_mip_stall_ends_run` does the same with SCIP localsearch's rule, ending the run once LocalMIP has neither moved the incumbent nor cut its violated rows by 10% for the worker's patience (once a worker is feasible, only the objective counts). The view is always in minimisation form, so for a maximisation model every objective reported is the negated original, offset included. Linking it also links `highs`. Installed (`cmake --install`), it is `highs::mip_heuristics_core` beside `highs::highs` in HiGHS's own `find_package(highs)` package, with its headers under `include/mip_heuristics` (outside CMake, add that directory to the include path and link `-lhighs`, which carries the same objects).

A parent that needs HiGHS changes of its own layers them with `MIP_HEURISTICS_EXTRA_HIGHS_PATCHES`, a list of absolute paths to `.cmake` scripts. They run in list order after this project's patch, inside the same FetchContent patch step, each invoked as `cmake -DSOURCE_DIR=<HiGHS source tree> -DPATCH_SCRIPT_SHA=<its SHA-256> -P <script>`; a failing script fails the configure, and empty list elements are skipped. Each script's SHA-256 is part of the stamped patch command, so editing one re-runs the whole patch step (ours first, then the list). Each script owns its own idempotency and version guard, as `third_party/highs_patch/apply_patch.cmake` does: the step re-runs on an already patched tree. Only the listed file is hashed, not files it includes. Removing or reordering a script does not undo what it already did to the tree; that takes a clean rebuild (delete the build directory). Unset, the patch command is exactly the built-in one. Patching the fetched tree any other way, from outside the patch step, races FetchContent's patch stamp.

Set any of the options above in the parent before `FetchContent_MakeAvailable`. `set(MIP_HEURISTICS_BUILD_TESTS ON)` builds the suite and, on a fresh cache, defaults the counters on, since the tests read them; in an existing build tree also set `MIP_HEURISTICS_INSTRUMENT=ON`, or those tests skip. ctest only picks the tests up if the parent itself enables testing, with `include(CTest)` or `enable_testing()`.

## Tests

```bash
# Once per checkout — pyproject.toml's dev group into `.venv`, whose `bin`
# is the exact path the lint gates search.
uv sync

ctest --test-dir build --output-on-failure -j$(nproc)                     # everything
ctest --test-dir build -LE 'lint|python' --output-on-failure              # fast loop
ctest --test-dir build -R "execution-mode: flugpl objective" --output-on-failure
./build/mip_heuristics_tests "[mode-matrix]"                              # Catch2 tag
```

Catch2 v3. Characterization tests verify known-optimal objectives against MIPLIB instances bundled with HiGHS.

The benchmark harness has its own Python suite, registered in ctest as `bench_python_tests` and runnable directly:

```bash
.venv/bin/python -m pytest bench
.venv/bin/ruff check bench cmake
```

`clang-format` and `clang-tidy` run over `src/` and `tests/` as ctest tests labelled `lint`, adding roughly 30 s to a full run — hence `ctest -LE 'lint|python'` while iterating (`python` is the package's smoke test, a second HiGHS build). Without the venv above they are **not registered at all** and `ctest` reports green having linted nothing, which is what `-DMIP_HEURISTICS_REQUIRE_LINT=ON` exists to prevent. The versions above are part of the contract: clang-format's output changes between major releases, so a different major fails the gate.

Git hooks live in `.githooks/`, installed by [wcp](https://github.com/spoorendonk/wcp) (Conventional Commits on `commit-msg`; a clang-format and ruff check on `pre-commit`; linear history, a review receipt, then a clean build and the full suite in a fresh worktree on `pre-push`). `cmake -B build` points `core.hooksPath` at them when this is the top-level project; by hand it is `git config core.hooksPath .githooks`.
