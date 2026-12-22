# Results

The `mipfeas` benchmark and its harness; then what this project guarantees
about reproducibility, what it deliberately does not, and how to reproduce
the recorded results.

## Benchmarking

`bench/` has scripts for MIPLIB benchmarks — `run_benchmark.py` runs instances, `analyze_results.py` parses and scores results, and `bench/README.md` lists every script. After a change to the harness, `ctest --test-dir build -R bench_smoke --output-on-failure` runs two bundled instances through it. Run trees are `bench/results*/`, gitignored and per machine; the committed rows and tables are in `bench/headline/`, `bench/hard25/` and `bench/ablation_*/`.

**The benchmark is `mipfeas`, and `PLATO` is not a name for it.** `mipfeas` is 233 instances selected from the MIPLIB 2017 benchmark collection with the known-infeasible ones excluded, scored by the primal integral — Bussieck and Dirkse (GAMS), [*Expanding the Focus: Introducing the mipfeas Benchmark*](https://www.gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/), 17 March 2026, a collaboration including Mittelmann, ZIB and NVIDIA. That post is the citation for the instance set and the metric. **`PLATO` is the hostname of Hans Mittelmann's benchmark server at Arizona State** ([plato.asu.edu](https://plato.asu.edu/bench.html)) — where results are *posted*. It is not an acronym and expands to nothing; university machines are often just named after philosophers. So write `PLATO` only where the results host is genuinely meant, and `mipfeas` for the benchmark, its instance list, its 233, its metric and its protocol. The identifiers follow: the environment variables are `MIPFEAS_*`, the chunked launcher is `bench/run_mipfeas.sh`, the instance list is `bench/instances_mipfeas.txt` and the results tree is `bench/results/mipfeas/`. Two classes of file may carry a `plato` spelling **deliberately**, and neither is a miss to fix: the archived trees under `dist/`, whose manifests record those names, and every **generated output**, which is frozen at the bytes its generator wrote — the instance lists (`instances_tuning.txt`, `instances_confirm*.txt`, `instances_heldout48.txt`, `bench/ablation_effort/*.txt`) and the captured tables (`bench/headline/tables.txt`, `bench/ablation_search/tables*.txt`). **Not one byte of a generated output, comment lines included** — an edit to a *label* is as damaging as an edit to a recorded path. Two reasons. Its header records the invocation that produced it, and rewriting that records a run that never happened. And `make_tuning_set.py`'s `file_digest` hashes a candidate pool's **whole file, comments and all**, so `instances_tuning.txt` pins `bench/ablation_effort/informative.txt` by sha256 — re-wording informative.txt's first line silently breaks that pin, which is the one signal the field exists to raise. Change the generator's string when the wording should move; the file catches up the next time it is genuinely re-derived.

**Where MIPLIB lives.** The collection is **not** at a fixed path: `bench/download_miplib.sh` and `run_benchmark.py --data-dir` share a search path — explicit argument, then `$MIPLIB_DIR`, then `~/data/miplib`, then `/tmp/miplib` — and the first directory holding more than 200 `.mps.gz` files wins. It is 3.5 GB, so it lives once per machine outside every checkout; `/tmp` is probed (an existing copy is reused) but never written to, since it does not survive a reboot. **That search path and its >200 threshold are defined twice, once in bash and once in Python**, and drift between them is silent and expensive — the downloader writes one directory while the benchmark reads another. Three tests in `bench/test_run_benchmark.py` parse the shell script and assert both against the Python constants; keep them passing rather than editing one side alone.

**Don't pass `--threads`** (or set `threads=` in an `.opts` file) unless asked — let HiGHS use its default; forcing `threads=1` collapses each heuristic to a single worker (the right setting for reproducibility, the wrong one for a throughput benchmark).

**The vanilla baseline is always a separately built unpatched binary** (`--vanilla-binary`, matching tag). Two binaries is the design, not a preference or a fallback, and `run_benchmark.py` enforces it:
- `vanilla` is not a `CONFIG_SELECTIONS` entry — it names a binary, not a selection, and carries no options. `build_plan` raises when the config is asked for without `--vanilla-binary`.
- `check_vanilla_binary` runs the named binary **with no arguments** before the first solve, refusing it if the banner carries `mip-heuristics patch active` or reports a version other than the `GIT_TAG` in `cmake/FetchHiGHS.cmake`. **The no-argument invocation is the whole trick**: `--version` never reaches `highsLogHeader`, so it prints neither the marker nor the `Running HiGHS <v> (git hash: <h>)` form, and a probe there would silently pass a patched binary. Only the *version* decides anything in that banner; the git hash is captured for a manifest and compared by nothing, which is why `BANNER_RE` accepts `[^)]+` there — HiGHS sets `GITHASH` to the literal `n/a` when configured outside a git repository, so a distro package would otherwise be refused for "printing no HiGHS banner" in a message quoting that banner.
- The probe is **symmetric**: `--binary` must carry the marker and match the tag, because a stock HiGHS there has none of the options the configs set and every run would exit 255. Each binary is probed only if a plan uses it, so `--configs vanilla` alone never touches the patched build.
- `check_known_options` is the second half of the pre-flight and runs against **every distinct binary the run will use**: HiGHS exits 255 without solving on an unknown option name, and `--extra-options` applies to every config, so one bad key fails every instance of every config on that binary and leaves a resume loop relaunching a campaign that cannot advance. It asks the binary one key at a time (HiGHS stops reading an options file at the first unknown key, so one probing run names one offender) rather than filtering on a `mip_heuristic_` prefix: of the eighteen `mip_heuristic_*` names a patched build carries, **seven are upstream's own** and legal on both binaries — `mip_heuristic_effort` plus the six `mip_heuristic_run_*` switches (`feasibility_jump`, `rens`, `rins`, `root_reduced_cost`, `shifting`, `zi_round`) — so a prefix rule would refuse a valid sweep and a hardcoded list of the other eleven would need editing on every option change.
- `run_mipfeas.sh` has **no default for the vanilla binary at all** — no fallback to `$BINARY`, no `command -v highs` PATH search: a baseline whose binary was discovered rather than named is a baseline nobody chose. The empty `--vanilla-binary` it may pass is read as "not given", the same convention `--data-dir` uses.
- `bench/check_vanilla_equivalence.py` compares the configuration where **both sides disable FeasibilityJump** (every effort zeroed plus `mip_heuristic_run_feasibility_jump=false`, against upstream's own switch), which is the part worth proving: that injecting the heuristics moves neither presolve, nor B&B, nor the LP path. It spells the patched side's options as `config_options("off")` rather than writing them out, so a sixth heuristic cannot be added and quietly left running in the one configuration that proves the patch is inert.

**Killed runs are kept, not discarded.** HiGHS checks its clock between work units, so one long simplex solve at the root can pass `time_limit` without returning to look. `run_benchmark.py` keeps the partial stdout and appends a `TIMEOUT: process killed after Ns` marker, which `parse_highs_log.py` turns into `killed` and a `Killed (timeout)` status, and `analyze_results.py` lists under "Killed runs". Those logs still score correctly — T1st and the primal integral read the incumbent lines, never the Solving report the run never reached — and are deliberately *not* retried on resume, since rerunning reproduces the same hang. Only a kill before the binary printed anything becomes a `.log.err`, which is the shape that does get retried.

**Late runs are read at the limit.** For the same reason a run that is not killed can still return minutes past `--time-limit`, with incumbents, a closed gap or a proof it did not have there. `analyze_results.py` cuts every run that returned more than `MIPFEAS_LIMIT_GRACE_S` past the limit to its state there (`SolveResult.at_limit`) before any table or the per-run CSV reads it, and lists it under "Late returns". Its incumbents are those by the limit and its grace, its primal bound is the last of them, and its status is the time limit. Its dual bound, gap and P-D integral are unknown. A run that returned within the grace scores as logged.

**Per-solve traces.** A per-run CSV keeps scores only. `bench/write_traces.py <tree> --run <issue> --runs-csv <dir>/runs.csv` writes the same solves' incumbents and returns, uncut, to `<dir>/traces.csv`, replacing that run's rows and keeping any other run's.

Patched binaries self-identify with a `mip-heuristics patch active` line right after the version banner (injected by `apply_patch.cmake`) — the version/githash banner alone is identical between patched and unpatched builds of the same tag (at equal clone depth; see the `GIT_SHALLOW` note in `dev/development.md`).

`run_benchmark.py` leaves `log_dev_level=3` off behind `--dev-log`: level 3 and the headline timing are not the same run.

### Configs

`run_benchmark.py`'s config surface is exactly one entry of `CONFIG_SELECTIONS` per selectable subset of the five heuristics, with no aliases, plus the one name that is *not* a selection: `vanilla`. `KNOWN_CONFIGS` is the union, and `resolve_config` raises against it.

Subset names **join with `+`** (`fj+fpr`): a comma is legal in a directory name but not free in a generated table or in LaTeX. Subset names list heuristics in selection order — the presolve chain in dispatch order, then `fpr_lp` — so one subset has exactly one spelling (`fpr+fj` is not a config, and neither is `fpr_lp+fj`). The thirty-one subsets are **generated** from the ordered name tuple `SUITE_ORDER` rather than written out, so the chain-order spelling holds by construction. The full five-element subset is spelled `all`, its long-standing alias, so it appears once.

**A config name *excludes* by zeroing.** `config_options` returns `mip_heuristic_<name>_effort = 0` for every heuristic the name does not list and sets nothing for the ones it does, so a named heuristic runs at the binary's shipped default. Two consequences follow and are deliberate: `all` sets **nothing at all**, so it is exactly "the binary's defaults"; and naming `scylla` or `fpr_lp` does **not enable** them, because both ship at zero — a config that means to run either needs `--extra-options` beside it. A config option wins over an `--extra-options` pin of the same key, which is what keeps a tree named for one configuration from holding runs of another; the collision warning is suppressed when the two values agree numerically, because a finalist sweep spells its own zeros and would otherwise print a line per zeroed heuristic per launch.

**`config_options` raises on an unknown config name**, rather than returning `{}` and producing a fully populated, plausible-looking, completely meaningless results tree. A config name carries **no budget of its own**: every heuristic runs at its shipped default, and moving one for a run goes through `--extra-options`. `build_plan` is the single place a name's two consequences — which binary, which options — are chosen together; choosing them at separate use sites is how a name picks one branch's binary and the other branch's options. A run that solved but ignored its configuration is routed to `<inst>.log.err` like a non-solving exit. There is exactly one such shape — a positive `mip_heuristic_fj_effort` with `mip_heuristic_run_feasibility_jump=false` and nothing else enabled, which `run_presolve` warns about and `CONFIG_IGNORED_WARNINGS` greps for. A *mistyped* selection cannot produce one: HiGHS name-checks and range-checks an effort option, so it is an exit-255 refusal at `check_known_options` time.

### Tuning subsets

`bench/make_tuning_set.py <vanilla-results-tree> --instances bench/instances_mipfeas.txt --size N --seed S` derives a stratified tuning list and prints the stratum table to stderr (the list goes to `--output`, stdout by default).

It stratifies on **vanilla time-to-first-feasible** — read through `parse_highs_log`, not a second parser — because that is the axis the mipfeas primal integral responds to. `bench/instances_small.txt` is stratified on *optimality* solve time and stays exactly as it is, being the recorded input of earlier budget work and the set per-heuristic budget work runs on.

Strata are half-open intervals split at `--boundaries` (default `1,10,100,600`) plus a `never` bucket and a `>=600s` overflow bucket — **a solution found at or past the time limit is hard, not never-feasible**, and must not be filed as one. Allocation is largest-remainder proportional in *integer* arithmetic, with `--min-per-stratum` seats reserved off the top so a 3-of-233 stratum is not rounded out of the set it was stratified for. **The integer arithmetic is load-bearing**: where the integer remainders are a mathematical tie, float shares carry fractional noise that sorts them into a different order and hands the seat to the wrong stratum — an observed test failure, not a hypothetical. No cap is applied on top: `alloc <= population` follows from `rest <= room_total`, and a sweep in `bench/test_make_tuning_set.py` checks it rather than the code clamping something that cannot bind.

The emitted header records source tree, config, seeds, boundaries, allocation rule and both distributions, and deliberately carries **no timestamp**: same tree plus same `--seed` must be byte-identical. It refuses (exit 2) any tree not covering the reference list for every seed of the config, and two log shapes that would otherwise be binned as never-feasible: a *truncated* log (no solving report), and one reporting a finite primal bound with no incumbent line — which is what a source code missing from `parse_highs_log._INCUMBENT_SOURCES` looks like, i.e. what a HiGHS bump produces. `parse_highs_log` already `warnings.warn`s on that second condition; `unusable_reason` mirrors it so the diagnosis becomes a refusal instead of a mis-binned instance in the smallest stratum. `--allow-incomplete-seeds` is the one documented escape, and it is recorded in the header.

### Instance filtering, the config oracle, and reference data

`--instances FILE` restricts any report to an instance list and `--exclude-instances FILE` removes one, applied in that order to the *raw* tree before aggregation — which is why every table reports the count it covers without knowing a filter ran, and why the held-out complement is `--instances mipfeas --exclude-instances tuning` rather than a third file that drifts.

`--oracle A B C` adds a best-of-those-configs row (`--oracle-name` renames it on collision, ≥2 participants required): selection is per instance on primal integral at `--time-limit`, **among exactly the seed-collapsed rows the tables already show**, which is what makes the row a true ceiling (headline SGM ≤ every participant's, instance by instance). **Do not "fix" this into per-`(instance, seed)` selection followed by `aggregate_results`**: that collapses picks chosen on primal integral by *median primal bound*, mixing two criteria, and the row can then score worse than a participant while still being labelled a ceiling (~2% of random two-seed trees). The oracle is additive and is held out of `#Win`/`#First` via the `synthetic` set. Instances absent from any participant at any shared seed, or outside the tables' common set, are dropped with the count reported — scoring an out-of-common instance is how selection goes wrong, since `best_known` is built over that set and a missing reference sends `primal_integral` to the dual bound and the tie-break to whoever is named first.

**"Virtual best" in that script is not the oracle** — it is `resolve_reference`'s handling of an observed primal that beats the published `.solu` value, and the module docstring says so; do not merge the two names.

Under the default `--formula mipfeas` the reference objectives are the benchmark's own, `bench/mipfeas_optimal_objective.csv` ([Exact mipfeas reproduction](#exact-mipfeas-reproduction)); under `--formula campaign` they come from `bench/miplib2017-v36.solu`, a verbatim upstream copy. An instance tagged `=inf=`/`=unbd=` is excluded from every table with the exclusion printed, because the gap would otherwise fall back to the best observed primal and enter the SGM as a self-referential zero.

### Release archive

`bench/make_archive.py build <results-tree> --output <dir> --time-limit T` packages a results tree — logs, the `<instance>.opts` each run was given, generated tables, `MANIFEST.json` + `PROVENANCE.md` — and `verify` (wrapped by the archive's own `REGENERATE.sh`) re-derives every table from the archived logs and diffs it, so "regenerable from the archive alone" is checked rather than claimed.

The provenance is *derived*, not asserted: which binary produced a config comes from the `mip-heuristics patch active` marker in each log, since patched and unpatched builds of the same tag have identical version/githash banners. There is exactly one baseline claim — "separately built unpatched binary"; a baseline config whose logs carry the marker is recorded as "ablation on the patched binary — not a vanilla baseline". Instrumentation is recorded both as requested (`log_dev_level` in the `.opts`) and as observed (`[Heur]`/`[Sequential]` tags), because a disagreement is the `--extra-options log_dev_level=1` failure.

`--time-limit` is required because HiGHS takes it on the command line, so it is in no `.opts`. The effective worker count is recorded the same derived way: the harness deliberately does not pin `threads`, so the count appears in no `.opts` and is read from each log's `Thread count` line into `run.workers_observed` (`parse_highs_log` exposes the same three numbers as `thread_count` / `hardware_threads` / `max_workers` — `thread_count` is HiGHS's pool size and therefore `ExecutionContext::num_workers`, `max_workers` is B&B's own cap, and they are different numbers). **Two distinct values across a tree means it mixes machines and its runs are not comparable**, which warns; neither pinned nor observed warns too. The machine block itself is auto-detected on the *archive* host — hence `--machine-note`.

A campaign yields two archives, headline-timing and `--dev-log` attribution; they are different runs. The release process around it is tracked in the release issue (#166) rather than in this repository — including the ordering constraint that Zenodo's GitHub integration must be enabled **before** the release is created (it does not backfill) and the fact that `.zenodo.json` makes Zenodo ignore `CITATION.cff` entirely.

## The reproducible recipe

Two settings, and only two:

```
threads = 1
random_seed = 42
```

```bash
printf 'threads = 1\nrandom_seed = 42\n' > repro.opts
./build/bin/highs --options_file repro.opts model.mps
```

Two runs of that command on one binary produce the same objective, the same
node count, and the same per-heuristic effort trace. It holds at the shipped
defaults, with the whole presolve chain live — the contract is not a reduced
configuration, and `tests/test_execution_modes.cpp` pins it at exactly this
pair of options. Zeroing a heuristic's effort narrows *what runs*; it is not
part of what makes the run reproducible.

**The custom options are not command-line flags.** HiGHS's CLI11 parser takes
only its own fixed flag set. `--mip_heuristic_fpr_effort 3.0 model.mps` makes `3.0`
a second positional argument and fails with `--model_file: File does not exist: 3.0`;
`--mip_heuristic_fpr_effort=3.0` fails with `The following argument was not
expected`. Both exit non-zero without solving. Anything scripted goes through
`--options_file`.

`random_seed` alone is not enough, and neither is `threads=1` alone. The seed
has to reach *our* workers, and a single worker per heuristic is what removes
the scheduling non-determinism.

### The executable specification

Prefer the tests to this document where they disagree — they run on every
commit and this file does not.

- `tests/test_fpr.cpp`, the `[fpr][resume][determinism]` cases (egout, bell5,
  flugpl): same seed reproduces the same objective at a small effort budget,
  with a guard asserting that the pause/resume path was actually engaged so the
  determinism assertion cannot pass vacuously. These pin *intra-worker*
  lifecycle determinism — a DFS paused at a budget gate and resumed on the next
  call must land in the same place.
- `tests/test_execution_modes.cpp`, the reproducible-mode cases:
  - `threads=1 same seed reproduces the run` — objective, node count and effort
    trace all match, plus a non-empty-trace guard.
  - `threads=1 different seeds take different search paths` — asserted on the
    effort trace, *not* on the node count. HiGHS consumes `random_seed` in its
    own branching, so a differing node count would be satisfied with zero
    contribution from our heuristics and would prove nothing about them. The
    trace is filtered to the presolve chain for the same reason: `fpr_lp`'s
    per-call budget is a function of `total_lp_iterations`, which HiGHS moves
    independently of our workers.
  - `threads=1 still finds the optimum` — the reproducible configuration must
    not be a degenerate one.

## What is not reproducible

**Any run with `mip_heuristic_fj_gpu=true` and long-lived mode on in a GPU
build, even at `threads=1`** (#340). The grid climber races on a thread of its
own and its finds reach HiGHS through the long-lived queue, so the run depends
on timing. A single climber is deterministic per seed per GPU, but the race is
not. With long-lived mode off, or in a CPU build, the option runs FJ on the CPU
only and the reproducible recipe holds (`tests/test_execution_modes.cpp` pins
it). A GPU build that finds a device has this race on by default (#457), so a
reproducible run there sets `mip_heuristic_long_lived=false`,
`mip_heuristic_long_lived_threads=0` and `mip_heuristic_fj_gpu=false`, or runs
with `CUDA_VISIBLE_DEVICES=` set empty.

**Any run with `threads > 1`.** This is by design, not a defect.

Every heuristic runs on the same continuous parallel loop
(`src/opportunistic_runner.h`): workers run until the global effort budget, a
staleness budget, or an external termination signal stops them, with no epoch
barrier between them. Effort accounting is therefore order-dependent — the
header states the bound explicitly: concurrent workers can overshoot
`budget.total` by up to `n * budget.attempt_cap`, because each worker tests the
atomic total *before* starting an attempt. Bounded overshoot is acceptable for
heuristic effort accounting, and removing it would mean reintroducing the
barrier the closeout deleted.

The guarantee is **deterministic algorithm behaviour, not deterministic parallel
scheduling.** Which worker wins a race, which solution reaches the pool first,
and how much a heuristic overshoots its effort slice are all scheduling facts.

The *wall-clock* limit is a separate axis and is bounded at every worker count,
including `threads=1` (#114). Each presolve heuristic polls
`ExecutionContext::past_deadline()` from inside its own inner loop, on a cadence
of its own — FeasibilityJump per upstream callback (every 500 000 effort units),
LocalMIP every `kTermCheckWork` counted units, FPR per inner attempt and then
at four finer cadences inside one (every `kDeadlinePollNodes` DFS nodes, every
RepairSearch node, every `repair_walk` step, and every
`kPropagateDeadlinePollWork` counted units inside a propagation fixpoint,
#151), Scylla per pump iteration — and the runner polls it unconditionally on
every iteration.
The overshoot is therefore one polling interval, not one *attempt*, and it no
longer grows with the effort option. Scylla keeps a documented floor of one
whole PDLP solve, which no constant can cross.

**The other side of that bound:** a run whose deadline actually binds is
wall-clock dependent, so it is not reproducible even at `threads=1` with a fixed
seed. This does not affect a normal solve — at the shipped effort defaults the
presolve chain finishes long inside any usable limit — but it does mean a
measurement run at a large effort option must be given a limit the chain does
not reach, or it measures the machine.

**Early FJ (`mip_heuristic_early_fj_effort > 0`, #205) is not reproducible at
any thread count.** It runs on its own thread while HiGHS presolves and is
stopped when presolve returns, so how far it got, and whether it hands B&B a
start at all, depends on how long presolve took on that machine. It is off by
default, so every reproducible configuration above is unchanged; a run that
turns it on is compared by spread over seeds, like a `threads > 1` run.

**Long-lived slots (`mip_heuristic_long_lived_threads > 0`, #356) are not
reproducible at any thread count** for the same reason: they run on threads
of their own beside B&B, and which of their points the solving thread
installs, and at which poll point, depends on timing. Off by default
(`0`) in a CPU build or without a device, two by default in a GPU build that
finds one, and compared by spread over seeds when on.

## Why `threads=1` is not the benchmark configuration

It collapses each heuristic to a single worker. That is the right setting for a
determinism test and for debugging, and the wrong one for measuring anything:

- Scylla's whole design is N pump chains contending for one PDLP instance. At
  one worker there is no contention, no stale-snapshot path, and none of the
  behaviour the implementation exists to exercise.
- Throughput does not scale uniformly. Scylla is PDLP/mutex-bound and scales
  sublinearly in workers where FPR and LocalMIP scale near-linearly, so the
  worker count does not cancel out of a ratio: the same binary on the same
  instances gives `local_mip:scylla = 4.68` at 16 workers and `2.81` at 6.

Do not pass `--threads` to `bench/run_benchmark.py`, and do not put `threads=`
in a benchmark options file. Let HiGHS use its default.

## Exact mipfeas reproduction

The recorded mipfeas result (233 MIPLIB 2017 instances, 600 s) is in
`README.md`. The runs behind it are 16-worker and therefore non-deterministic by
design, so what a re-run reproduces is the *result*, not the logs. What is
reproducible exactly is the protocol.

**Solver version.** HiGHS `v1.16.1`, fetched at configure time by
`cmake/FetchHiGHS.cmake` and patched from `third_party/highs_patch/`.

**Scoring and reference objectives.** `bench/analyze_results.py` scores a run
by default with the benchmark's published formula (`--formula mipfeas`), as
its own `create_primalintegral.py` does: penalty 2 before the first incumbent,
1 on a sign flip, otherwise `|z - z*| / max(|z|, |z*|, 1)` rounded to six
decimals; the primal integral is that penalty integrated over the window and
divided by the time limit; SGMs are over every instance at shift 0.001. The
reference z* is the benchmark's own, `bench/mipfeas_optimal_objective.csv`, a
verbatim copy (header spelling included, sha256
`5ea4c3cc159b51816b36f5a809abf49529827d28b7131d9e865ad14d9c8a42d2`) of the
`optimal_objective.csv` in its September 2026 results archive
(`2026-09-16_mipfeas_results_and_scripts.zip`, linked from the GAMS blog post
introducing `mipfeas`). It covers all 233 instances and is never improved by an
observed primal, so a score is the one the benchmark's script would give the
same run. Two of its values differ from MIPLIB's `.solu`.

`--formula campaign` restores the scoring the campaign's stages were run and
read under, which the ablation write-ups in `bench/ablation_*/` still use:
gap-seconds rather than a normalised integral, no incumbent scored 1, and the
reference taken from `bench/miplib2017-v36.solu`, a verbatim copy of upstream
MIPLIB 2017's current solution file
(<https://miplib.zib.de/downloads/miplib2017-v36.solu>, retrieved 2026-08-20),
improved by any better primal an arm observed. Do **not** pin an intermediate
version: `v20`–`v35` carry `=opt= 111.0` for `supportcase22`, which upstream
itself retracted when a solution of 110 was submitted, and a reference worse
than achievable yields negative primal gaps. `v36` records it feasible at
`=best= 110.0`, which is what `bench/instances_mipfeas.txt` counts it as.

Under either formula, an instance whose solution-file tag asserts no finite
objective (`=inf=`, `=unbd=`) is excluded from every table by
`bench/analyze_results.py`, with the exclusion printed: a gap against such an
instance would fall back to the best *observed* primal, which is zero for
whichever config found it — a self-referential number that would enter the
headline SGM looking like a real one.

**Telling a patched binary from an unpatched one.** The version and githash
banners are identical between them — `highs --version` prints exactly the same
line either way. The distinguishing marker is printed by a *solve*, on the third
line of the log header:

```
Running HiGHS 1.16.1 (git hash: ae2dc9ee9): Copyright (c) 2026 under MIT licence terms
Includes third-party software components, see THIRD_PARTY_NOTICES.md for full details
mip-heuristics patch active (custom MIP presolve heuristics; spoorendonk/mip-heuristics)
```

Check for that line before trusting any results tree's provenance.

**Vanilla-binary provenance.** The baseline binary is always named, never
discovered. `bench/run_mipfeas.sh` has no default for it — no PATH search and no
fallback to the patched build — so a config list naming `vanilla` without
`MIPFEAS_VANILLA_BINARY` fails with a message rather than running whichever
`highs` happens to be installed. Set it:

```bash
export MIPFEAS_VANILLA_BINARY=/path/to/unpatched/highs
```

It must be an unpatched build of the **same tag**; a different version makes the
comparison meaningless. Both facts are checked for you —
`bench/run_benchmark.py` probes the binary before the first solve and refuses
one that prints the patch marker or a different version — but check them
yourself too if the tree came from elsewhere.

**What a stage is.** The campaign stages differ in what they run, not in how
they are launched: every one of them is `run_mipfeas.sh` under a different
environment — `run_presolve_probe.sh`, `run_finalists.sh`,
`run_ablation_c.sh` and `run_headline.sh` are each a wrapper that sets one —
rather than a hand-written `run_benchmark.py` command line:

| | |
|---|---|
| `MIPFEAS_CONFIGS` | configs to run (default `vanilla all`) |
| `MIPFEAS_SEEDS` | seeds per config (default `0`) |
| `MIPFEAS_INSTANCES` | instance list (default `bench/instances_mipfeas.txt`) |
| `MIPFEAS_OUTPUT` | results tree (default `bench/results/mipfeas`) |
| `MIPFEAS_TIME_LIMIT` | seconds per solve (default 600, the benchmark's limit) |
| `MIPFEAS_BINARY` / `MIPFEAS_VANILLA_BINARY` | the two binaries |

A config name lists the heuristics to run and zeroes the rest; it carries no
budget of its own, so every heuristic it names runs at its shipped default. To move one for a
run, pass `run_benchmark.py --extra-options mip_heuristic_<name>_effort=<V>`.

```bash
# the headline: the shipped configuration at three seeds, against vanilla
MIPFEAS_CONFIGS="all vanilla" MIPFEAS_SEEDS="0 1 2" \
  bench/run_mipfeas.sh next 10
```

`status` counts an instance as done for a config only once *every* seed has
it, and the campaign as done at the least complete config — resume is per
(config, instance, seed), so a chunk boundary anywhere is harmless.

**The chunking protocol.** A full campaign is roughly 77 hours (233 instances ×
600 s × 2 configs, run interleaved so partial results are always paired and
comparable). `bench/run_mipfeas.sh` is built to be stopped and resumed:

```bash
bash bench/download_miplib.sh      # once per machine; stores to ~/data/miplib
bench/run_mipfeas.sh next 8          # run for up to 8 hours, then stop
bench/run_mipfeas.sh status          # progress and estimated time remaining
bench/run_mipfeas.sh next 8          # resume; repeat until status shows 233/233
```

`next` takes a *window* in hours (default 1) and hands the runner
`window - time_limit` as its wall-time budget, with `--skip-existing` so a
resumed run never redoes completed instances. The subtraction is not
cosmetic: the budget stops new instances being *launched*, and the one already
running still gets its full 600 s, so a chunk sized at the whole window
overruns it by up to ten minutes. Results accumulate in
`bench/results/mipfeas/`. When `status` reports `COMPLETE` the analysis runs
automatically; to run it by hand:

```bash
python3 bench/analyze_results.py bench/results/mipfeas \
    --configs all vanilla --time-limit 600 --baseline --summary
```

## The presolve-only screen and the tuning search

`mip_heuristic_presolve_only` exits after the presolve chain and before the root
LP, which is what makes the #107 tuning search affordable: roughly 25x cheaper
than a full solve, and it measures the chain rather than a chain diluted by
B&B. Such a run reports `Solution limit reached`, `Nodes 0`, `LP iterations 0`,
`Dual bound -inf` and CLI exit 1. **A presolve-only tree is therefore not
comparable to a full-solve tree on any dual-side metric, and its "gap" is
meaningless.** It is reproducible on the same terms as everything else here:
`threads=1` plus a fixed `random_seed`.

**Do not pin `threads` for a tuning run.** It is tempting — the presolve chain
races N workers to submit, so the presolve-exit objective varies ~3 % run to run
at a fixed seed, and `threads=1` is bit-stable. But pinning does not narrow that
distribution, it *moves* it: measured, the single-worker regime is steadier and
strictly worse, never sampling the outcome the multi-worker chain occasionally
wins. It is also a transfer error — FJ's budget is per-worker x N while the
other three are whole-dispatch, so changing N *reallocates* budget between
heuristics rather than rescaling it (measured p0548, N=1 -> N=8: local_mip
1.08x, fj 12.0x). Racing selects under noise; it cannot detect a reallocation.
A tuned vector is only valid at the worker count it was tuned at, which is why
`workers_observed` is recorded.

### Reading a trace

`[HeurSol]` and `[Heur] nnz=` both require `log_dev_level=3`, so they belong to
attribution runs, never to headline-timing runs. Note the trap that shaped the
design: level 3 *suppresses* the one-line model header, so `[Heur] nnz=` is the
only correct nonzero count available on any log that carries a trace.
`DispatchTrace.normalized_gaps()` is already scaled into the option's own unit —
do not rescale it. `stale_effort` is deliberately unavailable for Scylla: its
`[Heur]` total charges the full PDLP cost while its per-worker counter charges
it divided by N, and only the PDLP half is amortised, so no scalar corrects it.

### What the probe decides, and on what evidence

`bench/analyze_presolve_probe.py` **refuses a tree that is not a presolve-only
run of a patched binary**, so a list pinned by digest into a tuning-set header
cannot silently have come from a full-solve tree. Informativeness means *the
chain produced the incumbent* — a display row with one of the chain's own source
codes — not merely that a solution exists: HiGHS's own trivial heuristics run
inside `runSetup()`, before the chain, and their solutions are excluded as
`trivial-only`. The verdict deliberately follows the incumbent rather than
the pool's accept signal, for three reasons: it is the predicate the search's
objective actually scores; it is the only one both probe passes can evaluate,
since the filtering pass runs without `--dev-log`; and `[Heur]` is written when a
dispatch *ends*, so a killed run — which the probe's own per-run cap produces by
design — has incumbent rows and no ledger at all.

The artifact chain is **probe tree -> informative list -> tuning list**, every
link byte-identical for the same inputs and carrying no timestamp,
with each generated file recording its own `Regenerate with:` line.

### Running the probe

`bench/run_presolve_probe.sh` is `run_mipfeas.sh` with the probe environment, so
it chunks and resumes the same way — `next <hours>` overnight, `status` to check
in. The launcher *is* the configuration: every heuristic at effort `1e6` (the
option's ceiling, a budget no run inside the cap can reach), every patience gate
at `0` (which means no gate), `mip_heuristic_presolve_only`, `log_dev_level=3`,
and a **30 s** per-run cap the harness enforces as a wall-clock kill as well as
through `time_limit` — HiGHS checks its clock between work units, and an
instance that does not return from its own presolve never looks at it. With both
retirement conditions disabled no worker ever retires, so the wall clock is the
single stopping rule, the same one for all four heuristics on every instance.

```bash
bench/run_presolve_probe.sh preprobe next 8    # the experiment, 233 x 4 arms
bench/run_presolve_probe.sh preprobe status    # progress
bench/derive_from_probe.sh                     # every artifact, one command
```

It runs each heuristic **alone**, and no chained arm: `run_sequential` is
sequential, so a wall-clock cap truncates the chain's *tail*, and at a budget
that cannot bind the first heuristic takes the entire cap on every instance — a
chained probe would report "produced nothing" for instances where three of the
four never executed. Membership in the informative set is the union over the
four singles, which dominates every subset: a heuristic that cracks an instance
inside some mix also cracks it running alone, earlier and with the whole cap to
itself.

Two controls answer questions about the experiment rather than about the
instances, and both run over a subset:

| mode | what it controls for |
|---|---|
| `budget` | the same probe at effort 1.0, where the budget binds on small models. `attempt_cap` is derived from the total budget, so a trace at one budget does not exactly reproduce another — and this also says whether membership moved |
| `serial` | the same probe at `threads=1`. The multi-worker regime is the one the search runs in, so it is what the experiment uses; this says whether its quantiles are an artifact of worker interleaving |

Read a finished tree with `bench/analyze_presolve_probe.py`, never with
`analyze_results.py`: a presolve-only run computes no dual bound, so its gap is
meaningless.


## Reproducing the campaign, stage by stage

Every stage is a tracked launcher plus a tracked reader, and every stage's
derived artifacts are committed even though its results tree is not
(`bench/results*` is gitignored, ~5 GB). So the numbers in each write-up are
readable without the logs, and regenerable from them.

| stage | launcher | reader | write-up |
|---|---|---|---|
| vanilla baseline (#105) | `bench/run_mipfeas.sh next <hours>` | `bench/analyze_results.py` | — |
| presolve probe (#113) | `bench/run_presolve_probe.sh preprobe next <hours>` | `bench/derive_from_probe.sh` | `bench/ablation_effort/` |
| joint search (#107) | `bench/run_irace.sh all` | `bench/analyze_irace.py` | `bench/ablation_search/` |
| finalist confirmation (#107) | `bench/run_finalists.sh confirm <hours>` | `bench/compare_finalists.sh confirm` | `bench/ablation_search/` |
| held-out validation (#107) | `bench/run_finalists.sh heldout` | `bench/compare_finalists.sh heldout` | `bench/ablation_search/` |
| `fpr_lp` capability (#165) | `bench/run_ablation_c.sh capability <hours>` | `bench/analyze_ablation_c.py capability` | `bench/ablation_fprlp/` |
| `fpr_lp` contribution (#165) | `bench/run_ablation_c.sh contribution <hours>` | `bench/analyze_ablation_c.py contribution` | `bench/ablation_fprlp/` |
| headline (#108) | `bench/run_headline.sh until <HH:MM>` | `bench/run_headline.sh report` | `bench/headline/` |
| archive | `bench/make_archive.py build <tree> --output <dir>` | the archive's own `REGENERATE.sh` | — |

`FINALISTS_ONLY` names one arm of `run_finalists.sh` for a stage that owns one
rather than the whole finalist set — which is how Ablation C's contribution arm
and the late-added `B'-mix-cheapest` held-out row were run without editing the
record of what the search selected.

### Two things a re-runner must know before starting

**A configuration's `.opts` does not identify it.** Both the headline arm and
its predecessor ran at *default options*, so their `.opts` files are
byte-identical — the seed and nothing else, since `all` zeroes nothing — and what differed
was the binary's built-in defaults. The results *directory* is the only record
of which configuration a run used, which is why `bench/results/mipfeas/` carries
`all` and `all-prev-vector` rather than two trees both called `all`. If you
re-run a stage after changing a default, give it a new directory or the
harness's `--skip-existing` will report the old runs as done.

**The headline arm passes no `--extra-options` at all**, deliberately. Passing
the eight effort and patience values explicitly would measure a vector that may
differ from the shipped defaults in the last decimal, so the headline would
describe a configuration nobody gets. `bench/run_headline.sh` therefore sets
only the config name and the seed, and the correctness of the measurement
depends on the binary being the one whose defaults are under test — which the
launcher checks by refusing a binary without the patch marker.

### What the campaign did not do, and why

* **One seed**, not the three the headline stage asks for. Extra seeds shrink
  only the within-instance variance, the between-instance component is what the
  paired sd is mostly made of, and the baseline is also single-seed, so
  averaging patched seeds removes at most half the seed noise. That bounds the
  gain but does not eliminate it: at the held-out sd, three seeds would resolve
  13.1-13.7% against the observed 12.9%, so they *might* have sharpened this —
  and with one seed the seed-noise share cannot be estimated to say. The
  decision stands on the effect already being separated at p = 0.012 rather
  than on the extra seeds being useless. Full arithmetic in
  `bench/headline/README.md`.
* **No `off` patch-overhead arm at scale**, no additional vanilla seeds, no
  offline best-of row. None would change what ships or what is claimed.
* **No share sweep for `fpr_lp`** — it produced zero accepted incumbents in
  ~100 paired runs across two presolve backgrounds, so there is no share at
  which it earns its slice of upstream's RENS/RINS envelope.

## Zeroing every heuristic is an ablation, not a vanilla baseline

Setting every `mip_heuristic_<name>_effort` option to `0` disables our
presolve heuristics and the dive-time `fpr_lp`. That makes it the reference row
for "what does the chain contribute on this binary?", and that is the only
thing it is. `bench/run_benchmark.py` spells it as the config `off`.

It runs **no FeasibilityJump at all**: upstream's standalone FJ call site never
fires on a patched build, at any configuration, because our chain owns FJ and a
live native site would double-run it.

It is **not** a vanilla measurement and must not be used as one. The binary is
still the patched one, and the patch modifies FeasibilityJump itself —
visibly so already at `log_dev_level=3`, where the per-bump `Reached a local
minimum.` line is absent, and in the search itself, where the patch corrects
two upstream FeasibilityJump defects — the negative-coefficient jump value and
the objective term's sign. A
vanilla baseline is always a **separately built unpatched binary** of the tag
in `cmake/FetchHiGHS.cmake`, and `bench/run_benchmark.py` enforces it: the
`vanilla` config requires `--vanilla-binary`, there is no fallback to the
patched build, and the binary is probed and refused *before the first solve* if
it carries the `mip-heuristics patch active` marker or reports a different
version.

What is proven against an unpatched binary is the **pure patch-overhead**
configuration — nothing of ours running, and FeasibilityJump disabled on both
sides, so the one component the patch deliberately changes is out of the
comparison rather than compared and forgiven:

```bash
python3 bench/check_vanilla_equivalence.py \
    --patched-binary ./build/bin/highs \
    --vanilla-binary /path/to/unpatched/highs
```

It hands the patched binary every `mip_heuristic_<name>_effort` at `0` plus
`mip_heuristic_run_feasibility_jump=false`, and the unpatched one
`mip_heuristic_run_feasibility_jump=false` (upstream's own option), then
compares status, primal bound, node count, and total and heuristic LP
iterations, and diffs the logs once wall-clock content is normalised away (the
timing block, the P-D integral, profiling seconds, the git-hash width, the
options-file echo, and the patch marker line). What that establishes is that
injecting the heuristics does not move HiGHS's presolve, its B&B or its LP path
by a node or an iteration. Two residual differences are accepted and
documented: the marker line itself, and the instrumentation lines only the
patched side can print. One consequence is deliberate and worth stating: with
FeasibilityJump disabled on both sides, nothing in this project compares FJ's
*search behaviour* against upstream's. FJ is what the patch changes on purpose,
so there is no behaviour to hold equal there — an equivalence claim that
quietly included it would be the false one. That HiGHS's own FeasibilityJump still runs at `off`
and still charges its effort is pinned separately, by
`tests/test_native_fj.cpp` — presence and accounting, not bit-identity.

## Instrumentation caveat

The per-heuristic instrumentation needs `log_dev_level=3`, which
`bench/run_benchmark.py` exposes as `--dev-log` and leaves off by default.
**It is not free and it is not neutral:** HiGHS's own FeasibilityJump logs one
line per weight bump at exactly that level, from every parallel FJ worker, each
with an `fflush` — 99.8% of a traced run's volume, and enough that a clock-bound
traced FJ dispatch was not the same heuristic as an untraced one. **The patch
drops that line**, so what remains at level 3 is FJ's periodic table plus our
own two lines: a few per cent of wall time at campaign limits, and
proportionally more on very short solves, where a fixed logging cost dominates
the solve it is timing.

No ratio has been measured at a campaign time limit, and a ratio taken on a
short solve does not transfer: a fixed logging cost against a 48 ms solve says
nothing about a 600 s one.

**Attribution runs and headline-timing runs are therefore different runs.** Do
not read a timing number off a `--dev-log` tree, and do not expect attribution
tables from one without it — without the flag the attribution tables come out
empty rather than wrong.

## Reproducing the campaign

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
bash bench/download_miplib.sh                  # once per machine, 3.5 GB, outside every checkout
export MIPFEAS_VANILLA_BINARY=/path/to/unpatched/highs   # a second binary; never the patched one
bench/run_mipfeas.sh next 24                   # run in chunks; resumes safely — repeat until 233/233
bench/run_mipfeas.sh status                    # progress and estimated time remaining
python3 bench/analyze_results.py bench/results/mipfeas --configs all vanilla \
    --time-limit 600 --baseline --summary
```

The full campaign is roughly 77 hours (233 instances × 600 s × 2 configs, run
interleaved so partial results are always paired). A stage is an *environment*
rather than a separate script — `MIPFEAS_CONFIGS`, `MIPFEAS_SEEDS`,
`MIPFEAS_INSTANCES`, `MIPFEAS_OUTPUT`.

**The vanilla baseline is always a separately built unpatched binary** of the tag
in `cmake/FetchHiGHS.cmake`. It has no default and is never searched for on
`PATH`, and the harness refuses one that carries the patch marker or reports
another version. The patched binary with every heuristic zeroed is an *ablation*
and never a stand-in.

Five stages produced the numbers above. Each is a tracked launcher plus a tracked
reader; each results tree is gitignored (~5 GB in total) and each stage's derived
artifacts are committed, so every number is readable without the logs and
regenerable from them. All stages ran on one 16-core / 32-thread machine at
HiGHS's default worker count (**16 workers**), CPU build, one seed.

| # | stage | what it runs | what it decides | write-up |
|---|---|---|---|---|
| 1 | vanilla baseline | unpatched HiGHS v1.15.1, 233 instances, 600 s | the control for stage 5, and the time-to-first-feasible axis stage 2 stratifies on | — |
| 2 | presolve probe | each presolve heuristic **alone**, presolve-only, 30 s, 233 instances | a starting effort and patience per heuristic, and the 90-instance tuning set | [`bench/ablation_effort/`](https://github.com/spoorendonk/mip-heuristics/tree/main/bench/ablation_effort) |
| 3 | joint search | irace over 8 parameters on the 90 tuning instances, presolve-only, 60 s; then finalists at 600 s | the shipped mix and budgets — `B'-mix-cheapest` | [`bench/ablation_search/`](https://github.com/spoorendonk/mip-heuristics/tree/main/bench/ablation_search) |
| 4 | `fpr_lp` ablation | capability at 120 s, then contribution at 600 s, 49 instances | `mip_heuristic_fpr_lp_effort = 0` | [`bench/ablation_fprlp/`](https://github.com/spoorendonk/mip-heuristics/tree/main/bench/ablation_fprlp) |
| 5 | headline | 233 instances, 600 s: shipped defaults, the previous four-heuristic vector, and vanilla | the reported result | [`bench/headline/`](https://github.com/spoorendonk/mip-heuristics/tree/main/bench/headline) |

Two findings from those stages are worth carrying out of them. **Scylla was not
retired by the campaign metric** but by per-heuristic attribution — zero incumbent
improvements against FJ's 24763 and LocalMIP's 4651 over a 233-instance tree; an
objective that scores outcomes cannot retire a component. And the differences
among the surviving mix arms on the tuning set are **unresolvable with this
benchmark at any affordable n**, which is why the selection rests on the
out-of-sample comparison rather than on the search's own ranking.

[`bench/README.md`](https://github.com/spoorendonk/mip-heuristics/blob/main/bench/README.md) is the harness: every script, the config
naming and its zeroing semantics, where the MIPLIB collection lives, instance
filters and the config oracle, and how a tuning subset is derived.
[`dev/benchmarking.md`](benchmarking.md) is the contract: what is
reproducible, what deliberately is not, and the stage-by-stage recipe. The runs
are 16-worker and therefore non-deterministic by design, so a re-run reproduces
the *result*, not the logs.
