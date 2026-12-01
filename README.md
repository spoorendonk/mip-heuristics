# mip-heuristics

[![Docs](https://img.shields.io/badge/docs-spoorendonk.dk-blue.svg)](https://spoorendonk.dk/mip-heuristics/)
[![Weekly CI](https://github.com/spoorendonk/mip-heuristics/actions/workflows/ci.yml/badge.svg)](https://github.com/spoorendonk/mip-heuristics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/spoorendonk/mip-heuristics/blob/main/LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2609.22938-b31b1b.svg)](https://arxiv.org/abs/2609.22938)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22837481.svg)](https://doi.org/10.5281/zenodo.22837481)

<!-- docs:start -->
A unified open-source reference implementation and empirical evaluation of four primal heuristics — FeasibilityJump, FPR, LocalMIP and Scylla — inside one solver, plus `fpr_lp`, FPR's LP-guided variant, and a set of opt-in additions after NVIDIA cuOpt (among them ruin-and-repair, recombination, early FJ, FJ personas, a GPU FJ race and cuOpt's pump; [below](#opt-in-features-cuopt-programme)). All of them are integrated into [HiGHS](https://github.com/ERGO-Code/HiGHS) v1.16.0 via a patched build, behind a common integration interface with shared budgeting and solution submission, so they can be measured against each other under identical conditions.

The implementation accompanying: S. Spoorendonk, [*Presolve heuristics in HiGHS: implementation and computational study*](https://arxiv.org/abs/2609.22938), arXiv:2609.22938, 2026. The four heuristics are the published ones listed under [References](#references).

<!-- figure:start -->
<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/primal-gap-dark.svg">
  <img src="docs/figures/primal-gap-light.svg" alt="Primal gap over time on blp-ar98: with the heuristics a solution comes at 1.3 s and a gap near 2% at 82 s; HiGHS alone has none until 490 s." width="640">
</picture></p>
<!-- figure:end -->

The contribution is the open implementations and the comparable measurements, not a solver configuration that beats HiGHS: on the `mipfeas` benchmark (233 instances, 600 s; release v0.1.0 on HiGHS v1.15.1, see [Results](#results)) the patched solver improves the primal-integral SGM by 23.7% over the full set and by 12.9% on the instances never used for tuning — it reaches a good solution *sooner*. At the time limit it is only slightly ahead.

## Key Features

- **Six presolve heuristics behind one runner contract** — FeasibilityJump, FPR, LocalMIP and Scylla, then ruin-and-repair and recombination, share effort budgeting, a solution pool, a wall-clock deadline and continuous parallel workers, so a comparison between them is a comparison of the algorithms.
- **One more at branch-and-bound dive time** — `fpr_lp`, FPR's LP-guided variant (paper Classes 2–3), drawing from upstream's own RENS/RINS envelope and charging back what it spends.
- **Compiled into HiGHS, not bolted on** — a patched build of v1.16.0. At default options a patched binary matches vanilla's B&B heuristic budget exactly, and `bench/check_vanilla_equivalence.py` proves the injection perturbs neither presolve, B&B nor the LP path.
- **Paper-faithful, with the deviations written down** — every departure is recorded beside the code and in [`docs/options.md`](docs/options.md). Two FeasibilityJump defects this project corrected (#139) are upstream since HiGHS v1.16.0; the patch checks they are still there.
- **One budget unit** — effort and patience are both multiples of `nnz << 10`, vanilla HiGHS's own single-thread FJ limit, so `effort = 1.0` means one vanilla FJ budget and `patience < effort` reads on its face.
- **Selection *is* the budget** — a heuristic runs iff its effort option is above zero, so all 128 subsets of the seven are a zero-pattern of seven doubles. No selector option, no rebuild.
- **Defaults that were measured** — searched over eight parameters and confirmed on a held-out instance set, not chosen by hand. Scylla and `fpr_lp` ship disabled because the measurement said so, and every later addition ships off, with its verdict beside it where one exists.
- **A presolve-only mode** — exits before the root LP, ~25x cheaper than a full solve, and the only way to measure the chain without branch-and-bound diluting it.

## Quick Start

**Prerequisites**: CMake 3.25+, GCC 13+ or Clang 17+. On macOS (Apple clang): `brew install cmake coreutils`, since macOS ships no `nproc` and coreutils installs it unprefixed; for the full test gate also `brew install doxygen` and [uv](https://docs.astral.sh/uv/) (`uv sync`, below).

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)          # first build fetches and compiles HiGHS
./build/bin/highs model.mps             # the shipped heuristic defaults
```

The custom options are **not CLI flags** — HiGHS's command line takes only its own fixed set and rejects an unknown `--flag` without solving. Pass them through an options file:

```bash
printf 'mip_heuristic_fj_effort = 0\nmip_heuristic_local_mip_effort = 0\n' > run.opts
./build/bin/highs --options_file run.opts model.mps
```

A patched binary says so on the third line of its log header, which is the only thing that distinguishes it from an unpatched build of the same tag:

```
Running HiGHS 1.16.0 (git hash: f3f113d23): Copyright (c) 2026 under MIT licence terms
Includes third-party software components, see THIRD_PARTY_NOTICES.md for full details
mip-heuristics patch active (custom MIP presolve heuristics; spoorendonk/mip-heuristics)
```

## Use from Python

```bash
pip install git+https://github.com/spoorendonk/mip-heuristics
```

This builds the patched HiGHS from source (a few minutes; CMake 3.25+ and a C++23 compiler, as above) and installs HiGHS's own Python bindings, highspy, built against it, under the name `mip_heuristics`. So the API is highspy's, and the heuristics' options are ordinary HiGHS options:

```python
from mip_heuristics import Highs

h = Highs()
# FJ off; the rest stay at the shipped defaults
h.setOptionValue("mip_heuristic_fj_effort", 0.0)
h.readModel("model.mps")
h.run()
print(h.getModelStatus(), h.getInfo().objective_function_value)
```

`mip_heuristics.options.heuristic_options()` lists every `mip_heuristic_*` option of the build with its default, read from the solver at runtime; [`docs/options.md`](docs/options.md) says what they do. Its types are module-local, so it can be installed and imported beside an upstream `highspy`, in the same process too; an object of one cannot be passed to the other. Linux and macOS, CPU only. Not on PyPI.

## Heuristics

**FeasibilityJump** — LP-free Lagrangian heuristic. HiGHS's own FJ implementation, routed through our parallel infrastructure for effort budgeting and shared solution-pool integration. This project corrected two defects in `feasibilityjump.hh` so that the search matches the paper (#139); since HiGHS v1.16.0 both corrections are upstream's own, and `third_party/highs_patch/apply_patch.cmake` no longer makes them but refuses a tree that has lost them:

  * the jump value for a row with a **negative coefficient**. Forming the row's valid range divides both endpoints of the row's bound interval by the variable's coefficient, which reverses the interval when that coefficient is negative; without a swap the range comes out empty and the row contributes neither a critical value nor a slope, where eq. (5)/(6) give the critical value an explicit negative-coefficient case and Algorithm 1 accumulates the pre-bound slope by that sign. This project's correction was one conditional swap, placed before the integer ceil/floor; upstream's differs in detail (CHANGELOG, v0.1.10). Damage concentrates on general integers and continuous columns; binaries are barely affected, since the jump is the opposite bound either way.
  * the **sign of the objective term** in the move score. Sect. 2.6 makes the score a minimised sum and every other term is improvement-positive, so the term is negated at both sites that spell it.

  Pinned by `tests/test_fj_jump_value.cpp` and `tests/test_fj_objective_sign.cpp`, and by the patch script's spelling check. Based on Luteberget, Sartor, *Mathematical Programming Computation* 15, 365–388, 2023 ([doi:10.1007/s12532-023-00234-8](https://doi.org/10.1007/s12532-023-00234-8)).

**FPR (Fix, Propagate, and Repair)** — LP-free DFS tree search that fixes integer variables one at a time, propagates bounds at each node, repairs the partial assignment whenever a fixing or its propagation leaves a constraint unsatisfiable — shifting whole variable domains rather than values, since most variables are not yet fixed — and backtracks on infeasibility. After the DFS, WalkSAT and RepairSearch repair any violations that remain in the completed solution. The presolve variant (paper Class 1) runs multiple strategy configurations in parallel. Based on Salvagnin, Roberti, Fischetti, *Mathematical Programming Computation* 17, 111–139, 2025 ([doi:10.1007/s12532-024-00269-5](https://doi.org/10.1007/s12532-024-00269-5)). The full backtracking + WalkSAT + RepairSearch pipeline is not present in HiGHS, SCIP, or CBC.

**fpr_lp (LP-guided FPR, paper Classes 2–3)** — uses the root LP solution to seed the DFS fixing order and initial values (Classes 2, 3a, 3b). Dispatched during the B&B dive, after RENS/RINS, rather than in presolve. Workers are bound to distinct LP arm configurations; excess workers wrap the arm list with distinct seeds. Shares the FPR rounding kernel. Same citation as FPR.

**LocalMIP** — weighted tabu local search with constraint-violation tracking, lifting moves, and multi-start backtracking. Based on Lin, Zou, Cai, "An Efficient Local Search Solver for Mixed Integer Programming," CP 2024, Article 19 ([doi:10.4230/LIPIcs.CP.2024.19](https://doi.org/10.4230/LIPIcs.CP.2024.19)). Not in HiGHS or SCIP; cuOpt has a GPU variant citing the same paper. This is a CPU/HiGHS implementation with parallel multistart.

**Scylla** — PDLP-based feasibility pump: alternates approximate LP solves (PDLP) with FPR rounding, progressive objective blending, and cycling perturbation. N independent pump chains share one mutex-guarded PDLP instance; workers that lose the lock round against the most-recent stale snapshot to stay productive. Based on Mexi et al., *OR Proceedings 2023* ([doi:10.1007/978-3-031-58405-3_9](https://doi.org/10.1007/978-3-031-58405-3_9)); same concept as cuOpt (arXiv:2510.20499). This is a CPU/HiGHS reference implementation — no novelty claim, but it is the only publicly available CPU implementation.

**ruin** — ruin-and-repair large-neighbourhood search: takes the pool's best point, resets a few integer columns (those where the newest incumbent differs from the worker's own best first), and repairs with a fresh FeasibilityJump under an objective cutoff, so anything it reports beats that worker's best. Runs after Scylla in the chain, on what the others found. After the CPU LNS worker in NVIDIA cuOpt (read for technique, no code copied). Its finds carry the solution-source letter `N`. Ships off: #244 measured no gain (primal integral 1.005 [0.972, 1.041] against main).

**recombine** — recombination on stagnation: draws two pool points, recombines them with the bound-prop recombiner or one of the pool's two crossovers, chosen by a UCB bandit, and runs FeasibilityJump from the offspring. Runs last, once the others have stalled, on what they all found, and stops on its patience. After the diversity manager in NVIDIA cuOpt (read for technique, no code copied). Its finds carry the letter `O`. Ships off: #244 measured it slightly worse (1.037 [1.004, 1.071] against main).

Reference PDFs are in `docs/`.

## Configuration

The presolve heuristics always run as the fixed chain FJ → FPR → LocalMIP → Scylla → ruin → recombine, each with its own **effort** budget and its own **patience** — the improvement-free effort it tolerates before giving up — so one can be tuned without moving the others. Where the chain and the dive-time hook sit in a solve, and which threads they start, is in [`docs/method.md`](docs/method.md#how-the-heuristics-plug-into-a-solve). Both are multiples of `nnz << 10`, vanilla HiGHS's own single-thread FeasibilityJump limit, so `effort = 1.0` is exactly one vanilla FJ budget and `patience < effort` reads on its face. Each heuristic parallelises the same way: continuous workers that self-terminate, with no barrier between them and no bit-identical guarantee across runs.

| heuristic | effort option | default | patience option | default | |
|---|---|---|---|---|---|
| `fj` | `mip_heuristic_fj_effort` | 0.3317 | `mip_heuristic_fj_patience` | 0.0 | no staleness gate — `0` means no gate at all, not "give up at once" |
| `fpr` | `mip_heuristic_fpr_effort` | 3.1610 | `mip_heuristic_fpr_patience` | 0.3372 | |
| `local_mip` | `mip_heuristic_local_mip_effort` | 3.2865 | `mip_heuristic_local_mip_patience` | 3.1943 | above its own ceiling, so the clamp `effort/4` = 0.8216 applies |
| `scylla` | `mip_heuristic_scylla_effort` | **0.0** | `mip_heuristic_scylla_patience` | 0.0 | **disabled** |
| `ruin` | `mip_heuristic_ruin_effort` | **0.0** | `mip_heuristic_ruin_patience` | 0.0 | **off**; no measured gain (#244) |
| `recombine` | `mip_heuristic_recombine_effort` | **0.0** | `mip_heuristic_recombine_patience` | 0.0 | **off**; measured slightly worse (#244) |
| `fpr_lp` | `mip_heuristic_fpr_lp_effort` | **0.0** | — | — | **disabled**; a share of a different envelope, see below |
| `early_fj` | `mip_heuristic_early_fj_effort` | **0.0** | `mip_heuristic_fj_patience` | 0.0 | **off**; FJ on the original model while presolve runs, see below |

**What ships is three of the seven.** The defaults are `B'-mix-cheapest`, the configuration the joint search selected and held-out validation confirmed ([stage 3](#reproducing)).

**Scylla ships disabled, and that is a measurement.** It produced zero accepted incumbents across ~380 runs on 233 instances while dispatching on every solve, and it is absent from all 14 survivors of the configuration search. A later smoke in a GPU build agrees: on 25 instances at 60 s and 3 seeds, a run with Scylla on had 2.125 [1.559, 2.898] times main's primal integral with Mexi's pump and 2.092 [1.538, 2.844] with cuOpt's, and neither pump found an improving incumbent (#302). The implementation is maintained and tested; it is the *budget* that is zero, so raising the option re-enables the heuristic with no rebuild.

**`fpr_lp` ships disabled for a different reason**, and its option is in a different unit. It runs at B&B dive time and draws from upstream's RENS/RINS LP-iteration envelope (`mip_heuristic_effort`), charging back what it spends — so its budget is zero-sum against those two rather than an independent allowance, and `mip_heuristic_fpr_lp_effort` is its **share of that envelope**. A call is sized at `share x min(remaining headroom, per-call cap)`, so `1.0` takes the whole slice and a share above `1.0` grows the budget without bound. Overdrawing is self-correcting: the charge-back depletes the counters the headroom is read from, so the next call finds none and skips. `0` returns above every read and write of those counters, which is what makes an `fpr_lp` ablation leave RENS and RINS exactly as they were. It ships at `0` because given the whole envelope it produces accepted incumbents, and inside the shipped chain it produces none ([stage 4](#reproducing)).

### Selecting heuristics

**A heuristic runs iff its effort option is above zero.** There is no separate selector: the effort option is both the budget and the switch, and a value at or below zero skips the heuristic entirely — no dispatch, no setup, no `[Heur]` trace line. Every subset of the seven is therefore expressible as a zero-pattern:

| To run | Set |
|--------|-----|
| the shipped default | nothing — `fj`, `fpr` and `local_mip` are on, `scylla`, `ruin`, `recombine` and `fpr_lp` ship at `0` |
| FJ alone | `fpr`, `local_mip` efforts to `0` |
| presolve FPR alone | `fj`, `local_mip` efforts to `0` |
| Scylla alone | `fj`, `fpr`, `local_mip` to `0`, and `mip_heuristic_scylla_effort` above `0` |
| `fpr_lp` alone | the presolve efforts to `0`, and `mip_heuristic_fpr_lp_effort` above `0` |
| nothing of ours | all seven to `0` |

Because `scylla`, `ruin`, `recombine` and `fpr_lp` ship at `0`, enabling one takes a positive value rather than merely leaving it alone. `bench/run_benchmark.py` wraps this as config *names* — `fj+fpr`, `all`, `off` — which zero the efforts a name does not list; see [`bench/README.md`](https://github.com/spoorendonk/mip-heuristics/blob/main/bench/README.md). `ruin` and `recombine` have no config name yet: pass `--extra-options mip_heuristic_ruin_effort=<value>` or `mip_heuristic_recombine_effort=<value>`.

`mip_heuristic_run_feasibility_jump` is upstream's own switch and keeps its meaning: `false` disables FeasibilityJump entirely, the same thing `mip_heuristic_fj_effort = 0` does. The one configuration that contradicts itself — a positive `mip_heuristic_fj_effort` with `mip_heuristic_run_feasibility_jump = false` and nothing else enabled — warns, because it asks for FJ and then takes it away, leaving a run with no heuristic at all while being spelled like an "FJ isolated" row. `bench/run_benchmark.py` greps for that warning and discards the run rather than filing it under a configuration it did not honour.

**Zeroing every effort is an ablation, not a vanilla baseline.** It disables our presolve heuristics and `fpr_lp`, but the binary around it is still the patched one. It also runs **no FeasibilityJump at all**: upstream's standalone FJ call site never fires on a patched build, so FJ is ours or it is absent. Use it to measure what the chain contributes on this binary; a vanilla comparison needs a separately built unpatched HiGHS (`bench/run_benchmark.py --vanilla-binary`, which refuses a binary carrying the patch marker).

Put `mip_heuristic_run_feasibility_jump = false` in the options file alongside the zero efforts of the `off` config (`ruin`, `recombine` and early FJ already ship at zero) for the **pure patch-overhead** configuration. That is what `bench/check_vanilla_equivalence.py` compares against an unpatched binary with FeasibilityJump likewise disabled, and it *requires* the two to agree: same objective, same node count, same total and heuristic LP iterations, and an empty log diff once wall-clock content is normalised away. It is a gate, not a recorded result — it needs a second binary, so it cannot run in CI and every release re-runs it. What it establishes when green is that injecting the heuristics does not perturb HiGHS's presolve, B&B or LP path.

### Other options

`mip_heuristic_presolve_only` (bool, default `false`) exits the solve after the presolve chain and before the root LP, keeping the incumbent. It is roughly 25x cheaper than a full solve and is the only way to measure the chain without B&B diluting it, which is what makes the tuning search affordable. Such a run reports `Solution limit reached`, `Nodes 0`, `LP iterations 0`, `Dual bound -inf` and CLI exit 1, so a presolve-only tree is not comparable to a full-solve tree on any dual-side metric.

`mip_heuristic_skip_submip_chain` (bool, default `false`) runs no presolve heuristic inside a RINS/RENS sub-MIP, which otherwise inherits the parent's options and runs the whole chain again on the sub-problem (#178). The default keeps today's behaviour; whether turning it on helps the primal integral is not yet measured. Long-lived slots (`mip_heuristic_long_lived_threads`) imply it (#337).

`mip_heuristic_fj_restart` and `mip_heuristic_local_mip_restart` (int, default `0`) choose what a FJ or LocalMIP worker restarts from when the runner rebuilds it (#200): `0` is today's restart (LocalMIP: a pool draw, perturbed; FJ: the pool's best); `1` is the pool's best, unperturbed, as Local-MIP v2's default and CP-SAT's violation local search restart; `2` is Local-MIP v2's `hybrid` restart, each column the best's value or a random one within its bounds, 50/50. `mip_heuristic_local_mip_restart_weights` (bool, default `false`) starts a rebuilt LocalMIP worker's weights, with probability ½, at a draw from {1, 2} instead of 1, after CP-SAT's restart weight draw. #201 measured LocalMIP's three arms (`best`, `hybrid`, restart weights) on the 90 tuning instances, presolve-only, by the gap at the chain's end, and found no gain that separates from the default. `mip_heuristic_fj_restart` was not measured: at the shipped FJ patience of 0 a presolve FJ worker is never rebuilt on a stall. Every default stands. `docs/options.md` has the details and references.

`mip_heuristic_effort` keeps **vanilla semantics and its vanilla default of 0.05**: it is upstream's B&B dive-heuristic envelope, which gates RENS/RINS and `fpr_lp` alike. A patched binary at default options matches vanilla's B&B heuristic budget exactly.

### Opt-in features (cuOpt programme)

These options add techniques read from [NVIDIA cuOpt](https://github.com/NVIDIA/cuopt); no code was copied. **All of them are off by default**, and none of them has earned a default yet. Their verdicts are smoke-level: 3 to 25 instances, 60 s or presolve-only, at most 3 seeds (5 repetitions in #305), one machine each. A ratio near 1 means no effect that size of run can show, not no effect. A ratio is the feature arm's primal integral over its baseline's (main, unless the cell names another baseline), lower is better, with its 95% CI.

| Feature | Option | Default | What it does | Measured | Issues |
|---|---|---|---|---|---|
| Early FJ | `mip_heuristic_early_fj_effort` | `0` | One FJ worker on the original model while presolve runs (a second on lane 6 with personas, #406); their best point becomes the MIP start | 2.19x better [1.68, 2.86] (main over early FJ) on 3 slow-presolve instances, as logged by the `found at` lines. HiGHS gets the point only when presolve ends, about when main finds its first; final bounds unchanged; a fast presolve not measured | #205 #215 #216 #240 |
| FJ personas | `mip_heuristic_fj_personas` | `false` | cuOpt's lane table on FJ's workers: its seeding rule, covering and exact-k starts on its lanes 3, 8 and 10, and its structural completion starts on lanes 1, 9, 11, 12 and 15 (measured as covering and exact-k on workers 1 and 2, before #365) | 0.989 [0.974, 1.005] on the 11 of 25 instances where a persona fires (#206); 1.004 [0.991, 1.018] on 7 exact-k instances (#249) | #206 #249 |
| FJ LP persona | `mip_heuristic_fj_lp_persona` | `false` | `fpr_lp`'s last worker runs FJ from the dive's rounded LP point | 1.009 [0.999, 1.019] against `fpr_lp` on, 19 instances | #217 |
| FJ exchange | `mip_heuristic_fj_exchange` | `false` | A swap move on uniform binary equality rows, on cuOpt's exchange lanes | 1.008 [0.995, 1.022] with personas on too, against main, 7 exact-k instances | #218 #249 |
| Ruin-and-repair | `mip_heuristic_ruin_effort`, `_patience` | `0` | Chain stage after Scylla: ruin the pool's best, repair with FJ under a cutoff; letter `N` | 1.005 [0.972, 1.041], 15 instances main does not solve | #207 #219 #244 |
| Recombination | `mip_heuristic_recombine_effort`, `_patience` | `0` | Last chain stage: a UCB bandit over three recombiners, then FJ; letter `O` | 1.037 [1.004, 1.071], the same 15 | #209 #227 #229 #244 |
| cuOpt pump | `mip_heuristic_scylla_cuopt_pump` | `false` | cuOpt's projection, tolerance schedule, cycle detectors and FJ escapes in Scylla's pump; needs Scylla on | 0.984 [0.949, 1.020] against Mexi's pump, 25 instances; with Scylla on, 2.092 [1.538, 2.844] against main (Mexi's pump: 2.125), and neither pump found an improving incumbent | #290 #295 #297 #298 #302 |
| Per-worker PDLP | `mip_heuristic_scylla_pdlp_per_worker` | `false` | One PDLP per Scylla worker instead of one shared behind a mutex, so every pump round is fresh; CPU PDLP builds only; needs Scylla on | Not measured yet | #410 |
| Objective cut | `mip_heuristic_scylla_objective_cut` | `false` | cuOpt's objective cut, 0.1% of the incumbent's magnitude (at least 1e-7) below it, as a row in Scylla's projection LP, its FJ runs and its rounding step, moved as the incumbent improves, so the pump keeps improving after its first find; needs Scylla on | Not measured yet | #412, #413, #415 |
| Pool radius | `mip_heuristic_pool_radius` | `0` | A similarity radius on the shared solution pool, cuOpt's fixed one (`1`) or an adaptive one (`2`), so near-identical points do not crowd out recombination's parents; the pool then holds up to 32 solutions | Not measured yet | #313 |
| GPU FJ race | `mip_heuristic_fj_gpu` | `false` | GPU climbers beside CPU FJ in the main MIP's first FJ dispatch; [GPU build](#gpu-build) only | No measurement where the climbers raced long enough to matter. Before #289, 1.41 [1.10, 1.81] on 25 instances, while creating the CUDA context held FJ's dispatch up; the climbers raced on 3 of them and found nothing (#266). Since #289, no climber stepped in 25 of 25 race runs (`gpu_steps=0`, 5 instances, #305) | #210 #266 #283 #288 #289 #304 #305 |

`mip_heuristic_fj_personas` (bool, default `false`) runs FJ's workers, long-lived ones included, as NVIDIA cuOpt's CPU FJ lane table (#206, #365, #369, #370, #371, #383): worker `s` is lane `s % 16` and starts as that lane does. With a point to start from, lane 0 and odd lanes keep it and even lanes drop it (cuOpt's seeding rule); a lane with a structural start applies it where the model supports it — a greedy covering start on lanes 3 and 10 when the model has covering, partitioning or `= k` / `>= k` cardinality rows, and on lane 8 an exact-k start followed by it when it has uniform binary equality rows, then cuOpt's precedence start, raising each lower-only row's continuous head, when nine rows in ten are lower-only (#370); on lanes 2 and 4, when the model has an equality row on an unfixed column, cuOpt's affine equality start, an integer-rounded descent on a whitened block of up to 64 equality rows (#371); on any model, lanes 1, 9, 11, 12 and 15 build cuOpt's structural completion (lock-weighted bounds, exact-k, covering and a greedy repair of a badly violated start), lane 11 with covering around it and the affine equality start after them, lane 12 with ambiguous-lock bounds and covering before it, lane 15 with the ordinal midpoint of its one-hot groups after it (#369); and every lane but 0 and 8, after those and before the affine start, tries cuOpt's fixed-charge network start, a jittered shortest-path tree over a model that certifies as a fixed-charge flow network, kept only if feasible (#383); lane 5 first tries cuOpt's p-median start, best-swap search over the open facilities of a recognised p-median or p-center model, kept only if feasible, and its network start must then beat it (#396); lane 6 first tries cuOpt's unit-commitment start, a merit-order dispatch over the commitment sets of a recognised 168-period unit-commitment model, kept only if it passes a full audit, and its network start must then beat it (#397); lanes 3, 5, 10 and 13 then pivot on that tree once feasible, cuOpt's fundamental-cycle pivot, annealing on lanes 5 and 13 (#384); the other lanes' starts are not ported yet. Every lane but 0 also searches with cuOpt's weight policy for that lane (#366): smoothing at a local minimum, SAPS on lane 6, weight donation on lanes 5, 13 and 14, and an objective-weight floor and bump at each improving feasible point; and with its lane's tabu and move sampling (#367): a tabu tenure range, good-column sample sizes, a capped local-minimum row scan, and degree balance on lane 5 (and on lane 9 of an extreme-hub model, which also samples a small fixed number of columns); and with cuOpt's infeasible kicks on its kick lanes (#380), before its first feasible point, and its infeasible checkpoint (#381): back to the least-violated point after a window of local minima without improvement, and, before the first feasible point, a randomized restart once those restores run out; and its feasible-stall perturbation (#382): back to the best point, a few objective columns redrawn, after its lane's interval of steps without a better one; and cuOpt's pair lift (#398): at a feasible point, two binary columns of one row flipped together when that lowers the objective and keeps every row feasible; and on lanes 3, 5 and 11 cuOpt's compound repair (#399): at a local minimum with a row violated, one column moved to close a violated row and a second to close the worst other row that move leaves violated; and on every lane but 0 cuOpt's tight-row exchange (#400): at a feasible local minimum, an integer column with a cost in a tight row stepped by 1 in its improving direction and a second column of that row moved by what keeps the row's activity, rounded for an integer column. Lanes 2, 4, 6, 8, 12 and 14 also propagate their bounds after their construction and precedence starts (#386): up to 10 passes of cuOpt's activity-based tightening on the lane's own copy of the column bounds, which every worker of the lane then searches, and which the network and affine starts that follow read. Lanes 4, 8 and 12 then try cuOpt's equality substitution unless their start is already feasible (#387): shortest equality rows first, each eliminates one non-binary column with a unit or gcd pivot, and the lane's workers search the reduced model, its first start re-running the lane's precedence, network and affine starts on it (#392), every find lifted back and checked before it is offered; a slot whose lifted find is rejected before any was accepted goes back to its own model. `docs/options.md` (FJ Personas, FJ Lane Weight Policy, FJ Lane Move Policy) has the details. `mip_heuristic_fj_lp_persona` (bool, default `false`, #217) adds cuOpt's LP start persona at dive time: with `fpr_lp` on and two or more workers, its last worker runs FJ from the dive's LP solution, randomly rounded. The lane needs a dispatch large enough to hold FJ's 500000-unit callback period per slot, about `488 x workers` nonzeros at the default `fpr_lp` share, and stays off below that and above `kPersonaNnzLimit` nonzeros.

`mip_heuristic_fj_exchange` (bool, default `false`) gives FJ's workers on cuOpt's exchange lanes a compound move (#218): one binary of a uniform binary equality row off and another on, in one step, so the row stays satisfied. It is independent of the personas; `docs/options.md` (FJ Exchange) has the details.

`mip_heuristic_fj_gpu` (bool, default `false`, #265) asks for GPU FeasibilityJump climbers raced against FJ's CPU workers, in a `-DMIP_HEURISTICS_CUDA=ON` build. In such a build the climbers run on their own thread and offer into the same pool, and an option-on run is not reproducible, even at `threads=1`. The GPU races the main MIP's first FJ dispatch only, not a sub-MIP and not a dispatch after a root restart. **Read `gpu_steps=` on FJ's `[Heur]` line before crediting the GPU with anything**: `0` is a race in which no climber launched, so the run says nothing about the GPU (`docs/options.md`, Observability). A build without the GPU FJ runs FJ on the CPU only and warns `FeasibilityJump runs on the CPU only`, which the bench harness treats as a run that ignored its configuration.

`mip_heuristic_scylla_cuopt_pump` (bool, default `false`, #290) switches Scylla's pump to NVIDIA cuOpt's projection: an exact L1 distance to the rounding through auxiliary columns for general integers, an objective weight that decays every projection and resets on an improvement, a PDLP tolerance read off how integral the last LP point is, a warm start from the last rounding, and FPR with repair as the rounding. Two cycle detectors, a ring of recent infeasible roundings and a window of L1 distances (#295), run an FJ escape before the pump perturbs (#297), and each rounding FPR cannot repair earns FJ 0.2 of the round's projection and rounding effort as a credit, spent on one FJ run from a failed rounding once the credit reaches FJ's callback period (#298; cuOpt gives FJ a share of time instead). It only matters when Scylla runs.

`mip_heuristic_early_fj_effort` (double, default `0`, off) runs one FeasibilityJump worker on the **original, unpresolved model** while HiGHS presolves it (#205; cuOpt's "run no-relaxation heuristics before presolve"), in the same `nnz << 10` unit as the presolve options. With `mip_heuristic_fj_personas` and FJ on and at least 7 threads, a second worker runs lane 6 there, whose unit-commitment start needs the unscaled original rows (#406). Each improving point is logged when found (`objective <O> found at <T>s`), which on a slow presolve can be many seconds before HiGHS can use it (#240). When presolve returns, the worker stops and its best feasible solution becomes the solve's MIP start if it is also feasible once crushed into the presolved space (#306; otherwise it is dropped), as the crushed point's postsolved image when presolve gives the crushed point another objective (#343): HiGHS crushes it there, and keeps the original-space copy as the answer if nothing better is found. It is not part of the chain or its zero-pattern, and it is not reproducible even at `threads=1`, since it stops when presolve does. #216 measured it on 3 instances with a slow presolve (table above); a fast presolve is not measured.

**One related change is always on.** Since v0.1.8 the solution pool refuses a twin (#204): an offer whose integer columns match an entry's replaces that entry if it is better, and is refused otherwise, so copies of one assignment no longer take several slots. It changes a default run; no A/B of it was posted.

**Removed after measurement:** the objective cut (primal integral 1.091), line-segment search (no significant gain, #252) and the CDCL lane (0.986 [0.969, 1.003]). The [CHANGELOG](https://github.com/spoorendonk/mip-heuristics/blob/main/CHANGELOG.md) (v0.1.9) has the options they took with them.

**Reading a run.** HiGHS's log tags every new incumbent with a solution-source letter, and with any of ours enabled its `Src:` key lists ours too: `J` FJ, the GPU climbers included (upstream's own FJ, also `J`, never runs in a patched build), `A` FPR, `M` LocalMIP, `G` Scylla, `N` ruin, `O` recombine and `D` `fpr_lp`. Every other letter is HiGHS's own. At `log_dev_level=3`, each presolve-chain and `fpr_lp` `[Heur]` line ends with `stopped_by=` (what ended its dispatch: `deadline`, `interrupt`, `budget`, `patience` or `done`) and, on FJ's line when the GPU raced, `gpu_steps=`. Early FJ logs each improving point as `objective <O> found at <T>s` and then what the hand-over did with the best one. [`docs/options.md`](docs/options.md) (Observability) has every field.

### Reproducible runs

Set `threads = 1` together with a fixed `random_seed`. That is the project's reproducibility contract — a single worker per heuristic, deterministic within one binary. It is not a separate mode and needs no extra option. It is also *not* the benchmark configuration: one worker per heuristic removes the contention Scylla is built around, and it reallocates budget between heuristics, since FJ's option sizes one worker's allowance where the others size a whole dispatch. [`docs/results.md`](docs/results.md) has the full contract, including what is deliberately not reproducible and why.

One caveat for library embedders (not CLI users): HiGHS's task executor is a process-global singleton, initialised by the first `run()` in the process. A later solve that asks for a *different* thread count fails outright rather than silently using the old one, so pinning `threads=1` on a second `Highs` instance returns an error unless you first call `Highs::resetGlobalScheduler(true)`.

## Results

**These are release v0.1.0's results, on HiGHS v1.15.1.** They have not been re-run since the move to v1.16.0 (#267), which changed upstream's presolve, B&B and multi-worker search, nor with any of the [opt-in features](#opt-in-features-cuopt-programme), which came later. 233 instances, 600 s, one seed, 16 workers, CPU build. `mipfeas` is a MIP
feasibility benchmark — 233 instances from the MIPLIB 2017 benchmark collection
with the known-infeasible ones excluded, scored by the primal integral —
introduced by Bussieck and Dirkse in
[*Expanding the Focus*](https://www.gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/)
(GAMS, 17 March 2026). The numbers below are the paper's (Table 5 and Section 4.6,
[arXiv:2609.22938](https://arxiv.org/abs/2609.22938)) and are what
[`bench/headline/`](https://github.com/spoorendonk/mip-heuristics/tree/main/bench/headline) reproduces: `bench/analyze_results.py`
scores every run with the benchmark's published formula (primal integral
divided by the time limit, so it lies in [0, 2]; gap 2 before the first
incumbent; the benchmark's own reference objectives,
`bench/mipfeas_optimal_objective.csv`; SGM shift 0.001).

| Set (n) | Arm | #Feasible | #Wins | SGM final gap | **SGM primal integral** |
|---|---|---|---|---|---|
| Full set (233) | **patched** | **214** | **49** | **0.0054** | **0.0484** |
| | vanilla | 211 | 36 | 0.0066 | 0.0637 |
| Tuning set (90) | **patched** | 86 | **19** | **0.0043** | **0.0344** |
| | vanilla | 86 | 15 | 0.0056 | 0.0562 |
| Held-out (143) | **patched** | **128** | **30** | **0.0062** | **0.0600** |
| | vanilla | 125 | 21 | 0.0072 | 0.0690 |

Wins are strictly better objectives at the limit. Every SGM is over all
instances; a run with no solution by the limit scores 2 in gap and primal
integral. Paired per instance on the primal integral, ratio patched/vanilla:

| set | n | ratio | 95% CI | p | better / tied / worse |
|---|---|---|---|---|---|
| all 233 | 233 | 0.763 | [0.684, 0.852] | <0.001 | 114 / 24 / 95 |
| **held-out 143** | **143** | **0.871** | **[0.782, 0.970]** | **0.012** | 63 / 19 / 61 |
| tuning 90 | 90 | 0.619 | [0.496, 0.772] | <0.001 | 51 / 5 / 34 |

**The held-out number is the fairer estimate: 12.9% better on instances never
used for tuning**, against 23.7% over the full set and 38% on the tuning set,
which was drawn from instances some heuristic solves alone. Of the 143 held-out
instances, 48 were already seen in the stage 3 held-out check; on the other 95
the ratio is 0.861, [0.746, 0.994], p = 0.041.

### Three qualifications that belong with it

**The win is magnitude, not frequency.** 63 better against 61 worse on
held-out: the patched solver does not win more often, and the decrease comes
from a minority of instances with large gains.

**At the limit it is slightly ahead, not level.** It finds a solution on 4
instances where vanilla finds none, each first found by one of our heuristics,
against 1 the other way. Paired over the 210 instances both made feasible, its
final gap is smaller on 42 and larger on 34, a ratio of 0.836, [0.718, 0.974],
p = 0.022; on the held-out complement that is 0.871, [0.720, 1.053] over 125
instances, which does not separate. HiGHS's own machinery still holds **188 of
214** final answers. The claim is that HiGHS reaches a good solution *sooner*,
which is what the primal integral measures and what a feasibility heuristic
should claim.

**Two of the five mechanisms contribute nothing in full solves.** Scylla and
`fpr_lp` produced no accepted incumbent in any full-limit run that carried them
and ship at effort zero; their implementations remain.

### Where it comes from

Which heuristic produced which solution, over the 214 instances the patched
arm made feasible (233 for vanilla's 211), read from the solution-source tags
of the log:

| | patched #First | #Best | vanilla #First | #Best |
|---|---|---|---|---|
| FJ | 114 | 20 | 97 | 10 |
| FPR | 16 | 2 | — | — |
| LocalMIP | 5 | 4 | — | — |
| HiGHS/other | 79 | **188** | 114 | **201** |

Ours find the first feasible solution on 135 of 214 instances against vanilla's
97 of 211, and hold the final best on 26 against 10. Inside the chain, FPR and
LocalMIP add to what FJ finds: on 71 of the 114 instances where FJ found the
first solution a later heuristic found a better one, LocalMIP on 62 and FPR on
16, and on those the median gap went from 0.624 at FJ's best to 0.382.

That does **not** make this a result about parallelism. Our FJ differs from
vanilla's in three confounded ways — 16 opportunistic workers against one call,
a per-worker budget totalling ~5x vanilla's single allowance, and the two
upstream defects the patch corrected at v0.1.0 ([#159](https://github.com/spoorendonk/mip-heuristics/issues/159),
[#160](https://github.com/spoorendonk/mip-heuristics/issues/160); upstream since
v1.16.0, so a v1.16.0 vanilla has them fixed too) — and vanilla
runs its own FJ, so the comparison already includes FJ-vs-FJ.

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

### GPU build

`-DMIP_HEURISTICS_CUDA=ON` builds two GPU paths into the same `highs`: HiGHS's cuPDLP backend, so every PDLP solve, Scylla's included, runs on the GPU, and the GPU FeasibilityJump climbers (`src/gpu/`) that `mip_heuristic_fj_gpu` races against CPU FJ. Nothing else changes: a GPU binary at default options runs no GPU code of ours, since both features ship off.

**Requirements.** nvcc, and `CUDA_HOME` exported (HiGHS derives its CUDA library and include paths from it). Its suite runs green with CUDA 13.1 on an RTX 5070 Ti (Linux, host GCC 15.2; #289, #302), and it was built and smoked on a laptop RTX 3060 with GCC 15 as nvcc's host compiler (#266); CUDA 13.0 fails CMake's nvcc check against glibc 2.42 or later (#289).

```bash
export CUDA_HOME=/usr/local/cuda
cmake -B build-gpu -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_CUDA=ON
cmake --build build-gpu -j$(nproc)
ldd build-gpu/bin/highs | grep cudart         # the binary links the CUDA runtime
```

Build into a tree of its own. `MIP_HEURISTICS_CUDA_ARCHITECTURES` (default `native`) picks the device code's targets for a machine other than the building one.

**A configure failure is fatal.** A missing nvcc or `CUDA_HOME`, or a HiGHS config that does not come out GPU-enabled, stops the configure: GPU or CPU PDLP is a compile-time `#ifdef` in HiGHS, so a silent fallback would yield a CPU binary that looks like a GPU one at the command line.

**At run time, without a usable device**, `mip_heuristic_fj_gpu` falls back to CPU FJ and warns `mip_heuristic_fj_gpu=true but the GPU FJ stopped (<reason>); FeasibilityJump runs on the CPU only.`, whose tail a CPU build's warning ends in too, and which the bench harness matches to drop the run. A failure after the climbers started warns `... climbers stopped mid-race` instead, and the run stands. The CUDA context is created once per process on a thread of its own, from before presolve; no FJ dispatch waits for it, but the solve's end does, so a solve shorter than the creation (about 0.1 to 0.9 s) ends when the creation does. A run with the option on is not reproducible, even at `threads=1`. Scylla's PDLP has no run-time CPU fallback in a GPU build. `docs/options.md` (`mip_heuristic_fj_gpu`) and `docs/method.md` (fj) have the details.

**Tests.** The device cases are tagged `[gpu]`, built only in a GPU tree, run serially, and fail rather than skip without a usable device. `git push` runs only the CPU tree's suite, so a change to `src/gpu/`, a `.cu`/`.cuh` file or the CUDA CMake runs `ctest --test-dir build-gpu` by hand ([`docs/development.md`](docs/development.md), GPU build).

### As a subproject

A parent project can pull this in with `FetchContent` (or `add_subdirectory`) and link the patched HiGHS library:

```cmake
include(FetchContent)
FetchContent_Declare(mip_heuristics
    GIT_REPOSITORY https://github.com/spoorendonk/mip-heuristics.git
    GIT_TAG        <commit>)
FetchContent_MakeAvailable(mip_heuristics)

target_link_libraries(my_solver PRIVATE highs)
```

`highs` (alias `highs::highs`) is the consumer-facing target: HiGHS v1.16.0 with the patch applied and the heuristics' objects compiled into it — both the core and the HiGHS adapter — built static. Installed, it links on its own: `pkg-config --libs highs` or a plain `-lhighs` needs nothing else of ours. Its interface carries HiGHS's include directories, so `#include "Highs.h"` works as is. As a subproject this project registers nothing of its own: no tests, bench or lint checks in the parent's ctest, no `lint` target, the fetched checkout's git hooks config left alone, and the instrumentation counters compiled out. HiGHS's own extra targets still come along as upstream defines them (`highs-bin`, the `highs_extras` library, CPack and install rules). `BUILD_TESTING`, `BUILD_SHARED_LIBS` and the other HiGHS switches are set only in this project's scope, so the parent's own values stand.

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

## Reproducing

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
[`docs/results.md`](docs/results.md) is the contract: what is
reproducible, what deliberately is not, and the stage-by-stage recipe. The runs
are 16-worker and therefore non-deterministic by design, so a re-run reproduces
the *result*, not the logs.

## Citing

Cite the paper for the result and the archived release for the code.
[`CITATION.cff`](https://github.com/spoorendonk/mip-heuristics/blob/main/CITATION.cff) carries the citation metadata in machine-readable
form — GitHub's "Cite this repository" button reads it.

The paper is **arXiv:2609.22938**, <https://arxiv.org/abs/2609.22938> (v1,
19 Sep 2026). Every number it reports was produced by release v0.1.0 of this
repository:

```bibtex
@misc{spoorendonk2026presolveheuristics,
  title        = {Presolve heuristics in {HiGHS}: implementation and computational study},
  author       = {Spoorendonk, Simon},
  year         = {2026},
  eprint       = {2609.22938},
  archivePrefix= {arXiv},
  primaryClass = {math.OC},
  url          = {https://arxiv.org/abs/2609.22938}
}
```

The archived code is on Zenodo. **v0.1.0 is [10.5281/zenodo.22837482](https://doi.org/10.5281/zenodo.22837482)**;
the concept DOI [10.5281/zenodo.22837481](https://doi.org/10.5281/zenodo.22837481)
always resolves to the latest version. The benchmark tables move with the code,
so cite the tag rather than `main`.

The heuristics themselves are the work of their authors — cite the source paper
for the one you are referring to, from the list below. The `mipfeas` benchmark,
its instance set and its metric are Bussieck and Dirkse's
([*Expanding the Focus*](https://www.gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/),
GAMS, 2026).

## References

1. **Salvagnin, Roberti, Fischetti (2025)** — *A fix-propagate-repair heuristic for mixed integer programming*. Mathematical Programming Computation, 17:111–139. DOI: [10.1007/s12532-024-00269-5](https://doi.org/10.1007/s12532-024-00269-5) — FPR and `fpr_lp`.

2. **Lin, Zou, Cai (2024)** — *An Efficient Local Search Solver for Mixed Integer Programming*. Proc. CP 2024, LIPIcs vol. 307, Article 19, pp. 19:1–19:19. DOI: [10.4230/LIPIcs.CP.2024.19](https://doi.org/10.4230/LIPIcs.CP.2024.19) — LocalMIP.

3. **Mexi, Besançon, Bolusani, Chmiela, Hoen, Gleixner (2023)** — *Scylla: a matrix-free fix-propagate-and-project heuristic for mixed-integer optimization*. OR Proceedings 2023, 57–63. DOI: [10.1007/978-3-031-58405-3_9](https://doi.org/10.1007/978-3-031-58405-3_9) — Scylla.

4. **Luteberget, Sartor (2023)** — *Feasibility Jump: an LP-free Lagrangian MIP heuristic*. Mathematical Programming Computation, 15:365–388. DOI: [10.1007/s12532-023-00234-8](https://doi.org/10.1007/s12532-023-00234-8) — FeasibilityJump.

All four are open access under CC BY 4.0 and the PDFs are in
[`docs/`](https://github.com/spoorendonk/mip-heuristics/tree/main/docs), which maps each paper to the source files that
implement it.

## Related Projects

- [**HiGHS**](https://github.com/ERGO-Code/HiGHS) — the solver these heuristics are compiled into, via a patched build of v1.16.0
- [**cuOpt**](https://github.com/NVIDIA/cuopt) — NVIDIA's GPU solver, with variants of LocalMIP and of the Scylla pump (arXiv:2510.20499)

## License

[MIT](https://github.com/spoorendonk/mip-heuristics/blob/main/LICENSE)
