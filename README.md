<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/logo-dark.svg">
  <img src="docs/figures/logo-light.svg" alt="" height="72">
</picture></p>

# mip-heuristics

<!-- docs:start -->
[![Docs](https://img.shields.io/badge/docs-spoorendonk.dk%2Fmip--heuristics-be123c.svg)](https://spoorendonk.dk/mip-heuristics/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.22938-b31b1b.svg)](https://arxiv.org/abs/2609.22938)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22837481.svg)](https://doi.org/10.5281/zenodo.22837481)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/spoorendonk/mip-heuristics/blob/main/LICENSE)

Primal heuristics for mixed-integer programming inside [HiGHS](https://github.com/ERGO-Code/HiGHS). FeasibilityJump, FPR, LocalMIP and Scylla, plus ruin-and-repair and recombination, run as one budgeted chain after presolve in a patched HiGHS v1.16.0. Use it as the `highs` command line, from Python, or as a C++ library. It accompanies [arXiv:2609.22938](https://arxiv.org/abs/2609.22938).

<!-- figure:start -->
<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/primal-gap-dark.svg">
  <img src="docs/figures/primal-gap-light.svg" alt="Primal gap over time on blp-ar98: with the heuristics a solution comes at 1.3 s and a gap near 2% at 82 s; HiGHS alone has none until 490 s." width="640">
</picture></p>
<!-- figure:end -->

## Problem

A mixed-integer program in HiGHS's form:

$$
\min_x \; c^\top x \quad \text{s.t.} \quad L \le Ax \le U, \quad l \le x \le u, \quad x_j \in \mathbb{Z} \ (j \in I)
$$

The heuristics look for a good feasible $x$ early. A run is scored by its primal integral $P = \frac{1}{T}\int_0^T \gamma(t)\,dt$, with $T$ the time limit and $\gamma(t)$ the primal gap of the incumbent at time $t$, as the `mipfeas` benchmark defines it: $\max\{0,\ (z - z^*) / \max(|z|, |z^*|, 1)\}$ against the reference objective $z^*$, rounded to six decimals, 1 when the two have opposite signs, and 2 before the first incumbent. $P$ lies in $[0, 2]$; lower is better.

## Method

The chain runs after HiGHS's presolve, before the root LP, each heuristic on parallel workers sharing one solution pool:

1. **FeasibilityJump** (Luteberget and Sartor, 2023): LP-free jump moves on a weighted violation.
2. **FPR** (Salvagnin, Roberti and Fischetti, 2025): fix, propagate, repair.
3. **LocalMIP** (Lin, Zou and Cai, 2024): local search with lift and breakthrough moves.
4. **Scylla** (Mexi et al., 2023): fix-propagate-and-project around a PDLP pump; off by default.
5. **Ruin-and-repair** and **recombination**: from the pool's best point and from pairs of pool points; off by default.

A heuristic's budget is its effort times `nnz << 10`, vanilla HiGHS's own FeasibilityJump limit, and it runs only if its effort is above zero. The defaults run FJ, FPR and LocalMIP; their efforts and patiences were tuned on 90 instances and confirmed on the other 143. Details, pseudocode and the other features: [Method](docs/method.md).

## Results

The paired primal integral of the patched HiGHS over vanilla HiGHS on `mipfeas` (below 1: the heuristics ahead):

<!-- results:start -->
| Instances | n | Primal-integral ratio | 95% CI | Better / tied / worse |
|---|---|---|---|---|
| All | 233 | 0.763 | [0.684, 0.852] | 114 / 24 / 95 |
| Held-out | 143 | 0.871 | [0.782, 0.970] | 63 / 19 / 61 |
<!-- results:end -->

Setup: the 233 MIPLIB 2017 instances of `mipfeas`, 600 s, one seed, 16 workers, release v0.1.0 on HiGHS v1.15.1; held-out instances were not used for tuning ([Results](docs/results.md) also gives the 95 never seen before the final run).
The heuristics reach a good solution sooner; at the time limit the patched solver is slightly ahead.
Later releases have not been benchmarked yet; from v0.1.10 on they run on HiGHS v1.16.0. [Results](docs/results.md) has the full table and how to reproduce it.

## Usage

Build the `highs` command line, or install the Python package (both compile the patched HiGHS):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
pip install git+https://github.com/spoorendonk/mip-heuristics
```

The heuristics' options are HiGHS options, set in an options file, not as command-line flags. A patched binary says so on the third line of its log:

```console
$ printf 'mip_heuristic_fj_effort = 0\nmip_heuristic_local_mip_effort = 0\n' > run.opts
$ ./build/bin/highs --options_file run.opts model.mps
Running HiGHS 1.16.0 (git hash: …): Copyright (c) 2026 under MIT licence terms
Includes third-party software components, see THIRD_PARTY_NOTICES.md for full details
mip-heuristics patch active (custom MIP presolve heuristics; spoorendonk/mip-heuristics)
```

From Python, the package is HiGHS's own `highspy` built against the patched HiGHS, under the name `mip_heuristics`:

```python
from mip_heuristics import Highs

h = Highs()
h.setOptionValue("mip_heuristic_fj_effort", 0.0)  # FJ off, the rest at the defaults
h.readModel("model.mps")
h.run()
print(h.getModelStatus(), h.getInfo().objective_function_value)
```

From C++, link the `highs` target this project builds:

```cmake
include(FetchContent)
FetchContent_Declare(mip_heuristics
    GIT_REPOSITORY https://github.com/spoorendonk/mip-heuristics.git
    GIT_TAG        v0.1.12)
FetchContent_MakeAvailable(mip_heuristics)
target_link_libraries(my_solver PRIVATE highs)
```

More: [Quick reference](docs/quickref.md) · [Options](docs/options.md) · [Results](docs/results.md) · [Method](docs/method.md).

## Citing

Cite the paper for the results and the archived release for the code. GitHub's *Cite this repository* reads [`CITATION.cff`](https://github.com/spoorendonk/mip-heuristics/blob/main/CITATION.cff).

```bibtex
@misc{spoorendonk2026presolveheuristics,
  title         = {Presolve heuristics in {HiGHS}: implementation and computational study},
  author        = {Spoorendonk, Simon},
  year          = {2026},
  eprint        = {2609.22938},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url           = {https://arxiv.org/abs/2609.22938}
}
```

```bibtex
@software{spoorendonk2026mipheuristics,
  title     = {mip-heuristics},
  author    = {Spoorendonk, Simon},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22837481},
  url       = {https://doi.org/10.5281/zenodo.22837481}
}
```

The heuristics are their authors' work: cite the paper of the one you use ([References](docs/method.md#references)). The `mipfeas` benchmark and its metric are Bussieck and Dirkse's ([*Expanding the Focus*](https://www.gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/), GAMS, 2026).

## License

MIT. See [LICENSE](https://github.com/spoorendonk/mip-heuristics/blob/main/LICENSE).
