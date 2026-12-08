# mip-heuristics

<!-- docs:start -->
*Primal heuristics for mixed-integer programming*

[![Docs](https://img.shields.io/badge/docs-spoorendonk.dk%2Fmip--heuristics-be123c.svg)](https://spoorendonk.dk/mip-heuristics/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.22938-b31b1b.svg)](https://arxiv.org/abs/2609.22938)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22837481.svg)](https://doi.org/10.5281/zenodo.22837481)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/spoorendonk/mip-heuristics/blob/main/LICENSE)

Primal heuristics for mixed-integer programming inside [HiGHS](https://github.com/ERGO-Code/HiGHS). FeasibilityJump, FPR, LocalMIP and Scylla, plus ruin-and-repair and recombination, run as one budgeted chain after presolve in a patched HiGHS v1.16.1. Use it as the `highs` command line, from Python, or as a C++ library. It accompanies [arXiv:2609.22938](https://arxiv.org/abs/2609.22938).

<!-- figure:start -->
<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/primal-gap-dark.svg">
  <img src="docs/figures/primal-gap-light.svg" alt="Primal gap over time on lectsched-5-obj: with the heuristics a solution comes at 1.6 s and the gap falls in steps to 0.47, primal integral 0.63; HiGHS alone has none until 413 s and ends at 0.76, primal integral 1.62." width="640">
</picture></p>
<p align="center"><em>Primal gap over 600 s on the <code>mipfeas</code> instance <code>lectsched-5-obj</code>: the shaded area is each run's primal integral times 600 s.</em></p>
<!-- figure:end -->

## Problem

A mixed-integer program in HiGHS's form:

$$
\begin{aligned}
\min \quad & c^\top x \\
\text{s.t.} \quad
& L \le Ax \le U \\
& l \le x \le u \\
& x_j \in \mathbb{Z} && \forall j \in I
\end{aligned}
$$

The heuristics look for a good feasible $x$ early. A run is scored by its primal integral $P = \frac{1}{T}\int_0^T \gamma(t)\ dt$, with $T$ the time limit and $\gamma(t)$ the primal gap of the incumbent at time $t$, as the `mipfeas` benchmark defines it: $\max\lbrace 0,\ (z - z^\ast) / \max(|z|, |z^\ast|, 1)\rbrace$ against the reference objective $z^\ast$, rounded to six decimals, 1 when the two have opposite signs, and 2 before the first incumbent. $P$ lies in $[0, 2]$; lower is better.

## Method

The heuristics follow their sources, with the departures the Method page lists; new here is the chain: after HiGHS's presolve and before the root LP, each heuristic runs on parallel workers sharing one solution pool, under one budget unit:

1. **FeasibilityJump** (Luteberget and Sartor, 2023): LP-free jump moves on a weighted violation.
2. **FPR** (Salvagnin, Roberti and Fischetti, 2025): fix, propagate, repair.
3. **LocalMIP** (Lin, Zou and Cai, 2024): local search with lift and breakthrough moves.
4. **Scylla** (Mexi et al., 2023): fix-propagate-and-project around a PDLP pump; off by default.
5. **Ruin-and-repair** and **recombination** (after NVIDIA cuOpt): from the pool's best point and from pairs of pool points; off by default.

A heuristic's budget is its effort times `nnz << 10`, vanilla HiGHS's own FeasibilityJump limit, and it runs only if its effort is above zero. The defaults run FJ, FPR and LocalMIP; their efforts and patiences were tuned on 90 instances and confirmed on the other 143. Details, pseudocode and the other features: [Method](docs/method.md).

## Results

The paired primal integral of the patched HiGHS over unpatched HiGHS v1.16.1 on the 25 hardest `mipfeas` instances (below 1: the heuristics ahead):

<!-- results-hard:start -->
| Instances | n | Primal-integral ratio | 95% CI (Student t) | Better / tied / worse | Feasible, patched / vanilla |
|---|---|---|---|---|---|
| Hard 25 | 25 | 0.472 | [0.257, 0.867] | 11 / 11 / 3 | 13 / 6 |
<!-- results-hard:end -->

Setup: the 25 `mipfeas` instances with vanilla HiGHS's largest primal integral in the full run below, 600 s, one seed, 16 threads on an AMD Ryzen 9 3950X (16 cores) with an NVIDIA GeForce RTX 5070 Ti; the code after release v0.1.12, CUDA build, at default options, against unpatched HiGHS v1.16.1 at default options. The list was picked for vanilla's poor showing, so it favours the heuristics. The CUDA build's defaults add the GPU race and two long-lived threads beside the 16.

Over all of `mipfeas`, release v0.1.0 against unpatched HiGHS v1.15.1:

<!-- results:start -->
| Instances | n | Primal-integral ratio | 95% CI | Better / tied / worse |
|---|---|---|---|---|
| All | 233 | 0.763 | [0.684, 0.852] | 114 / 24 / 95 |
| Held-out | 143 | 0.871 | [0.782, 0.970] | 63 / 19 / 61 |
<!-- results:end -->

Setup: the 233 MIPLIB 2017 instances of `mipfeas`, 600 s, one seed, 16 workers on an AMD Ryzen 9 3950X (16 cores), release v0.1.0 on HiGHS v1.15.1 against unpatched HiGHS v1.15.1 at default options; held-out instances were not used for tuning ([Results](docs/results.md) also gives the 95 never seen before the final run).
The heuristics reach a good solution sooner; at the time limit the patched solver is slightly ahead.
[Results](docs/results.md) has the full tables and how to reproduce them.

## Usage

```bash
pip install git+https://github.com/spoorendonk/mip-heuristics    # the Python package; compiles the patched HiGHS
```

In a clone, with `./build/bin/highs` built as in the [quick reference](docs/quickref.md). The patch's options are HiGHS options, set in an options file:

```console
$ printf 'mip_heuristic_fj_effort = 0\nmip_heuristic_local_mip_effort = 0\n' > run.opts
$ ./build/bin/highs --options_file run.opts model.mps
Running HiGHS 1.16.1 (git hash: …): Copyright (c) 2026 under MIT licence terms
Includes third-party software components, see THIRD_PARTY_NOTICES.md for full details
mip-heuristics patch active (custom MIP presolve heuristics; spoorendonk/mip-heuristics)
```

```python
from mip_heuristics import Highs  # HiGHS's highspy, built on the patched HiGHS

h = Highs()
h.setOptionValue("mip_heuristic_fj_effort", 0.0)  # FJ off, the rest at the defaults
h.readModel("model.mps")
h.run()
print(h.getModelStatus(), h.getInfo().objective_function_value)
```

More: [Quick reference](docs/quickref.md) · [Options](docs/options.md) · [Results](docs/results.md) · [Method](docs/method.md) · [C++ reference](docs/cpp.md).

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
