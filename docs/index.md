# mip-heuristics

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- docs:start -->
:end-before: <!-- figure:start -->
```

% Drawn by figures/make_figure.py from the v0.1.0 headline runs; one copy per colour mode.

```{figure} figures/primal-gap-light.svg
:figclass: only-light
:align: center
:width: 640px
:alt: Primal gap over time on lectsched-5-obj: with the heuristics a solution comes at 1.6 s and the gap falls in steps to 0.47, primal integral 0.63; HiGHS alone has none until 413 s and ends at 0.76, primal integral 1.62.

Primal gap over 600 s on the `mipfeas` instance `lectsched-5-obj`, HiGHS with and
without the heuristics (v0.1.0, 16 workers): the shaded area is each run's
primal integral times 600 s.
```

```{figure} figures/primal-gap-dark.svg
:figclass: only-dark
:align: center
:width: 640px
:alt: Primal gap over time on lectsched-5-obj: with the heuristics a solution comes at 1.6 s and the gap falls in steps to 0.47, primal integral 0.63; HiGHS alone has none until 413 s and ends at 0.76, primal integral 1.62.

Primal gap over 600 s on the `mipfeas` instance `lectsched-5-obj`, HiGHS with and
without the heuristics (v0.1.0, 16 workers): the shaded area is each run's
primal integral times 600 s.
```

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- figure:end -->
```

```{toctree}
:hidden:

quickref
options
results
method
cpp
```
