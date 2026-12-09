# The hard-25 run: the shipped defaults against HiGHS v1.16.1

`instances.txt` is the list (its header gives the selection rule and its
caveat). `runs.csv` is the run's per-run rows, `analyze_results.py --csv`
output copied unedited from the results tree; the README's and
`docs/results.md`'s hard-25 table is generated from it
(`analyze_results.py --check ... --write`, ctest `results_tables`).
`traces.csv` is each solve's incumbents and end row from the raw logs,
uncut at the limit (a solve killed before its report has no end row, and
no rows at all without an incumbent), written
by `bench/write_traces.py <tree> --run 463 --runs-csv bench/hard25/runs.csv`.

- **Arms**: `all`, mip-heuristics main at 5a89b63 (HiGHS v1.16.1,
  PATCH_VERSION 84), which the pages report as release v0.1.13: v0.1.13
  differs from it only in comments, one option's description and the
  PATCH_VERSION bump that description needs (85), so a default run is the
  same. Release CUDA build at
  default options, so long-lived
  mode with the GPU race and 2 long-lived threads; `vanilla`, stock HiGHS
  v1.16.1 (ae2dc9e), unpatched, at default options.
- **Protocol**: 600 s, seed 0, `--threads 16`, one solve at a time, vanilla
  then `all` per instance, `taskset -c 0-15` (one CPU per physical core),
  nice 19, boost on, on simon-workstation (Ryzen 9 3950X, RTX 5070 Ti).
- **Report**: issue #463, with the arms table, busy CPUs, late returns,
  kills (square41, both arms, at the harness's 1020 s), foreign-load checks
  and the two pairs rerun for load.
