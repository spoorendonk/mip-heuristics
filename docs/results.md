# Results

- **Metric**: the primal integral, divided by the time limit, so it lies in [0, 2] ([Problem](index.md#problem)), with the `mipfeas` benchmark's own reference objectives.
- **Comparison**: paired per instance on the log ratio at shift 0.001, patched over vanilla, so below 1 means the heuristics are ahead.

## The 25 hardest instances, HiGHS v1.16.1

The 25 `mipfeas` instances with vanilla HiGHS's largest primal integral in the full run below, 600 s, one seed, 16 threads on an AMD Ryzen 9 3950X (16 cores) with an NVIDIA GeForce RTX 5070 Ti. The code after release v0.1.12, CUDA build, at default options, against an unpatched HiGHS v1.16.1 at default options. One solve at a time, pinned to one CPU per physical core.

- **Interval**: the Student-t 95% one, since 25 instances are few.
- **Threads**: the CUDA build's defaults add the GPU race and two long-lived threads beside the 16 workers, so the patched arm keeps more cores busy.
- **Selection**: the list was picked for vanilla's poor showing, in another run on HiGHS v1.15.1, so the ratio favours the heuristics and says nothing about `mipfeas` as a whole.

<!-- results-hard:start -->
| Instances | n | Primal-integral ratio | 95% CI (Student t) | Better / tied / worse | Feasible, patched / vanilla |
|---|---|---|---|---|---|
| Hard 25 | 25 | 0.472 | [0.257, 0.867] | 11 / 11 / 3 | 13 / 6 |
<!-- results-hard:end -->

## All of `mipfeas`, release v0.1.0

`mipfeas`: 233 MIPLIB 2017 instances, 600 s, one seed, 16 workers, CPU build on an AMD Ryzen 9 3950X (16 cores). Release v0.1.0 on HiGHS v1.15.1 against an unpatched HiGHS v1.15.1 at default options.

- **Interval**: the normal 95% one.
- **Sets**: the tuning set is the 90 instances the defaults were tuned on, and held-out is the other 143. Unseen is held-out less the 48 also used to choose between the final candidates.

<!-- results-full:start -->
| Instances | n | Primal-integral ratio | 95% CI | Better / tied / worse |
|---|---|---|---|---|
| All | 233 | 0.763 | [0.684, 0.852] | 114 / 24 / 95 |
| Held-out | 143 | 0.871 | [0.782, 0.970] | 63 / 19 / 61 |
| Tuning | 90 | 0.619 | [0.496, 0.772] | 51 / 5 / 34 |
| Unseen | 95 | 0.861 | [0.746, 0.994] | 43 / 11 / 41 |
<!-- results-full:end -->

## Known issues

- Later releases, from v0.1.10 on HiGHS v1.16, are not in the table over all of `mipfeas`.
- The runs use 16 workers and are not deterministic, so a rerun reproduces the result, not the logs.
- The tuning set was drawn from instances some heuristic solves alone, so its row overstates the gain. The held-out row is the fair estimate.

## Reproduce

```bash
# The tables above, from the committed per-run CSVs (a test runs this)
python3 bench/analyze_results.py --check README.md docs/results.md
```

The 25 hardest, about 8.5 hours: the binary built at the commit `bench/hard25/README.md` names, in a CUDA build tree of its own, and the harness run from main:

```bash
git checkout <the commit bench/hard25/README.md names>
export CUDA_HOME=/usr/local/cuda
cmake -B build-gpu -DCMAKE_BUILD_TYPE=Release -DMIP_HEURISTICS_CUDA=ON
cmake --build build-gpu -j$(nproc)
git checkout main
bash bench/download_miplib.sh
# Vanilla then patched per instance, one solve at a time, one CPU per physical core
nice -n 19 taskset -c 0-15 python3 bench/run_benchmark.py --instances bench/hard25/instances.txt --configs vanilla all --interleave --binary build-gpu/bin/highs --vanilla-binary /path/to/unpatched/highs-1.16.1 --time-limit 600 --seeds 0 --threads 16 --output bench/results/hard25
python3 bench/analyze_results.py bench/results/hard25 --configs vanilla all --time-limit 600 --csv bench/hard25/runs.csv
```

All of `mipfeas`, at the release in a build tree of its own: the MIPLIB instances once per machine (3.5 GB), then both arms at 600 s, about 77 hours:

```bash
git checkout v0.1.0
cmake -B build-v0.1.0 -DCMAKE_BUILD_TYPE=Release
cmake --build build-v0.1.0 -j$(nproc)
bash bench/download_miplib.sh
export MIPFEAS_BINARY=$PWD/build-v0.1.0/bin/highs MIPFEAS_VANILLA_BINARY=/path/to/unpatched/highs-1.15.1
bench/run_mipfeas.sh next 24
bench/run_mipfeas.sh status
# The per-run CSV, from those runs, back on main
git checkout main
python3 bench/analyze_results.py bench/results/mipfeas --configs all vanilla --time-limit 600 --csv bench/headline/runs.csv
```
