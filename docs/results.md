# Results

`mipfeas`: 233 MIPLIB 2017 instances, 600 s, one seed, 16 workers, CPU build. Release v0.1.0 on HiGHS v1.15.1 against an unpatched HiGHS v1.15.1 at default options.

- **Metric**: the primal integral, divided by the time limit, so it lies in [0, 2] ([Problem](index.md#problem)), with the benchmark's own reference objectives.
- **Comparison**: paired per instance on the log ratio at shift 0.001, patched over vanilla, so below 1 means the heuristics are ahead. The interval is the normal 95% one.
- **Sets**: the tuning set is the 90 instances the defaults were tuned on, and held-out is the other 143.

## Known issues

- These are v0.1.0's numbers. Releases since run on HiGHS v1.16.0 and have not been benchmarked.
- The runs use 16 workers and are not deterministic, so a rerun reproduces the result, not the logs.
- The tuning set was drawn from instances some heuristic solves alone, so its row overstates the gain. The held-out row is the fair estimate.

## Primal integral

<!-- results-full:start -->
| Instances | n | Primal-integral ratio | 95% CI | Better / tied / worse |
|---|---|---|---|---|
| All | 233 | 0.763 | [0.684, 0.852] | 114 / 24 / 95 |
| Held-out | 143 | 0.871 | [0.782, 0.970] | 63 / 19 / 61 |
| Tuning | 90 | 0.619 | [0.496, 0.772] | 51 / 5 / 34 |
<!-- results-full:end -->

## Reproduce

```bash
# The tables above, from the committed per-run CSV (a test runs this)
python3 bench/analyze_results.py --check README.md docs/results.md
# The per-run CSV, from a results tree of 233 runs per arm
python3 bench/analyze_results.py bench/results/mipfeas --configs all vanilla --time-limit 600 --csv bench/headline/runs.csv
# The runs: the MIPLIB instances once per machine (3.5 GB), then both arms at 600 s, about 77 hours in all
bash bench/download_miplib.sh
export MIPFEAS_VANILLA_BINARY=/path/to/unpatched/highs
bench/run_headline.sh next 24
bench/run_headline.sh status
```
