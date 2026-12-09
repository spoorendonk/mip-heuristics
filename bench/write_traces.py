#!/usr/bin/env python3
"""Write a run's per-solve traces beside its per-run CSV, from the raw logs.

    bench/write_traces.py RESULTS_DIR --run 463 --runs-csv bench/hard25/runs.csv

A per-run CSV (`analyze_results.py --csv`) keeps each solve's scores, not its
trace, so an analysis the scores do not cover (another time limit, primal
curves, the P-D integral, a reading at the limit) needs the logs.
`traces.csv`, beside the per-run CSV, keeps them: one `incumbent` row per
solution the log recorded, with the dual bound HiGHS printed beside it, then
one `end` row with the solve time and final bounds, for a run whose log
reached its Solving report (not one killed before it, or cut short with no
marker).  Nothing is cut at the limit; the reader applies whatever
rule they need.  An empty `primal` or `dual` is one the log gives none for.

The solves are the per-run CSV's rows, each read from
`RESULTS_DIR/<config>/seed<N>/<instance>.log`, the layout `run_benchmark.py`
writes; a missing log is an error.  `run` labels the run (its issue number).
Rows already in `traces.csv` under another label are kept, and those under
this one are replaced, so a later run's traces are appended the same way.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_highs_log import KILLED_STATUS, SolveResult, parse_log_file

TRACE_FIELDS = ["run", "config", "seed", "instance", "event", "time", "primal", "dual"]


def _bound(v: float) -> str:
    return repr(v) if math.isfinite(v) else ""


def trace_rows(key: dict[str, str], r: SolveResult) -> list[dict[str, str]]:
    """One solve's rows: its incumbents as logged, then its return."""
    rows = [
        key
        | {
            "event": "incumbent",
            "time": repr(inc.time),
            "primal": repr(inc.objective),
            "dual": _bound(inc.dual_bound),
        }
        for inc in r.incumbents
    ]
    # The parser sets a status only from a Solving report, except for a run
    # killed without one; without a report the solve time is the parser's 0.
    if r.status and r.status != KILLED_STATUS:
        rows.append(
            key
            | {
                "event": "end",
                "time": repr(r.solve_time),
                "primal": _bound(r.primal_bound),
                "dual": _bound(r.dual_bound),
            }
        )
    return rows


def write_traces(results_dir: str, run: str, runs_csv: str, traces_csv: str) -> int:
    """Replace `run`'s rows in `traces_csv` with the solves of `runs_csv`.

    Returns the number of rows written for `run`.
    """
    with open(runs_csv, newline="") as f:
        solves = [
            (row["config"], row["seed"], row["instance"]) for row in csv.DictReader(f)
        ]
    new: list[dict[str, str]] = []
    for config, seed, inst in solves:
        log = os.path.join(results_dir, config, f"seed{seed}", f"{inst}.log")
        if not os.path.isfile(log):
            raise FileNotFoundError(
                f"{runs_csv} lists {config}/seed{seed}/{inst}: no {log}"
            )
        key = {"run": run, "config": config, "seed": seed, "instance": inst}
        new.extend(trace_rows(key, parse_log_file(log)))
    kept: list[dict[str, str]] = []
    if os.path.exists(traces_csv):
        with open(traces_csv, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != TRACE_FIELDS:
                raise ValueError(
                    f"{traces_csv}: columns {reader.fieldnames}, not {TRACE_FIELDS}"
                )
            kept = [row for row in reader if row["run"] != run]
    # Other runs' rows are in the file: replace it whole, never truncate it.
    partial = traces_csv + ".partial"
    with open(partial, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
        w.writeheader()
        w.writerows(kept + new)
    os.replace(partial, traces_csv)
    return len(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "results_dir", help="Results tree: <config>/seed<N>/<instance>.log"
    )
    parser.add_argument(
        "--run", required=True, help="The run's label, its issue number"
    )
    parser.add_argument(
        "--runs-csv",
        required=True,
        help="The run's per-run CSV (analyze_results.py --csv)",
    )
    parser.add_argument(
        "--traces", default=None, help="Output (default: traces.csv beside --runs-csv)"
    )
    args = parser.parse_args()
    traces = args.traces or os.path.join(os.path.dirname(args.runs_csv), "traces.csv")
    try:
        n = write_traces(args.results_dir, args.run, args.runs_csv, traces)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Wrote {n} rows of run {args.run} to {traces}", file=sys.stderr)


if __name__ == "__main__":
    main()
