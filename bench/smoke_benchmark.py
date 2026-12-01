#!/usr/bin/env python3
"""A seconds-long slice of the benchmark, through the harness that ran it.

Runs ``run_benchmark.py`` on two of HiGHS's bundled instances, presolve-only
at the shipped defaults, then scores the tree with ``analyze_results.py`` into
a per-run CSV, and checks each run was parsed and scored.  It keeps the
harness behind ``bench/headline/`` working; it measures nothing.  The
``bench_smoke`` ctest.  Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
INSTANCES = ("egout", "flugpl")
TIME_LIMIT = "10"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", required=True, help="the patched highs executable")
    parser.add_argument(
        "--instances-dir", required=True, help="HiGHS's check/instances"
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="scratch directory, wiped"
    )
    args = parser.parse_args()

    shutil.rmtree(args.work, ignore_errors=True)
    args.work.mkdir(parents=True)
    names = args.work / "instances.txt"
    names.write_text("\n".join(INSTANCES) + "\n")
    results = args.work / "results"
    runs = args.work / "runs.csv"
    subprocess.run(
        [
            sys.executable, str(BENCH / "run_benchmark.py"),
            "--instances", str(names),
            "--binary", args.binary,
            "--data-dir", args.instances_dir,
            "--time-limit", TIME_LIMIT,
            "--output", str(results),
            "--configs", "all",
            "--extra-options", "mip_heuristic_presolve_only=true",
        ],
        check=True,
    )  # fmt: skip
    subprocess.run(
        [
            sys.executable, str(BENCH / "analyze_results.py"), str(results),
            "--configs", "all",
            "--time-limit", TIME_LIMIT,
            "--formula", "campaign",
            "--csv", str(runs),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )  # fmt: skip
    with runs.open(newline="") as f:
        rows = {row["instance"]: row for row in csv.DictReader(f)}
    if sorted(rows) != sorted(INSTANCES):
        print(f"scored {sorted(rows)}, expected {sorted(INSTANCES)}")
        return 1
    for name, row in rows.items():
        if row["status"] not in ("Solution limit reached", "Optimal"):
            print(f"{name}: status {row['status']!r}, expected a presolve-only stop")
            return 1
    print(f"bench smoke: {len(rows)} presolve-only runs parsed and scored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
