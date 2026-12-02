#!/usr/bin/env python3
"""Write the Method page's numbers from runs, from committed per-run rows.

Each number sits between inline markers, `<!-- num:NAME -->` and
`<!-- /num -->`, and is built from `bench/ablation_fprlp/runs.csv`, which
`bench/analyze_ablation_c.py rows` writes from the two `fpr_lp` stages' logs.
`--check` fails when the page differs from what the rows give; `--write`
rewrites it.

The page's other numbers from runs have no committed rows yet. `NOT_YET_BACKED`
lists them: the check prints them, and fails when one is no longer on the page,
so the list goes when they do. A number typed in by hand later is not found by
the check; it is marked or listed in the commit that adds it.

Usage:
    bench/method_numbers.py [--write] [docs/method.md]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FPR_LP_ROWS = ROOT / "bench" / "ablation_fprlp" / "runs.csv"
MARKER = re.compile(r"<!-- num:([\w-]+) -->(.*?)<!-- /num -->")

# The page's numbers from runs whose rows are not committed: each a fragment of
# the page, and the runs it comes from.
NOT_YET_BACKED = (
    ("no accepted incumbent in about 380 runs", "Scylla in the chain"),
    (
        "active on 5 to 8 and gained nothing, primal-integral ratio 1.005 [0.972, 1.041]",
        "ruin-and-repair",
    ),
    (
        "active on 4 to 8 and gained nothing, ratio 1.037 [1.004, 1.071]",
        "recombination",
    ),
    ("(7.8 to 17.4 s)", "early FJ, presolve times"),
    ("2.19 [1.68, 2.86] times early FJ's", "early FJ"),
    ("0.984 [0.949, 1.020] on 25 instances", "Scylla's cuOpt-style pump"),
    ("in 25 race runs on 5 instances", "GPU FJ race"),
    ("FJ took 1.53x its wall time", "GPU FJ race on swath3"),
    ("no gap difference outside noise on 90 instances", "LocalMIP's restart arms"),
    ("about 25x cheaper than a full solve", "the presolve-only measurement mode"),
)


def fpr_lp_numbers(rows_csv: Path) -> dict[str, str]:
    """`fpr_lp`'s verdict: yields in the chain over the paired C1 runs, and alone in C0."""
    by_stage: dict[str, dict[str, int]] = defaultdict(dict)
    with rows_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            by_stage[row["stage"]][row["instance"]] = int(row["yields"])
    capability, control, arm = (by_stage[s] for s in ("capability", "control", "arm"))
    paired = control.keys() & arm.keys()
    if not capability or not paired:
        sys.exit(f"{rows_csv}: needs capability rows and paired control and arm rows")
    yielded = sum(1 for y in capability.values() if y > 0)
    return {
        "fprlp-chain-yielded": str(sum(1 for i in paired if arm[i] > 0)),
        "fprlp-chain-runs": str(len(paired)),
        "fprlp-alone-share": f"{yielded / len(capability):.0%}",
        "fprlp-alone-instances": str(len(capability)),
    }


def check(page: Path, numbers: dict[str, str], write: bool) -> int:
    text = page.read_text()
    failed = 0
    seen = [m.group(1) for m in MARKER.finditer(text)]
    for name in sorted(set(seen) - numbers.keys()):
        print(f"{page}: marker num:{name} has no number to write")
        failed = 1
    for name in sorted(numbers.keys() - set(seen)):
        print(f"{page}: no marker num:{name}")
        failed = 1

    def built(m: re.Match[str]) -> str:
        value = numbers.get(m.group(1), m.group(2))
        return f"<!-- num:{m.group(1)} -->{value}<!-- /num -->"

    expected = MARKER.sub(built, text)
    if expected != text:
        if write:
            page.write_text(expected)
            print(f"{page}: numbers rewritten from {FPR_LP_ROWS.relative_to(ROOT)}")
        else:
            for m in MARKER.finditer(text):
                if m.group(2) != numbers.get(m.group(1), m.group(2)):
                    print(
                        f"{page}: num:{m.group(1)} is {m.group(2)!r}, the rows give {numbers[m.group(1)]!r}"
                    )
            failed = 1
    for fragment, source in NOT_YET_BACKED:
        if fragment in text:
            print(f"{page}: not yet backed by committed rows ({source}): {fragment}")
        else:
            print(
                f"{page}: {fragment!r} is no longer on the page: take it off NOT_YET_BACKED"
            )
            failed = 1
    if not failed:
        print(f"{page}: every marked number matches the rows")
    return failed


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("page", nargs="?", type=Path, default=ROOT / "docs" / "method.md")
    p.add_argument("--write", action="store_true", help="rewrite the numbers in place")
    args = p.parse_args()
    return check(args.page, fpr_lp_numbers(FPR_LP_ROWS), args.write)


if __name__ == "__main__":
    sys.exit(main())
