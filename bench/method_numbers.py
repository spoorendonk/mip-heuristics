#!/usr/bin/env python3
"""Write the Method page's numbers from runs, from committed per-run rows.

Each number sits between inline markers, `<!-- num:NAME -->` and
`<!-- /num -->`, and is built from `bench/ablation_fprlp/runs.csv`, which
`bench/analyze_ablation_c.py rows` writes from `fpr_lp`'s capability stage's
logs. A plain run fails when the page differs from what the rows give, or
when a marker is missing, unknown or unclosed; `--write` rewrites the numbers,
and refuses while a marker is wrong.

The page's other numbers from runs have no committed rows that back them.
`NOT_YET_BACKED` lists them: the check prints them, and fails when one is no
longer on the page, so the list goes when they do. A number typed in by hand
later is not found by the check; it is marked or listed in the commit that
adds it.

Usage:
    bench/method_numbers.py [--write] [docs/method.md]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FPR_LP_ROWS = ROOT / "bench" / "ablation_fprlp" / "runs.csv"
# A value holds no `<` and no newline, so an unclosed marker cannot swallow
# the prose and markers after it.
MARKER = re.compile(r"<!-- num:([\w-]+) -->([^<\n]*)<!-- /num -->")
OPENER = re.compile(r"<!-- num:([\w-]+) -->")

# The page's numbers from runs that no committed rows back: each a fragment of
# the page, and the runs it comes from.
NOT_YET_BACKED = (
    (
        "no accepted incumbent in about 380 runs while dispatching on every solve",
        "Scylla in the chain",
    ),
    (
        "active on 5 to 8 and gained nothing, primal-integral ratio 1.005 [0.972, 1.041]",
        "ruin-and-repair",
    ),
    (
        "active on 4 to 8 and gained nothing, ratio 1.037 [1.004, 1.071]",
        "recombination",
    ),
    (
        "no accepted incumbent in 49 paired runs, dominated by RENS and RINS",
        (
            "fpr_lp in the chain: the logged arm ran with fpr_lp off (the retired "
            "suite option), so its rows do not back it"
        ),
    ),
    ("(7.8 to 17.4 s)", "early FJ, presolve times"),
    ("2.19 [1.68, 2.86] times early FJ's", "early FJ"),
    (
        (
            "0.984 [0.949, 1.020] on 25 instances (60 s, 3 seeds, GPU build), and "
            "neither pump produced an improving incumbent"
        ),
        "Scylla's cuOpt-style pump",
    ),
    (
        "in 25 race runs on 5 instances, presolve-only, no GPU worker took a step",
        "GPU FJ race",
    ),
    ("FJ took 1.53x its wall time", "GPU FJ race on swath3"),
    ("no gap difference outside noise on 90 instances", "LocalMIP's restart arms"),
    ("about 25x cheaper than a full solve", "the presolve-only measurement mode"),
)


def fpr_lp_numbers(rows_csv: Path) -> dict[str, str]:
    """`fpr_lp` alone (stage C0): the share of instances it yielded on."""
    with rows_csv.open(newline="") as f:
        capability = [
            int(r["yields"]) for r in csv.DictReader(f) if r["stage"] == "capability"
        ]
    if not capability:
        sys.exit(f"{rows_csv}: no capability rows")
    yielded = sum(1 for y in capability if y > 0)
    return {
        "fprlp-alone-share": f"{yielded / len(capability):.0%}",
        "fprlp-alone-instances": str(len(capability)),
    }


def check(page: Path, numbers: dict[str, str], write: bool) -> int:
    text = page.read_text()
    failed = 0
    opened = [m.group(1) for m in OPENER.finditer(text)]
    closed = [m.group(1) for m in MARKER.finditer(text)]
    for name in sorted(set(opened) - set(closed)):
        print(f"{page}: marker num:{name} is not closed on its line")
        failed = 1
    for name in sorted(set(opened) - numbers.keys()):
        print(f"{page}: marker num:{name} has no number to write")
        failed = 1
    for name in sorted(numbers.keys() - set(opened)):
        print(f"{page}: no marker num:{name}")
        failed = 1

    def built(m: re.Match[str]) -> str:
        value = numbers.get(m.group(1), m.group(2))
        return f"<!-- num:{m.group(1)} -->{value}<!-- /num -->"

    expected = MARKER.sub(built, text)
    if expected != text:
        if write and not failed:
            page.write_text(expected)
            print(f"{page}: numbers rewritten from {FPR_LP_ROWS.relative_to(ROOT)}")
        else:
            for m in MARKER.finditer(text):
                if m.group(2) != numbers.get(m.group(1), m.group(2)):
                    print(
                        f"{page}: num:{m.group(1)} is {m.group(2)!r}, "
                        f"the rows give {numbers[m.group(1)]!r}"
                    )
            failed = 1
    for fragment, source in NOT_YET_BACKED:
        if fragment in text:
            print(f"{page}: not yet backed by committed rows ({source}): {fragment}")
        else:
            print(
                f"{page}: {fragment!r} is no longer on the page: "
                "take it off NOT_YET_BACKED"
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
