#!/usr/bin/env python3
"""Write the Method page's numbers from runs, from committed per-run rows.

Each number sits between inline markers, `<!-- num:NAME -->` and
`<!-- /num -->`, and is built from `bench/ablation_fprlp/runs.csv`, which
`bench/analyze_ablation_c.py rows` writes from `fpr_lp`'s capability stage's
logs. A plain run fails when the page differs from what the rows give, or
when a marker is missing, unknown or unclosed; `--write` rewrites the numbers,
and refuses while a marker is wrong.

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
            return 0
        for m in MARKER.finditer(text):
            if m.group(2) != numbers.get(m.group(1), m.group(2)):
                print(
                    f"{page}: num:{m.group(1)} is {m.group(2)!r}, "
                    f"the rows give {numbers[m.group(1)]!r}"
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
