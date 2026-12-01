#!/usr/bin/env python3
"""Keep docs/options.md's option listing equal to what the solver writes.

The listing between ``<!-- options:start -->`` and ``<!-- options:end -->``
is the patch's options as HiGHS writes them to an options file (description,
type, range, default, and the line to set it), rendered from ``options_dump``,
which calls ``Highs::writeOptions``.  The patch's option names come from
``_patch_options`` in third_party/highs_patch/apply_patch.cmake, in its order.

Check (the ``options_doc`` ctest): exit 1 with a diff when the page differs.
Regenerate after changing an option: the same command with ``--write``.
Standard library only.
"""

from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

START = "<!-- options:start -->"
END = "<!-- options:end -->"
WIDTH = 78


def patch_option_names(patch: Path) -> list[str]:
    """The patch's option names, in the order ``_patch_options`` lists them."""
    names = re.findall(
        r'^\s*"(mip_heuristic_[a-z0-9_]+):(?:double|int|bool):',
        patch.read_text(),
        re.MULTILINE,
    )
    if not names:
        sys.exit(f"{patch}: no _patch_options entries found")
    return names


def dumped_records(dump: Path) -> dict[str, tuple[str, str, str]]:
    """Each option's (description, bracket line, assignment) as written."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "options.txt"
        subprocess.run([str(dump), str(out)], check=True)
        lines = out.read_text().splitlines()
    records = {}
    for i, line in enumerate(lines):
        m = re.match(r"(\w+) = ", line)
        if (
            m
            and i >= 2
            and lines[i - 1].startswith("# [")
            and lines[i - 2].startswith("# ")
        ):
            records[m[1]] = (lines[i - 2][2:], lines[i - 1], line)
    return records


def render(names: list[str], records: dict[str, tuple[str, str, str]]) -> str:
    missing = [name for name in names if name not in records]
    if missing:
        sys.exit(f"options the patch declares but the solver does not write: {missing}")
    out = ["```text"]
    for name in names:
        description, bracket, assignment = records[name]
        out += textwrap.wrap(
            description,
            WIDTH,
            initial_indent="# ",
            subsequent_indent="# ",
            break_on_hyphens=False,
        )
        out += [bracket, assignment, ""]
    out[-1] = "```"
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dump", type=Path, required=True, help="the options_dump executable"
    )
    parser.add_argument("--doc", type=Path, required=True, help="docs/options.md")
    parser.add_argument("--patch", type=Path, required=True, help="apply_patch.cmake")
    parser.add_argument(
        "--write", action="store_true", help="rewrite the listing in place"
    )
    args = parser.parse_args()

    text = args.doc.read_text()
    head, sep, rest = text.partition(START + "\n")
    current, sep2, tail = rest.partition("\n" + END)
    if not sep or not sep2:
        sys.exit(f"{args.doc}: no {START} ... {END} pair")
    listing = render(patch_option_names(args.patch), dumped_records(args.dump))
    if listing == current:
        print(f"{args.doc}: the option listing matches the solver")
        return 0
    if args.write:
        args.doc.write_text(head + START + "\n" + listing + "\n" + END + tail)
        print(f"{args.doc}: option listing rewritten")
        return 0
    sys.stdout.writelines(
        difflib.unified_diff(
            current.splitlines(keepends=True),
            listing.splitlines(keepends=True),
            "docs/options.md",
            "solver",
        )
    )
    print(
        f"\n{args.doc}: the option listing differs from the solver's; rerun with --write"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
