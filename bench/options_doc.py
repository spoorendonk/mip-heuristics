#!/usr/bin/env python3
"""Keep docs/options.md's option listing equal to what the solver writes.

The listing between ``<!-- options:start -->`` and ``<!-- options:end -->``
is the patch's options as HiGHS writes them to an options file (description,
type, range and default), rendered from ``options_dump``, which calls
``Highs::writeOptions``, as one table per heuristic.  The patch's option names
come from ``_patch_options`` in third_party/highs_patch/apply_patch.cmake, and
keep its order within a table; ``GROUPS`` names the tables.

Check (the ``options_doc`` ctest): exit 1 with a diff when the page differs.
Regenerate after changing an option: the same command with ``--write``.
Standard library only.
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

START = "<!-- options:start -->"
END = "<!-- options:end -->"

# Each table's heading and the option names it takes; an option no pattern
# matches fails the check, so a new option is placed by hand.
GROUPS = (
    ("FeasibilityJump", r"mip_heuristic_(early_)?fj_\w+"),
    ("FPR", r"mip_heuristic_fpr_\w+"),
    ("LocalMIP", r"mip_heuristic_local_mip_\w+"),
    ("Scylla", r"mip_heuristic_scylla_\w+"),
    ("Ruin-and-repair", r"mip_heuristic_ruin_\w+"),
    ("Recombination", r"mip_heuristic_recombine_\w+"),
    ("Solve-wide", r"mip_heuristic_(presolve_only|skip_submip_chain|long_lived\w*)"),
)
BRACKET = re.compile(
    r"# \[type: (\w+), advanced: \w+, range: [\[{](\S+), (\S+)[\]}], default: [^\]]+\]"
)


def patch_options(patch: Path) -> list[tuple[str, str, str]]:
    """The patch's (name, kind, default), in the order ``_patch_options`` lists them.

    Every quoted entry of the ``set(_patch_options ...)`` call, wherever its
    line breaks fall: ``<name>:<kind>:<default>:<bound>:<description>``.  A
    default spelled ``<cpu>/<gpu>`` is the CPU one here: the page is what a
    solver that found no CUDA device writes, which the description states.
    """
    text = patch.read_text()
    begin = text.find("set(_patch_options")
    if begin < 0:
        sys.exit(f"{patch}: no set(_patch_options ...)")
    entries: list[str] = []
    i = begin + len("set(_patch_options")
    while i < len(text) and text[i] != ")":
        if text[i] == '"':
            close = text.index('"', i + 1)
            entries.append(text[i + 1 : close])
            i = close
        i += 1
    options = []
    for entry in entries:
        name, kind, default = entry.split(":", 3)[:3]
        if not re.fullmatch(r"mip_heuristic_[a-z0-9_]+", name):
            sys.exit(f"{patch}: unexpected _patch_options entry {entry[:60]!r}")
        options.append((name, kind, default.split("/", 1)[0]))
    if not options:
        sys.exit(f"{patch}: no _patch_options entries found")
    return options


def check_default(name: str, kind: str, default: str, assignment: str) -> None:
    """Exit unless the written value is the patch's default exactly.

    HiGHS writes doubles with ``%g``, so a default it cannot show in six
    significant digits would leave the page unchanged; that fails here.
    """
    written = assignment.split(" = ", 1)[1]
    same = float(written) == float(default) if kind == "double" else written == default
    if not same:
        sys.exit(
            f"{name}: the solver writes {written!r} for the patch's default {default!r}; "
            "the page cannot show it exactly"
        )


def dumped_records(dump: Path) -> dict[str, tuple[str, str, str]]:
    """Each option's (description, bracket line, assignment) as written."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "options.txt"
        # No device, so a CUDA build writes the CPU defaults the page lists.
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        subprocess.run([str(dump), str(out)], check=True, env=env)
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


def group_of(name: str) -> str:
    for title, pattern in GROUPS:
        if re.fullmatch(pattern, name):
            return title
    sys.exit(f"{name}: no table in GROUPS takes it")


def cell(text: str) -> str:
    """Text as a table cell: Markdown's special characters escaped."""
    return re.sub(r"([\\`*_|<>$&\[\]])", r"\\\1", text)


def type_and_range(name: str, bracket: str) -> str:
    m = BRACKET.fullmatch(bracket)
    if not m:
        sys.exit(f"{name}: unexpected type line {bracket!r}")
    kind, low, high = m.groups()
    if kind == "bool":
        return "bool"
    if kind == "integer":
        return f"integer, {low} to {high}"
    if kind == "double":
        return f"real, {low} to {high}"
    sys.exit(f"{name}: unexpected type {kind!r}")


def render(
    options: list[tuple[str, str, str]], records: dict[str, tuple[str, str, str]]
) -> str:
    missing = [name for name, _, _ in options if name not in records]
    if missing:
        sys.exit(f"options the patch declares but the solver does not write: {missing}")
    rows: dict[str, list[str]] = {title: [] for title, _ in GROUPS}
    for name, kind, default in options:
        description, bracket, assignment = records[name]
        check_default(name, kind, default, assignment)
        written = assignment.split(" = ", 1)[1]
        rows[group_of(name)].append(
            f"| `{name}` | `{written}` | {type_and_range(name, bracket)} "
            f"| {cell(description)} |"
        )
    out: list[str] = []
    for title, lines in rows.items():
        if not lines:
            sys.exit(f"GROUPS' {title!r} takes no option")
        out += [
            f"## {title}",
            "",
            "| Option | Default | Type and range | What it does |",
            "|---|---|---|---|",
            *lines,
            "",
        ]
    return "\n".join(out[:-1])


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
    listing = render(patch_options(args.patch), dumped_records(args.dump))
    if listing == current:
        print(f"{args.doc}: the option listing matches the solver")
        return 0
    if args.write:
        args.doc.write_text(head + START + "\n" + listing + "\n" + END + tail)
        print(f"{args.doc}: option listing rewritten")
        return 0
    sys.stdout.writelines(
        difflib.unified_diff(
            (current + "\n").splitlines(keepends=True),
            (listing + "\n").splitlines(keepends=True),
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
