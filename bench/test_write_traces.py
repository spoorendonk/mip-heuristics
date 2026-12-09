"""Tests for bench/write_traces.py."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from write_traces import TRACE_FIELDS, write_traces

# Two incumbents, the second past a 100 s limit, then a Solving report.
_FINISHED = (
    "H       0       0         0   0.00%          -inf"
    "              80              Large      0      0      0       0.0   50.0s\n"
    "T       0       0         0   0.00%          55"
    "              60              Large      0      0      0       0.0   130.0s\n"
    "      Status            Optimal\n"
    "      Primal bound      60\n"
    "      Dual bound        60\n"
    "      Timing            140.00\n"
)
# Killed before its report: incumbents only.
_KILLED = (
    "H       0       0         0   0.00%          0"
    "              90              Large      0      0      0       0.0   20.0s\n"
    "TIMEOUT: process killed after 170s\n"
)
# A report with no incumbent at all.
_NONE = "      Status            Time limit reached\n      Primal bound      inf\n      Dual bound        -3\n      Timing            100.00\n"


def _tree(root: Path) -> Path:
    for config, inst, text in (
        ("all", "a", _FINISHED),
        ("vanilla", "a", _KILLED),
        ("vanilla", "b", _NONE),
    ):
        d = root / "tree" / config / "seed0"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{inst}.log").write_text(text)
    runs = root / "runs.csv"
    runs.write_text(
        "config,seed,instance,status\nall,0,a,Optimal\n"
        "vanilla,0,a,Killed (timeout)\nvanilla,0,b,Time limit reached\n"
    )
    return runs


def _read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == TRACE_FIELDS
        return list(reader)


def test_traces_record_every_incumbent_and_the_return_uncut(tmp_path: Path):
    runs = _tree(tmp_path)
    out = tmp_path / "traces.csv"
    assert write_traces(str(tmp_path / "tree"), "463", str(runs), str(out)) == 5
    rows = [
        (
            r["run"],
            r["config"],
            r["instance"],
            r["event"],
            r["time"],
            r["primal"],
            r["dual"],
        )
        for r in _read(out)
    ]
    assert rows == [
        ("463", "all", "a", "incumbent", "50.0", "80.0", ""),
        ("463", "all", "a", "incumbent", "130.0", "60.0", "55.0"),
        ("463", "all", "a", "end", "140.0", "60.0", "60.0"),
        # Killed without a report: no `end` row.
        ("463", "vanilla", "a", "incumbent", "20.0", "90.0", "0.0"),
        ("463", "vanilla", "b", "end", "100.0", "", "-3.0"),
    ]


def test_a_later_run_is_appended_and_a_rerun_replaces_its_own_rows(tmp_path: Path):
    runs = _tree(tmp_path)
    out = tmp_path / "traces.csv"
    write_traces(str(tmp_path / "tree"), "463", str(runs), str(out))
    write_traces(str(tmp_path / "tree"), "500", str(runs), str(out))
    assert [r["run"] for r in _read(out)] == ["463"] * 5 + ["500"] * 5
    write_traces(str(tmp_path / "tree"), "463", str(runs), str(out))
    assert [r["run"] for r in _read(out)] == ["500"] * 5 + ["463"] * 5


def test_a_log_cut_short_without_a_marker_has_no_end_row(tmp_path: Path):
    # A crash or a truncated copy: incumbents, no report, no kill marker.
    runs = _tree(tmp_path)
    log = tmp_path / "tree" / "vanilla" / "seed0" / "a.log"
    log.write_text(_KILLED.split("TIMEOUT")[0])
    out = tmp_path / "traces.csv"
    write_traces(str(tmp_path / "tree"), "463", str(runs), str(out))
    events = [
        r["event"]
        for r in _read(out)
        if r["instance"] == "a" and r["config"] == "vanilla"
    ]
    assert events == ["incumbent"]


def test_a_solve_without_a_log_is_an_error(tmp_path: Path):
    runs = _tree(tmp_path)
    (tmp_path / "tree" / "vanilla" / "seed0" / "b.log").unlink()
    out = tmp_path / "traces.csv"
    with pytest.raises(FileNotFoundError, match="vanilla/seed0/b"):
        write_traces(str(tmp_path / "tree"), "463", str(runs), str(out))
    assert not out.exists()
