"""Smoke test of the installed `mip_heuristics` package (#364).

Run by run_package_smoke.py inside the clean venv it installs the package
into, never from the source tree: the package's highspy half exists only in
an installed wheel.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import mip_heuristics
import pytest
from mip_heuristics import Highs, HighsModelStatus, HighsStatus
from mip_heuristics.options import heuristic_options

INSTANCES = Path(os.environ["MIP_HEURISTICS_INSTANCES"])
INSTANCE = "egout.mps"
OPTIMUM = 568.1007


def test_imported_from_the_venv() -> None:
    venv = Path(os.environ["MIP_HEURISTICS_VENV"]).resolve()
    assert venv in Path(mip_heuristics.__file__).resolve().parents


def test_patch_option_exists() -> None:
    # Vanilla HiGHS has no such option: getOptionValue would return kError.
    status, value = Highs().getOptionValue("mip_heuristic_fj_effort")
    assert status == HighsStatus.kOk
    assert isinstance(value, float)


def test_heuristic_options_lists_the_build() -> None:
    options = heuristic_options()
    for name in (
        "mip_heuristic_fj_effort",
        "mip_heuristic_fpr_effort",
        "mip_heuristic_local_mip_effort",
        "mip_heuristic_presolve_only",
        "mip_heuristic_long_lived_threads",
    ):
        assert name in options
    # Upstream's own, whose default the patch asserts it leaves alone.
    assert options["mip_heuristic_effort"] == pytest.approx(0.05)
    assert all(name.startswith("mip_heuristic_") for name in options)
    fresh = Highs()
    for name, default in options.items():
        assert fresh.getOptionValue(name) == (HighsStatus.kOk, default)


def solve(tmp_path: Path, **options: float) -> str:
    """Solve the instance to optimality; return its level-3 log."""
    log = tmp_path / "highs.log"
    h = Highs()
    for name, value in {
        "log_to_console": False,
        "log_file": str(log),
        "log_dev_level": 3,
        "threads": 1,
        **options,
    }.items():
        assert h.setOptionValue(name, value) == HighsStatus.kOk, name
    assert h.readModel(str(INSTANCES / INSTANCE)) == HighsStatus.kOk
    assert h.run() == HighsStatus.kOk
    assert h.getModelStatus() == HighsModelStatus.kOptimal
    assert h.getInfo().objective_function_value == pytest.approx(OPTIMUM, rel=1e-4)
    del h  # closes the log file
    return log.read_text()


def heuristics_run(log: str) -> set[str]:
    return set(re.findall(r"^\[Heur\] name=(\w+) phase=presolve", log, re.MULTILINE))


def test_solve_with_shipped_defaults(tmp_path: Path) -> None:
    assert {"fj", "fpr", "local_mip"} <= heuristics_run(solve(tmp_path))


def test_solve_with_fj_off(tmp_path: Path) -> None:
    ran = heuristics_run(solve(tmp_path, mip_heuristic_fj_effort=0.0))
    assert "fj" not in ran
    assert {"fpr", "local_mip"} <= ran
