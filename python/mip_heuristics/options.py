"""The heuristic options of this build, read from the solver itself."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

# The package's highspy half (`Highs` and the rest) is installed beside this
# file from the patched HiGHS tree at build time; see cmake/Python.cmake.
from mip_heuristics import Highs, HighsStatus

# One `name = value` line per option in the file `Highs.writeOptions` writes.
_OPTION_LINE = re.compile(r"^(mip_heuristic_\w+) = ", re.MULTILINE)


def _check(status: HighsStatus, what: str) -> None:
    if status != HighsStatus.kOk:
        raise RuntimeError(f"{what} returned {status}")


def heuristic_options() -> dict[str, bool | int | float | str]:
    """Every ``mip_heuristic_*`` option of this build, mapped to its default.

    Read at runtime from a fresh ``Highs``, not listed here, so it is exactly
    the option set the wheel was built with.  It holds the patch's options
    (``mip_heuristic_fj_effort`` and the rest, see the docs' parameter page)
    and upstream's own ``mip_heuristic_*`` ones (``mip_heuristic_effort`` and
    the ``mip_heuristic_run_*`` switches), since the presolve chain reads
    those too: FJ needs ``mip_heuristic_run_feasibility_jump`` as well as its
    effort.  HiGHS's advanced options are not in the file it writes, and so
    not here.
    """
    h = Highs()
    _check(h.setOptionValue("output_flag", False), "setOptionValue(output_flag)")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "options.txt"
        _check(h.writeOptions(str(path)), "writeOptions")
        names = _OPTION_LINE.findall(path.read_text())
    options: dict[str, bool | int | float | str] = {}
    for name in names:
        status, value = h.getOptionValue(name)
        _check(status, f"getOptionValue({name})")
        options[name] = value
    return options
