"""Install the Python package into a clean venv and run its smoke test (#364).

ctest's `python_package` runs this.  The install is a plain `pip install` of
the source tree, the PEP 517 build a user's `pip install git+...` runs, build
isolation included, so it fetches and patches HiGHS as that would.  The work
directory is wiped first: a CMake cache kept from an earlier run would name
the earlier run's isolated build environment, which pip has deleted.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    args = parser.parse_args()

    shutil.rmtree(args.work, ignore_errors=True)
    env_dir = args.work / "venv"
    venv.create(env_dir, with_pip=True)
    python = env_dir / "bin" / "python"

    build_dir = args.work / "build"
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            f"--config-settings=build-dir={build_dir}",
            str(args.source),
            "pytest",
        ],
        check=True,
    )

    env = dict(
        os.environ,
        MIP_HEURISTICS_INSTANCES=str(args.instances),
        MIP_HEURISTICS_VENV=str(env_dir),
        MIP_HEURISTICS_README=str(args.source / "README.md"),
    )
    test = Path(__file__).with_name("test_python_package.py")
    # From the work directory with no rootdir config, so neither the source
    # tree nor its pytest settings are on the path the test imports from.
    result = subprocess.run(
        [
            python,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(args.work),
            "-c",
            os.devnull,
            str(test),
        ],
        cwd=args.work,
        env=env,
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
