"""Exit 0 when this Python imports everything the docs build loads.

That is Sphinx, and what `docs/conf.py` names in `extensions` and `html_theme`,
read from the file itself so the probe and the build cannot drift apart.
Configure runs it to decide whether to register `docs_build`; a venv synced
before an extension was added then fails the probe, and the gate skips the
build with a warning naming `uv sync`, instead of failing it.
"""

import ast
import importlib
import sys
from pathlib import Path


def loaded_modules(conf: Path) -> list[str]:
    names = ["sphinx"]
    for node in ast.parse(conf.read_text()).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == "extensions":
            names += ast.literal_eval(node.value)
        elif isinstance(target, ast.Name) and target.id == "html_theme":
            names.append(ast.literal_eval(node.value))
    return names


def main() -> int:
    for name in loaded_modules(Path(sys.argv[1])):
        try:
            importlib.import_module(name)
        except ImportError as e:
            print(f"docs build: cannot import {name}: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
