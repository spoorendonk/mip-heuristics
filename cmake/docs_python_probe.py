"""Exit 0 when this Python imports everything the docs build loads.

That is Sphinx, and what `docs/conf.py` names in `extensions` and `html_theme`,
read from the file itself so the probe and the build cannot drift apart.
Configure runs it to decide whether to register `docs_build`; a venv synced
before an extension was added then fails the probe (exit 1), and the gate
skips the build with a warning naming `uv sync`, instead of failing it.

Exit 2 when conf.py cannot be read that way: no top-level `extensions`, or
one that is not a literal list. `uv sync` would not fix that, so configure
fails instead of skipping.
"""

import ast
import importlib
import sys
from pathlib import Path


class UnreadableConf(Exception):
    pass


def assigned(node: ast.stmt) -> tuple[str, ast.expr] | None:
    """The name and value of a top-level `name = value` or `name: T = value`."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target, value = node.targets[0], node.value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        target, value = node.target, node.value
    else:
        return None
    return (target.id, value) if isinstance(target, ast.Name) else None


def loaded_modules(conf: Path) -> list[str]:
    values: dict[str, ast.expr] = {}
    for node in ast.parse(conf.read_text()).body:
        pair = assigned(node)
        if pair is not None and pair[0] in {"extensions", "html_theme"}:
            values[pair[0]] = pair[1]
    if "extensions" not in values:
        raise UnreadableConf(f"{conf}: no top-level `extensions = [...]`")
    try:
        names = ["sphinx", *ast.literal_eval(values["extensions"])]
        if "html_theme" in values:
            names.append(ast.literal_eval(values["html_theme"]))
    except ValueError as e:
        raise UnreadableConf(
            f"{conf}: `extensions` or `html_theme` is not a literal: {e}"
        ) from e
    if not all(isinstance(n, str) for n in names):
        raise UnreadableConf(f"{conf}: `extensions` is not a list of module names")
    return names


def main() -> int:
    try:
        names = loaded_modules(Path(sys.argv[1]))
    except (OSError, SyntaxError, UnreadableConf) as e:
        print(e, file=sys.stderr)
        return 2
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError as e:
            print(f"docs build: cannot import {name}: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
