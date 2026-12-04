"""Exit 0 when this Python imports everything the docs build loads.

That is Sphinx, what `docs/conf.py` names in `extensions`, and its
`html_theme` unless Sphinx ships that theme, read from the file itself (it
is not run: loading it runs doxygen) so the probe and the build cannot drift
apart. Configure runs it to decide whether to register `docs_build`; a venv
synced before an extension was added then fails the probe (exit 1), and the
gate skips the build with a warning naming `uv sync`, instead of failing it.

Exit 2 when conf.py cannot be read that way. `extensions` must be built only
by top-level statements of these forms, each with a literal: `extensions =
[...]` (annotated or not), `extensions += [...]`, `extensions.append("...")`
and `extensions.extend([...])`; any other statement naming it, or a value
that is not a list of strings, is unreadable. `uv sync` would not fix that,
so configure fails instead of skipping.
"""

import ast
import importlib
import sys
from pathlib import Path


class UnreadableConf(Exception):
    pass


def literal_names(node: ast.expr, what: str) -> list[str]:
    try:
        value = ast.literal_eval(node)
    except ValueError as e:
        raise UnreadableConf(f"{what} is not a literal: {e}") from e
    if not isinstance(value, list) or not all(isinstance(n, str) for n in value):
        raise UnreadableConf(f"{what} is not a list of module names")
    return value


def is_extensions(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id == "extensions"


def top_level_step(node: ast.stmt) -> tuple[str, ast.expr] | None:
    """`("set" | "add", value)` for a readable statement on `extensions`."""
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and is_extensions(node.targets[0])
    ):
        return "set", node.value
    if (
        isinstance(node, ast.AnnAssign)
        and node.value is not None
        and is_extensions(node.target)
    ):
        return "set", node.value
    if (
        isinstance(node, ast.AugAssign)
        and isinstance(node.op, ast.Add)
        and is_extensions(node.target)
    ):
        return "add", node.value
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        call = node.value
        func = call.func
        if (
            isinstance(func, ast.Attribute)
            and is_extensions(func.value)
            and func.attr in {"append", "extend"}
            and len(call.args) == 1
            and not call.keywords
        ):
            arg = call.args[0]
            if func.attr == "append":
                return "add", ast.List(elts=[arg], ctx=ast.Load())
            return "add", arg
    return None


def read_conf(conf: Path) -> tuple[list[str], str | None]:
    """The extensions conf.py loads, and its html_theme if it sets one."""
    extensions: list[str] | None = None
    theme: str | None = None
    for node in ast.parse(conf.read_text()).body:
        where = f"{conf}:{node.lineno}"
        step = top_level_step(node)
        if step is not None:
            kind, value = step
            names = literal_names(value, f"{where}: `extensions`")
            if kind == "set":
                extensions = names
            elif extensions is None:
                raise UnreadableConf(f"{where}: `extensions` grown before it is set")
            else:
                extensions += names
            continue
        # Any other statement naming it might change it out of sight.
        if any(is_extensions(n) for n in ast.walk(node) if isinstance(n, ast.expr)):
            raise UnreadableConf(
                f"{where}: `extensions` in a form the probe cannot read"
            )
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "html_theme"
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, str):
                raise UnreadableConf(f"{where}: `html_theme` is not a string")
            theme = value
    if extensions is None:
        raise UnreadableConf(f"{conf}: no top-level `extensions = [...]`")
    return extensions, theme


def main() -> int:
    try:
        extensions, theme = read_conf(Path(sys.argv[1]))
    except (OSError, SyntaxError, ValueError, UnreadableConf) as e:
        print(e, file=sys.stderr)
        return 2
    try:
        import sphinx
    except ImportError as e:
        print(f"docs build: cannot import sphinx: {e}", file=sys.stderr)
        return 1
    names = list(extensions)
    # A theme Sphinx ships is a directory of its own, not a module to import.
    if (
        theme is not None
        and not (Path(sphinx.__file__).parent / "themes" / theme).is_dir()
    ):
        names.append(theme)
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError as e:
            print(f"docs build: cannot import {name}: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
