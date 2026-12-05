"""Code clarity report: the places where the code is harder to read than it needs to be.

Scans Python files and notebooks for the signals of the code-simplification skill
(github.com/addyosmani/agent-skills, skills/code-simplification): long functions, deep nesting,
nested ternaries, boolean flag arguments, generic names and commented-out code. It also flags
the one-line syntax this course's style avoids: comprehensions, lambda, map/filter, the walrus
operator and for-else. It only reports; it never edits a file.

Usage:
    python scripts/clarity_report.py                  # src/, scripts/ and notebooks/
    python scripts/clarity_report.py src/carom/rl     # one folder or file
    python scripts/clarity_report.py --all            # every hit, not just the first 10 per signal
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path

LONG_FUNCTION = 50   # code lines (no docstring, comments, blank lines or nested functions)
DEEP_NESTING = 3     # control-flow levels inside a function; this many or more is flagged
GENERIC_NAMES = {"data", "result", "res", "ret", "temp", "tmp", "val", "item", "obj", "stuff",
                 "thing", "foo", "bar"}
SHOWN = 10           # hits listed per signal unless --all
SIGNALS = [          # (key, heading); the report prints them in this order
    ("long", f"Long functions ({LONG_FUNCTION}+ code lines): split into focused helpers"),
    ("nesting", f"Deep nesting ({DEEP_NESTING}+ levels): use guard clauses or a helper"),
    ("ternary", "Nested ternaries: use an if/elif chain"),
    ("flags", "Boolean flag arguments (2+ True/False by position): pass them by keyword"),
    ("names", "Generic names: name what the value holds"),
    ("commented", "Possible commented-out code: delete it (git keeps the history)"),
    ("syntax", "One-line syntax (comprehension, lambda, map/filter, :=, for-else): "
               "write a plain loop"),
]
ONE_LINERS = {ast.ListComp: "list comprehension", ast.DictComp: "dict comprehension",
              ast.SetComp: "set comprehension", ast.GeneratorExp: "generator expression",
              ast.Lambda: "lambda", ast.NamedExpr: "walrus (:=)"}
Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass
class Hit:
    """One place where a signal fired."""

    signal: str    # a key of SIGNALS
    label: str     # the file, or "file cell N" for a notebook cell
    line: int
    what: str      # what the reader finds there
    size: int = 0  # ranks long functions and deep nesting (largest first)


# ---------------------------------------------------------------- reading the code

def without_magics(source: str) -> str:
    """Replace IPython magic lines (``%time``, ``!ls``) with ``pass`` so the cell parses.

    Args:
        source: A notebook cell's code.

    Returns:
        The same code, with the same line numbers.
    """
    lines = []
    for line in source.splitlines():
        if line.lstrip().startswith(("%", "!")):
            lines.append("pass")
        else:
            lines.append(line)
    return "\n".join(lines)


def code_units(path: Path) -> list[tuple[str, str]]:
    """Split a file into the pieces of code to scan.

    Args:
        path: A .py file or a .ipynb notebook.

    Returns:
        (label, source) pairs: one for a .py file, one per code cell for a notebook (cells are
        numbered from 1 in notebook order, markdown included).
    """
    if path.suffix == ".py":
        return [(str(path), path.read_text(encoding="utf-8"))]
    notebook = json.loads(path.read_text(encoding="utf-8"))
    units = []
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        if isinstance(source, list):
            source = "".join(source)
        units.append((f"{path} cell {number}", without_magics(source)))
    return units


def files_under(folder: Path) -> list[Path]:
    """The .py files and notebooks in a folder and its subfolders, skipping caches.

    Args:
        folder: The folder to search.

    Returns:
        The files, sorted.
    """
    files = []
    for file in sorted(folder.rglob("*")):
        if file.suffix not in (".py", ".ipynb"):
            continue
        if "__pycache__" in file.parts or ".ipynb_checkpoints" in file.parts:
            continue
        files.append(file)
    return files


# ---------------------------------------------------------------- the signals

def functions(node: ast.AST, prefix: str = "") -> list[tuple[str, Function]]:
    """Every function and method under a node, with its dotted name (e.g. ``Trainer.update``).

    Args:
        node: A parsed module (or any node).
        prefix: The dotted name of the enclosing class or function.

    Returns:
        (name, node) pairs, nested functions included.
    """
    found = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append((prefix + child.name, child))
            found.extend(functions(child, prefix + child.name + "."))
        elif isinstance(child, ast.ClassDef):
            found.extend(functions(child, prefix + child.name + "."))
        else:
            found.extend(functions(child, prefix))
    return found


def code_lines(node: Function, lines: list[str]) -> int:
    """Count the lines of a function a reader has to read as its own code.

    Args:
        node: The function.
        lines: The source lines of the file (or notebook cell) it is in.

    Returns:
        Its line count without the docstring, comment-only lines, blank lines and nested
        functions or classes (those are counted on their own).
    """
    skipped: set[int] = set()
    first = node.body[0]
    is_docstring = (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str))
    if is_docstring:
        skipped.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    for inner in ast.walk(node):
        if inner is not node and isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                    ast.ClassDef)):
            skipped.update(range(inner.lineno, (inner.end_lineno or inner.lineno) + 1))
    count = 0
    for number in range(node.lineno, (node.end_lineno or node.lineno) + 1):
        text = lines[number - 1].strip()
        if number not in skipped and text != "" and not text.startswith("#"):
            count += 1
    return count


def blocks(statement: ast.stmt, level: int) -> list[tuple[list[ast.stmt], int]]:
    """The blocks inside one statement, each with its control-flow level.

    Each if, for, while, try or match adds a level; an elif stays at its if's level, a with
    block adds none, and a nested function or class has no blocks here (it is scanned on its
    own).

    Args:
        statement: The statement.
        level: The level of the block the statement is in.

    Returns:
        (block, level) pairs.
    """
    inner = level + 1
    if isinstance(statement, ast.If):
        orelse = statement.orelse
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):  # elif
            return [(statement.body, inner), (orelse, level)]
        return [(statement.body, inner), (orelse, inner)]
    if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
        return [(statement.body, inner), (statement.orelse, inner)]
    if isinstance(statement, (ast.Try, ast.TryStar)):
        found = [(statement.body, inner), (statement.orelse, inner),
                 (statement.finalbody, inner)]
        for handler in statement.handlers:
            found.append((handler.body, inner))
        return found
    if isinstance(statement, ast.Match):
        found = []
        for case in statement.cases:
            found.append((case.body, inner))
        return found
    if isinstance(statement, (ast.With, ast.AsyncWith)):
        return [(statement.body, level)]
    return []


def nesting(statements: list[ast.stmt], level: int = 0) -> int:
    """The deepest control-flow level in a block of statements.

    Args:
        statements: A function body (or any block).
        level: The level of this block.

    Returns:
        The deepest level reached (an empty block reaches only its own level).
    """
    deepest = level
    for statement in statements:
        for block, block_level in blocks(statement, level):
            deepest = max(deepest, nesting(block, block_level))
    return deepest


def is_nested_ternary(node: ast.AST) -> bool:
    """Whether a node is ``a if x else b if y else c`` (a ternary inside a ternary)."""
    if not isinstance(node, ast.IfExp):
        return False
    return isinstance(node.body, ast.IfExp) or isinstance(node.orelse, ast.IfExp)


def positional_flags(call: ast.Call) -> int:
    """How many True/False literals a call passes by position."""
    count = 0
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, bool):
            count += 1
    return count


def one_liner(node: ast.AST) -> str | None:
    """Which one-line construct a node is (see ONE_LINERS), or None for ordinary code."""
    for kind, description in ONE_LINERS.items():
        if isinstance(node, kind):
            return description
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ("map", "filter")):
        return f"{node.func.id}()"
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)) and node.orelse:
        return "else on a loop"
    return None


def assigned_name(node: ast.AST) -> str | None:
    """The variable or parameter name a node binds, or None."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return node.id
    if isinstance(node, ast.arg):
        return node.arg
    return None


def looks_like_code(comment: str) -> bool:
    """Whether a comment's text is a Python statement rather than prose (e.g. ``x = f(y)``).

    Args:
        comment: The text after the ``#``.

    Returns:
        True for an assignment, return, import or function call that parses as Python.
    """
    text = comment.strip()
    if text == "" or text.startswith(("!", "type:", "noqa", "mypy:")):
        return False
    try:
        module = ast.parse(text)
    except SyntaxError:
        return False
    if len(module.body) != 1:
        return False
    statement = module.body[0]
    code_kinds = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return, ast.Import,
                  ast.ImportFrom)
    if isinstance(statement, code_kinds):
        return True
    return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)


def scan(label: str, source: str) -> tuple[list[Hit], int]:
    """Find every signal in one file or notebook cell.

    Args:
        label: How the report names this code ("path" or "path cell N").
        source: The code.

    Returns:
        The hits, and the number of functions scanned.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [Hit("syntax", label, error.lineno or 0, "does not parse; not scanned")], 0
    lines = source.splitlines()
    hits = []

    # 1. function length and nesting
    found = functions(tree)
    for function_name, function in found:
        length = code_lines(function, lines)
        if length >= LONG_FUNCTION:
            hits.append(Hit("long", label, function.lineno, f"{function_name}: {length} lines",
                            length))
        depth = nesting(function.body)
        if depth >= DEEP_NESTING:
            hits.append(Hit("nesting", label, function.lineno,
                            f"{function_name}: {depth} levels", depth))

    # 2. expressions and names, each generic name once per file or cell
    seen_names: set[str] = set()
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if is_nested_ternary(node):
            hits.append(Hit("ternary", label, line, ast.unparse(node)[:70]))
        if isinstance(node, ast.Call) and positional_flags(node) >= 2:
            hits.append(Hit("flags", label, line, ast.unparse(node)[:70]))
        construct = one_liner(node)
        if construct is not None:
            hits.append(Hit("syntax", label, line, construct))
        bound = assigned_name(node)
        if bound is not None and bound in GENERIC_NAMES and bound not in seen_names:
            seen_names.add(bound)
            hits.append(Hit("names", label, line, f"'{bound}'"))

    # 3. comment lines that are code
    for number, text in enumerate(lines, start=1):
        if text.strip().startswith("#") and looks_like_code(text.strip()[1:]):
            hits.append(Hit("commented", label, number, text.strip()[:70]))
    return hits, len(found)


# ---------------------------------------------------------------- the report

def report_order(hit: Hit) -> tuple[int, str, int]:
    """Sort key: the longest function or deepest nesting first, then by file and line."""
    return (-hit.size, hit.label, hit.line)


def main() -> None:
    """Scan the files and print the report (exit code 0: it is a report, not a gate)."""
    parser = argparse.ArgumentParser(description="Code clarity report (read-only).")
    parser.add_argument("paths", nargs="*", default=["src", "scripts", "notebooks"])
    parser.add_argument("--all", action="store_true", help="list every hit")
    args = parser.parse_args()

    # 1. collect the files
    files = []
    for name in args.paths:
        path = Path(name)
        if path.is_file():
            files.append(path)
        else:
            files.extend(files_under(path))

    # 2. scan every file and notebook cell
    hits = []
    function_count = 0
    for path in files:
        for label, source in code_units(path):
            unit_hits, count = scan(label, source)
            hits.extend(unit_hits)
            function_count += count

    # 3. print each signal, the biggest functions and deepest nesting first
    by_signal: dict[str, list[Hit]] = {}
    for key, _heading in SIGNALS:
        by_signal[key] = []
    for hit in hits:
        by_signal[hit.signal].append(hit)
    print(f"Code clarity report: {len(files)} files, {function_count} functions "
          f"({', '.join(args.paths)})")
    for key, heading in SIGNALS:
        found = sorted(by_signal[key], key=report_order)
        print(f"\n{heading}: {len(found)}")
        shown = len(found) if args.all else SHOWN
        for hit in found[:shown]:
            print(f"  {hit.label}:{hit.line}  {hit.what}")
        if len(found) > shown:
            print(f"  ... and {len(found) - shown} more (--all lists them)")
    print(f"\n{len(hits)} places to look at. A signal is a prompt to read the code again, not "
          "an error: code that already reads clearly can stay as it is.")


if __name__ == "__main__":
    main()
