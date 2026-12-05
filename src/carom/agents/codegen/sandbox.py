"""Run LLM-written controller code safely enough for a research harness.

Defence in depth: (1) an AST whitelist rejects imports other than math/random, dunder
attributes, frame/code introspection, and dangerous builtins; (2) the code runs in a
separate spawned process with restricted builtins and a memory budget; (3) the parent
enforces a per-step timeout and kills the worker if it hangs.
This module must stay free of torch imports (it is the spawned worker's entry point).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import ast
import builtins
import logging
import math
import random
import resource
from multiprocessing.connection import Connection
from typing import Any

from carom.env.actions import IDLE_ACTION

logger = logging.getLogger(__name__)

ALLOWED_MODULES = frozenset({"math", "random"})
# Names the program may not use, and attributes it may not access.
BANNED_NAMES = frozenset({
    "exec", "eval", "compile", "open", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview",
    "__builtins__", "__loader__", "__spec__", "classmethod", "staticmethod", "super",
})
BANNED_ATTRS = frozenset({
    "gi_frame", "gi_code", "f_globals", "f_locals", "f_builtins", "f_back", "co_code",
    "func_globals", "cr_frame", "tb_frame", "ag_frame", "mro",
})
MAX_CODE_CHARS = 200_000  # Arena v2 programs run to a few thousand lines

# The only builtins the program can use (see ``safe_globals``).
_SAFE = ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance",
         "len", "list", "max", "min", "range", "reversed", "round", "set", "sorted", "str",
         "sum", "tuple", "zip", "map", "filter", "divmod", "pow", "frozenset", "hash",
         "Exception", "ValueError", "ZeroDivisionError", "IndexError", "KeyError",
         "TypeError", "ArithmeticError", "StopIteration", "object", "property")


def _disallowed_imports(node: ast.Import) -> list[str]:
    """The modules an ``import`` statement names that are not in ``ALLOWED_MODULES``."""
    bad = []
    for alias in node.names:
        if alias.name not in ALLOWED_MODULES:
            bad.append(alias.name)
    return bad


def _method_names(node: ast.ClassDef) -> set[str]:
    """The names of the methods defined directly in a class body."""
    methods = set()
    for statement in node.body:
        if isinstance(statement, ast.FunctionDef):
            methods.add(statement.name)
    return methods


def validate_code(code: str) -> None:
    """Raise ``ValueError`` unless ``code`` passes the whitelist and defines
    ``class Controller`` with an ``act`` method."""
    if len(code) > MAX_CODE_CHARS:
        raise ValueError("code too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"syntax error: {exc}") from exc
    has_controller = False
    # Check every node of the syntax tree: imports, names, attributes, the Controller class.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = _disallowed_imports(node)
            if bad:
                raise ValueError(f"import not allowed: {bad}")
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ALLOWED_MODULES:
                raise ValueError(f"import not allowed: {node.module}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise ValueError(f"name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute) and (
                node.attr.startswith("__") or node.attr in BANNED_ATTRS):
            raise ValueError(f"attribute not allowed: {node.attr}")
        elif isinstance(node, ast.ClassDef) and node.name == "Controller":
            has_controller = "act" in _method_names(node)
    if not has_controller:
        raise ValueError("code must define class Controller with an act(self, obs) method")


def _restricted_import(name: str, globals: Any = None, locals: Any = None,  # noqa: A002
                       fromlist: Any = (), level: int = 0) -> Any:
    """``__import__`` for the program: only the allowed modules."""
    if name not in ALLOWED_MODULES:
        raise ImportError(f"import of {name!r} is not allowed")
    return {"math": math, "random": random}[name]


def safe_globals() -> dict[str, Any]:
    """Execution namespace with only whitelisted builtins."""
    safe: dict[str, Any] = {}
    for name in _SAFE:
        safe[name] = getattr(builtins, name)
    safe["__build_class__"] = builtins.__build_class__
    safe["__import__"] = _restricted_import

    def print_nothing(*args: Any, **kwargs: Any) -> None:
        """The program's print() does nothing."""
        return None

    safe["print"] = print_nothing
    return {"__builtins__": safe, "__name__": "tank_controller"}


def coerce_action(a: Any) -> tuple[int, int, int, int]:
    """Map an LLM action dict to our discrete action (invalid -> no-op components).

    The program answers -1/0/1 for drive, turn and turret (+1 = forward or counter-clockwise),
    which become our indices 0/1/2 (1 = hold), and a shell count 0..5 (or a bool) for ``fire``.
    """
    if not isinstance(a, dict):
        return IDLE_ACTION
    def tri(v: Any) -> int:  # noqa: E306
        return int(v) if v in (-1, 0, 1) else 0
    drive = {-1: 0, 0: 1, 1: 2}[tri(a.get("drive", 0))]
    turn = {1: 0, 0: 1, -1: 2}[tri(a.get("turn", 0))]
    turret = {1: 0, 0: 1, -1: 2}[tri(a.get("turret", 0))]
    fire = a.get("fire", 0)
    shells = int(fire) if isinstance(fire, (bool, int)) else 0  # bool -> 0/1; volleys 0..5
    return drive, turn, turret, max(0, min(5, shells))


def _mapped_bytes() -> int:
    """Address space this process already maps (Linux ``/proc``); 0 where unknown."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[0]) * resource.getpagesize()
    except (OSError, ValueError, IndexError):
        return 0


def worker_main(conn: Connection, code: str, mem_mb: int) -> None:
    """Spawned process: compile the controller, then answer ``act`` batches. The untrusted
    code may use ``mem_mb`` of address space on top of what the worker already maps: the
    package imports pull in torch (several GB on Linux), so an absolute limit would leave
    no room to compile the program."""
    # 1. cap the address space
    try:
        limit = _mapped_bytes() + mem_mb * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError):
        pass  # not enforceable on every OS (e.g. macOS); the timeout still applies
    # 2. compile the program with only the whitelisted builtins
    try:
        g = safe_globals()
        exec(compile(code, "<controller>", "exec"), g)  # noqa: S102  (validated, sandboxed)
        cls = g["Controller"]
    except Exception as exc:  # noqa: BLE001  (report any failure of untrusted code)
        conn.send(("error", f"{type(exc).__name__}: {exc}"[:500]))
        return
    conn.send(("ready", None))
    # 3. answer act batches: one Controller instance per arena, new at each episode start
    instances: dict[int, Any] = {}
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return  # parent went away
        if msg[0] == "close":
            return
        out, errors, last = [], 0, ""
        for env, reset, obs in msg[1]:
            try:
                new_episode = reset or env not in instances
                instance = cls() if new_episode else instances[env]
                instances[env] = instance
                out.append(coerce_action(instance.act(obs)))
            except Exception as exc:  # noqa: BLE001  (untrusted code may raise anything)
                errors += 1
                last = f"{type(exc).__name__}: {exc}"[:300]
                out.append(IDLE_ACTION)
        conn.send(("ok", out, errors, last))
