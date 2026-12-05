"""Arena v2 programs from an LLM in one request, with automatic repairs only (no refinement
rounds): a program that does not compile, crashes in a smoke match, or decides too slowly is
sent back in a fresh single-turn request with the error. Fresh requests avoid replaying a
reply without its thinking blocks, which some models reject as edited history."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch

from carom.agents.codegen.backends import LLMBackend, extract_code
from carom.agents.codegen.controller import CodeController
from carom.agents.codegen.sandbox import validate_code
from carom.agents.codegen.spec import SYSTEM
from carom.eval.brawl_match import net_controller, play_brawl
from carom.eval.controllers import Controller

logger = logging.getLogger(__name__)
MAX_MS = 10.0  # average decision time above which a program is sent back (target: 5 ms)
# The repair request (exact text of the recorded experiments).
REPAIR2 = ("{task}\n\n## Your previous program failed\n{error}\n\n```python\n{code}\n```\n\n"
           "Fix the problem and reply with the complete program in one ```python block.")


def smoke(code: str, opponents: list[str], maps: torch.Tensor, seconds: float = 30.0,
          arenas: int = 2) -> dict[str, Any]:
    """Play ``code`` in tank slot 0 against ``opponents`` (network checkpoints).

    Returns the match result plus the program's ``errors``, ``dead``, ``last_error`` and
    ``ms``, its mean decision time per arena (None if the worker never started).
    """
    ctrl = CodeController(code, "candidate", arenas)
    try:
        if ctrl.dead:
            return {"dead": True, "errors": 0, "last_error": ctrl.last_error, "ms": None}
        # Time every act() call: spent = [total seconds, number of calls].
        spent = [0.0, 0]
        act = ctrl.act

        def timed(*a: Any, **k: Any) -> torch.Tensor:
            t0 = time.perf_counter()
            out = act(*a, **k)
            spent[0] += time.perf_counter() - t0
            spent[1] += 1
            return out

        ctrl.act = timed  # type: ignore[method-assign]
        # the program in tank slot 0, then one network controller per opponent checkpoint
        controllers: list[Controller] = [ctrl]
        for checkpoint in opponents:
            controllers.append(net_controller(checkpoint, Path(checkpoint).parent.name))
        outcome = play_brawl(controllers, maps, arenas, seconds)
        # one act() call decides for all arenas, so divide by the number of arenas
        outcome.update(errors=ctrl.errors, dead=ctrl.dead, last_error=ctrl.last_error,
                       ms=1000.0 * spent[0] / max(spent[1], 1) / arenas)
        return outcome
    finally:
        ctrl.close()


def _problem(result: dict[str, Any]) -> str | None:
    """Why the program must be sent back (worker died, exceptions, too slow), or None."""
    if result["dead"]:
        return f"The program was disabled: {result['last_error']}"
    if result["errors"]:
        return (f"{result['errors']} exceptions in act() during a smoke match; last: "
                f"{result['last_error']}")
    if result["ms"] is not None and result["ms"] > MAX_MS:
        return (f"Too slow: act() took {result['ms']:.1f} ms per decision on average; it must "
                "average under 5 ms.")
    return None


def generate(backend: LLMBackend, task: str, out_dir: Path, opponents: list[str],
             maps: torch.Tensor, max_repairs: int = 2, seconds: float = 30.0,
             arenas: int = 2) -> dict[str, Any]:
    """Ask for a program, repair it until it works (at most ``max_repairs`` times), and save
    ``program.py``, every reply and ``summary.json`` in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt, attempts, code = task, [], ""
    saved = False
    for attempt in range(max_repairs + 1):
        # 1. one fresh single-turn request
        t0 = time.time()
        reply = backend.complete(SYSTEM, [{"role": "user", "content": prompt}])
        (out_dir / f"reply_{attempt}.md").write_text(reply)
        # 2. check it: code block, sandbox whitelist, then a short smoke match
        outcome: dict[str, Any] | None = None
        try:
            code = extract_code(reply)
            validate_code(code)
            outcome = smoke(code, opponents, maps, seconds, arenas)
            error = _problem(outcome)
        except ValueError as exc:
            error = str(exc)
        attempts.append({"attempt": attempt, "seconds": round(time.time() - t0, 1),
                         "error": error, "smoke": outcome, "lines": code.count("\n"),
                         "usage": backend.usage[-1] if backend.usage else None})
        logger.info("attempt %d: %s", attempt, error or "works")
        # 3. save a working program, or send the task again with the error and the code
        if error is None:
            (out_dir / "program.py").write_text(code)
            saved = True
            break
        prompt = REPAIR2.format(task=task, error=error, code=code or reply[-20000:])
    # total cost in USD of every request this backend has made
    costs = []
    for call_usage in backend.usage:
        costs.append(float(call_usage.get("usd", 0.0)))
    summary = {"backend": backend.name, "model": getattr(backend, "model", None), "saved": saved,
               "lines": code.count("\n") if saved else None, "attempts": attempts,
               "usd": round(sum(costs), 4)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
