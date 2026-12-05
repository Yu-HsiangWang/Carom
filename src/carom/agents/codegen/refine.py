"""The agentic refinement loop: write -> validate -> play -> report -> rewrite.

Each round the LLM's program must pass the sandbox check and start in a worker (repaired if
not), then plays the scripted bots on held-out maps; a report of the results is the next message.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from carom.agents.codegen.backends import LLMBackend, extract_code
from carom.agents.codegen.controller import CodeController
from carom.agents.codegen.sandbox import validate_code
from carom.agents.codegen.spec import PROMPTS, SYSTEM
from carom.agents.scripted import make_bot
from carom.analysis.errors import classify_losses
from carom.env.config import EnvConfig
from carom.env.maps import load_maps
from carom.eval.controllers import ScriptedController
from carom.eval.match import play_matches

logger = logging.getLogger(__name__)
# The follow-up messages sent to the LLM (exact text of the recorded experiments).
FEEDBACK = ("Here is how your controller performed on held-out validation maps.\n\n{report}\n\n"
            "Improve your controller. Reply with the full updated program in one ```python "
            "block.")
REPAIR = ("Your code could not run: {error}\nFix it and reply with the full program in one "
          "```python block.")


def evaluate_code(code: str, opponents: list[str], games: int, device: str = "cpu",
                  split: str = "val", seed: int = 0,
                  cfg: EnvConfig | None = None) -> dict[str, Any]:
    """Play ``games`` per scripted opponent; score = mean of (wins + draws / 2) / games.

    Args:
        code: The controller program.
        opponents: Names of scripted bots (``SCRIPTED_BOTS``).
        games: Games per opponent, half of them with the program as tank 0.
        cfg: The rules (classic by default; ``arena_config()`` for the showcase).

    Returns:
        ``score``, results ``per_opponent``, and the program's runtime problems
        (``errors``, ``dead``, ``last_error``).
    """
    cfg, maps = (cfg if cfg is not None else EnvConfig()), load_maps(split)
    per_opponent: dict[str, Any] = {}
    errors, dead, last_error = 0, False, ""
    for name in opponents:
        # 1. the program against the scripted bot, each built for half of the games
        candidate = CodeController(code, "candidate", games // 2)
        bot = ScriptedController(make_bot(name, cfg, games // 2, device, seed=1), name)
        try:
            outcome = play_matches(candidate, bot, maps, games, cfg, device, seed,
                                   record_events=True)
        finally:
            candidate.close()
        # 2. keep the program's runtime problems for the report
        errors += candidate.errors
        dead |= candidate.dead
        last_error = candidate.last_error or last_error
        # 3. rates per game and the causes of the games it did not win
        causes = Counter(classify_losses(outcome.events, outcome.episodes))
        per_opponent[name] = {"win": outcome.wins_a / outcome.games,
                              "draw": outcome.draws / outcome.games,
                              "loss": outcome.wins_b / outcome.games, "accuracy": outcome.acc_a,
                              "mean_len_s": outcome.mean_len / 15.0, "loss_causes": dict(causes)}
    # 4. score: the mean over the opponents of (win rate + draw rate / 2)
    opponent_scores = []
    for rates in per_opponent.values():
        opponent_scores.append(rates["win"] + 0.5 * rates["draw"])
    score = sum(opponent_scores) / len(per_opponent)
    return {"score": score, "per_opponent": per_opponent, "errors": errors, "dead": dead,
            "last_error": last_error}


def format_report(ev: dict[str, Any]) -> str:
    """Compact plain-text report the model reads between rounds."""
    lines = [f"Overall score (win + draw/2): {ev['score']:.3f}"]
    for name, v in ev["per_opponent"].items():
        # e.g. "ricochet x2, zone x1", sorted by cause name
        cause_counts = []
        for cause, count in sorted(v["loss_causes"].items()):
            cause_counts.append(f"{cause} x{count}")
        causes = ", ".join(cause_counts)
        if causes == "":
            causes = "none"
        lines.append(f"- vs {name}: win {v['win']:.0%}, draw {v['draw']:.0%}, loss "
                     f"{v['loss']:.0%}, shot accuracy {v['accuracy']:.0%}, mean game "
                     f"{v['mean_len_s']:.1f} s; non-wins caused by: {causes}")
    if ev["errors"] or ev["dead"]:
        lines.append(f"Runtime problems: {ev['errors']} exceptions in act(); "
                     f"disabled={ev['dead']}; last error: {ev['last_error']}")
    return "\n".join(lines)


def _working_code(backend: LLMBackend, messages: list[dict[str, str]],
                  max_repairs: int) -> tuple[str, str]:
    """Ask for a program and repair it until it passes the sandbox check and starts in a
    worker. Returns ``(reply, code)``; raises ``ValueError`` once the repairs are used up."""
    reply = backend.complete(SYSTEM, messages)
    for attempt in range(max_repairs + 1):
        try:
            # 1. extract the code block and check it against the sandbox whitelist
            code = extract_code(reply)
            validate_code(code)
            # 2. make sure it compiles and starts in a real worker
            probe = CodeController(code, "probe", 1)
            probe.close()
            if probe.dead:
                raise ValueError(probe.last_error)
            return reply, code
        except ValueError as exc:
            if attempt == max_repairs:
                raise
            # 3. send the error back and ask for a fixed program (in a new list: the caller's
            #    conversation stays as it was)
            messages = list(messages)
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": REPAIR.format(error=exc)})
            reply = backend.complete(SYSTEM, messages)
    raise RuntimeError("unreachable")


def refine(backend: LLMBackend, prompt_id: str, rounds: int, out_dir: Path,
           opponents: list[str] | None = None, games: int = 64, device: str = "cpu",
           max_repairs: int = 2, cfg: EnvConfig | None = None,
           prompts: dict[str, str] | None = None) -> dict[str, Any]:
    """Run the loop and keep every version; the best validation round becomes best.py.

    Args:
        backend: The LLM that writes the programs.
        prompt_id: Key of the task prompt in ``prompts``.
        rounds: Number of write -> play -> report rounds.
        out_dir: Gets ``round_{r}.py`` / ``.json`` per round, ``best.py``, ``summary.json``.
        opponents: Scripted bots to play (default: all four).
        games: Games per opponent per round.
        max_repairs: Repair requests per round; a round without working code ends the loop.
        cfg: The rules (classic by default; ``arena_config()`` for the showcase).
        prompts: The prompt table (``PROMPTS`` by default; ``ARENA_PROMPTS`` for the showcase).

    Returns:
        The summary also written to ``summary.json``.
    """
    prompts = prompts if prompts is not None else PROMPTS
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opponents = opponents or ["random", "chaser", "sniper", "kiter"]
    messages = [{"role": "user", "content": prompts[prompt_id]}]
    history: list[dict[str, Any]] = []
    for r in range(1, rounds + 1):
        # 1. a program that runs, repaired if needed
        try:
            reply, code = _working_code(backend, messages, max_repairs)
        except (ValueError, RuntimeError) as exc:
            logger.warning("round %d produced no working code: %s", r, exc)
            history.append({"round": r, "score": None, "error": str(exc)})
            break
        # 2. play it and save the program and its results
        evaluation = evaluate_code(code, opponents, games, device, cfg=cfg)
        (out_dir / f"round_{r}.py").write_text(code)
        (out_dir / f"round_{r}.json").write_text(json.dumps(evaluation, indent=2))
        history.append({"round": r, "score": evaluation["score"], "errors": evaluation["errors"]})
        logger.info("round %d score %.3f", r, evaluation["score"])
        # 3. the report becomes the next user message (in a new list, like the repairs)
        messages = list(messages)
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user",
                         "content": FEEDBACK.format(report=format_report(evaluation))})
    # the best round: the first one with the highest score (None if no round had working code)
    best: dict[str, Any] | None = None
    for entry in history:
        if entry.get("score") is None:
            continue
        if best is None or entry["score"] > best["score"]:
            best = entry
    if best is not None:
        (out_dir / "best.py").write_text((out_dir / f"round_{best['round']}.py").read_text())
    summary = {"backend": backend.name, "prompt": prompt_id, "rounds": history,
               "best_round": best["round"] if best else None,
               "best_score": best["score"] if best else None, "usage": backend.usage}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
