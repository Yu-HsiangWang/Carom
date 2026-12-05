"""The stress test: check how exploitable the self-play policies really are, then try to patch
the blind spots it finds.

Stage 1 (attack) trains stronger exploiters than the exploiter test's 75M-step MLP+GRU
attacker; stage 2 (harden) fine-tunes the most exploited victims against those exploiters, next
to a matched control that never meets them; stage 3 (re-attack) trains a fresh stage-1 attacker
against every hardened and control policy. This module writes the queue lines for each stage
and scores the finished runs; the ``carom-stress-test`` CLI wraps it (docs/stress_test.md).
"""
# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
# later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from carom.env.config import EnvConfig
from carom.eval.exploit import exploitability
from carom.eval.match import play_matches
from carom.eval.tournament import ControllerFactory
from carom.rl.checkpoint import load_policy

logger = logging.getLogger(__name__)

BOTS = ("random", "chaser", "sniper", "kiter")


# ---------------------------------------------------------------------------- naming
def victim_key(ckpt: str | Path) -> str:
    """Short name of the policy in ``ckpt``: ``pfsp_s0`` for ``runs/E1_pfsp_s0_<stamp>/...``,
    ``adv_pfsp_s0`` / ``ctl_pfsp_s0`` for a hardened / control run of the stress test."""
    run = Path(ckpt).parent.name
    parts = run.split("_")
    if parts[0] == "E1":
        return "_".join(parts[1:3])
    if parts[0] == "E13H":
        return "_".join(parts[1:4])
    return run


def variant_of(run: str | Path) -> str:
    """Which attacker an exploiter run is: ``e7`` (the exploiter test's attacker, Henry's 75M
    MLP+GRU), ``fresh`` (250M MLP+GRU), ``init`` (victim-initialised: seed 1 in stage 1, seeds
    2-3 in the follow-up), ``arch`` (follow-up: the victim's EntityGRU architecture from random
    weights, 75M) or ``reattack`` (stage 3)."""
    name = Path(run).name
    if name.startswith("E7_"):
        return "e7"
    for prefix, variant in (("E13A_fresh_", "fresh"), ("E13A_init_", "init"),
                            ("E13B_arch", "arch"), ("E13B_init", "init"),
                            ("E13R_", "reattack")):
        if name.startswith(prefix):
            return variant
    raise ValueError(f"not an exploiter run: {name}")


# ---------------------------------------------------------------------------- job lines
@dataclass(frozen=True)
class Budgets:
    """Agent-step budgets per stage."""

    fresh: int = 250_000_000      # equal to the self-play victims' own budget
    init: int = 75_000_000        # the exploiter test's, to isolate the initialisation's effect
    harden: int = 100_000_000
    reattack: int = 250_000_000   # the stage-1 fresh recipe, so before/after are comparable


def _extra(runs_root: str | None, overrides: Iterable[str]) -> str:
    """The words appended to every queue line (``runs_root=...`` and overrides), or ``""``."""
    parts = [f"runs_root={runs_root}"] if runs_root else []
    parts += list(overrides)
    return (" " + " ".join(parts)) if parts else ""


def attack_lines(victims: Iterable[str | Path], budgets: Budgets, seed: int = 1,
                 runs_root: str | None = None, overrides: Iterable[str] = ()) -> list[str]:
    """Stage 1: one fresh and one victim-initialised exploiter per victim checkpoint.

    The fresh MLP+GRU exploiter gets the victim's own 250M-step budget (its fraction checkpoints
    give exploitability against attacker budget); the victim-initialised one starts from the
    victim's weights with the exploiter test's 75M. ``seed`` differs from the exploiter test's 0
    so the fresh attacker does not replay that test's initialisation."""
    extra = _extra(runs_root, overrides)
    lines = []
    for victim_ckpt in victims:
        victim = Path(victim_ckpt)
        key = victim_key(victim)
        lines.append(f"carom-train exp=E13 tag=E13A_fresh_{key} selfplay=fixed "
                     f"selfplay.target_ckpt={victim} model=mlp_gru seed={seed} "
                     f"budget_steps={budgets.fresh}{extra}")
        lines.append(f"carom-train exp=E13 tag=E13A_init_{key} selfplay=fixed "
                     f"selfplay.target_ckpt={victim} model=entity_gru init.run={victim.parent} "
                     f"seed={seed} budget_steps={budgets.init}{extra}")
    return lines


def harden_lines(plan: dict[str, list[str]], victim_ckpts: dict[str, str], budgets: Budgets,
                 adv_frac: float = 0.5, seed: int = 0, runs_root: str | None = None,
                 overrides: Iterable[str] = ()) -> list[str]:
    """Stage 2: per victim, an adversarial fine-tune and its matched control.

    Both warm-start from the victim (weights and opponent pool), train with the binary reward
    (the self-play runs' shaping had annealed to zero by the end of training) and the Arena v1
    training's gentler fine-tune step size, and load the same exploiters; only ``adv_frac``, the
    chance that a group of games faces one of the exploiters, differs (0 for the control)."""
    extra = _extra(runs_root, overrides)
    lines = []
    for key, adversaries in plan.items():
        ckpt = Path(victim_ckpts[key])
        adversary_paths = []
        for adversary in adversaries:
            adversary_paths.append(str(adversary))
        advs = "[" + ",".join(adversary_paths) + "]"
        for arm, frac in (("adv", adv_frac), ("ctl", 0.0)):
            lines.append(f"carom-train exp=E13 tag=E13H_{arm}_{key} selfplay=harden "
                         f"selfplay.adversaries={advs} selfplay.adv_frac={frac} "
                         f"init.run={ckpt.parent} reward=binary ppo.lr=1.0e-4 "
                         f"ppo.ent_coef=0.001 seed={seed} budget_steps={budgets.harden}{extra}")
    return lines


def followup_lines(victims: Iterable[str | Path], budget: int = 75_000_000,
                   arch_seeds: Iterable[int] = (1, 2, 3), init_seeds: Iterable[int] = (2, 3),
                   runs_root: str | None = None, overrides: Iterable[str] = ()) -> list[str]:
    """The follow-up: separate the two ways the victim-initialised attacker differs from the
    exploiter test's attacker.

    ``arch`` exploiters have the victim's EntityGRU architecture but random weights; ``init``
    exploiters repeat stage 1's victim-initialised attacker with new seeds (stage 1 ran seed 1).
    All train for the exploiter test's 75M steps, so per victim: the exploiter test's attacker
    vs arch isolates the architecture, arch vs init isolates the starting weights, and the init
    seeds give the attacker's own seed spread."""
    extra = _extra(runs_root, overrides)
    arch_seeds, init_seeds = list(arch_seeds), list(init_seeds)  # reused for every victim
    lines = []
    for victim_ckpt in victims:
        victim = Path(victim_ckpt)
        key = victim_key(victim)
        for seed in arch_seeds:
            lines.append(f"carom-train exp=E13 tag=E13B_arch{seed}_{key} selfplay=fixed "
                         f"selfplay.target_ckpt={victim} model=entity_gru seed={seed} "
                         f"budget_steps={budget}{extra}")
        for seed in init_seeds:
            lines.append(f"carom-train exp=E13 tag=E13B_init{seed}_{key} selfplay=fixed "
                         f"selfplay.target_ckpt={victim} model=entity_gru "
                         f"init.run={victim.parent} seed={seed} budget_steps={budget}{extra}")
    return lines


def reattack_lines(hardened: Iterable[str | Path], budgets: Budgets, seed: int = 1,
                   runs_root: str | None = None, overrides: Iterable[str] = ()) -> list[str]:
    """Stage 3: the stage-1 fresh attacker against every hardened and control policy. Did the
    patch close the blind spot, or only the one exploit it was shown?"""
    extra = _extra(runs_root, overrides)
    lines = []
    for hardened_ckpt in hardened:
        ckpt = Path(hardened_ckpt)
        lines.append(f"carom-train exp=E13 tag=E13R_{victim_key(ckpt)} selfplay=fixed "
                     f"selfplay.target_ckpt={ckpt} model=mlp_gru seed={seed} "
                     f"budget_steps={budgets.reattack}{extra}")
    return lines


# ---------------------------------------------------------------------------- scoring
def exploiter_checkpoints(run: Path, all_ckpts: bool) -> list[Path]:
    """``final.pt`` plus, with ``all_ckpts``, the fraction checkpoints ``ckpt/iter_*.pt``."""
    found = sorted((run / "ckpt").glob("iter_*.pt")) if all_ckpts else []
    return found + ([run / "final.pt"] if (run / "final.pt").exists() else [])


def score_exploiters(runs: Iterable[str | Path], maps: torch.Tensor, games: int,
                     device: str | torch.device, all_ckpts: bool = True,
                     cfg: EnvConfig | None = None, seed: int = 0) -> list[dict[str, Any]]:
    """Exploiter-vs-target score for every finished exploiter run (and, for the fresh
    attackers, their fraction checkpoints).

    Each row has the attacker ``variant``, the ``victim`` key, the attacker's ``steps`` and
    the exploiter's score (win + half a draw), as in ``carom-eval exploit-final``."""
    cfg = cfg if cfg is not None else EnvConfig()
    run_dirs = []
    for run_path in runs:
        run_dirs.append(Path(run_path))
    rows = []
    for run in sorted(run_dirs):
        if not (run / "final.pt").exists():
            logger.info("skip %s: no final.pt yet", run.name)
            continue
        run_cfg = OmegaConf.load(run / "config.yaml")
        target = str(run_cfg.selfplay.target_ckpt)
        # the budget curve comes from the fresh attackers; the others are scored at the end
        for ckpt in exploiter_checkpoints(run, all_ckpts and variant_of(run) == "fresh"):
            _, meta = load_policy(ckpt, "cpu")
            row = exploitability(ckpt, target, maps, games, cfg, device, seed)
            row.update(run=run.name, variant=variant_of(run), victim=victim_key(target),
                       steps=int(meta.get("env_steps") or 0), final=ckpt.name == "final.pt",
                       seed=int(OmegaConf.select(run_cfg, "seed", default=0)))
            rows.append(row)
            logger.info("%s %s vs %s: %.3f", run.name, ckpt.name, row["victim"], row["score"])
    return rows


def best_attacks(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per victim, the strongest final exploiter (highest score) across all variants."""
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not row.get("final") or row["variant"] == "reattack":
            continue  # only finished stage-1 (and exploiter-test, follow-up) attackers count
        if row["victim"] not in best or row["score"] > best[row["victim"]]["score"]:
            best[row["victim"]] = row
    return best


def _final_exploiters(rows: list[dict[str, Any]], victim: str) -> list[str]:
    """Every finished exploiter that attacked ``victim`` (stage-3 re-attackers aside), sorted."""
    exploiters: set[str] = set()
    for row in rows:
        if row["victim"] == victim and row.get("final") and row["variant"] != "reattack":
            exploiters.add(row["exploiter"])
    return sorted(exploiters)


def plan_hardening(rows: list[dict[str, Any]], top: int,
                   victims: list[str] | None = None) -> dict[str, list[str]]:
    """Victims to harden (the ``top`` most exploited by their best attacker, unless named) and,
    for each, every final exploiter that attacked it."""
    best = best_attacks(rows)

    def minus_best_score(key: str) -> float:
        """Sort key: the victim's best attack score, negated so the highest comes first."""
        return -best[key]["score"]

    if victims:
        chosen = victims
    else:
        chosen = sorted(best, key=minus_best_score)[:top]
    plan = {}
    for key in chosen:
        advs = _final_exploiters(rows, key)
        if not advs:
            raise ValueError(f"no finished exploiter attacked {key}")
        plan[key] = advs
    return plan


# ---------------------------------------------------------------------------- report
def _duel(factory: ControllerFactory, a: dict[str, Any], b: dict[str, Any], maps: torch.Tensor,
          games: int, cfg: EnvConfig, device: str | torch.device, seed: int) -> dict[str, float]:
    """``a`` against ``b``: games played and ``a``'s win rate, draw rate and score."""
    outcome = play_matches(factory(a, games // 2), factory(b, games // 2), maps, games, cfg,
                           device, seed)
    g = max(1, outcome.games)
    return {"games": outcome.games, "win": outcome.wins_a / g, "draw": outcome.draws / g,
            "score": (outcome.wins_a + 0.5 * outcome.draws) / g}


def _net(name: str, path: str) -> dict[str, Any]:
    """A controller entry for the network checkpoint at ``path``."""
    return {"id": name, "kind": "net", "path": path}


def _replay_exploiters(adversaries: list[str], policies: dict[str, str], maps: torch.Tensor,
                       games: int, cfg: EnvConfig, device: str | torch.device,
                       seed: int) -> dict[str, list[float]]:
    """Replay every exploiter checkpoint in ``adversaries`` against each of the ``policies``
    (arm -> checkpoint); returns each arm's exploiter scores."""
    known: dict[str, list[float]] = {}
    for arm in policies:
        known[arm] = []
    for exploiter in adversaries:
        for arm, path in policies.items():
            known[arm].append(exploitability(exploiter, path, maps, games, cfg, device,
                                             seed)["score"])
    return known


def _bot_strength(factory: ControllerFactory, key: str, policies: dict[str, str],
                  maps: torch.Tensor, bot_games: int, cfg: EnvConfig,
                  device: str | torch.device, seed: int) -> dict[str, float]:
    """Mean score of each of the ``policies`` (arm -> checkpoint of victim ``key``) against
    the scripted bots."""
    bots: dict[str, float] = {}
    for arm, path in policies.items():
        scores = []
        for bot_name in BOTS:
            opponent = {"id": bot_name, "kind": "scripted", "bot": bot_name, "seed": 1}
            scores.append(_duel(factory, _net(f"{arm}_{key}", path), opponent, maps,
                                bot_games, cfg, device, seed)["score"])
        bots[arm] = sum(scores) / len(scores)
    return bots


def hardening_report(plan: dict[str, list[str]], victim_ckpts: dict[str, str],
                     hardened: dict[str, str], attack_rows: list[dict[str, Any]],
                     reattack_rows: list[dict[str, Any]], maps: torch.Tensor, games: int,
                     bot_games: int, device: str | torch.device,
                     cfg: EnvConfig | None = None, seed: int = 0) -> list[dict[str, Any]]:
    """One row per hardened victim.

    - ``known``: the exploiters the fine-tune trained against, replayed against the original
      (``orig``), the adversarially fine-tuned (``adv``) and the control (``ctl``) policy;
    - ``fresh``: a fresh 250M attacker's score: stage 1 against the original, stage 3 against
      ``adv`` and ``ctl`` (same recipe and seed);
    - ``bots``: mean score against the four scripted bots, and ``vs_orig``: head-to-head
      score of ``adv`` and ``ctl`` against the original, to catch a patch that costs strength.
    """
    cfg = cfg if cfg is not None else EnvConfig()
    factory = ControllerFactory(cfg, device)
    # the fresh attacker's final score per victim: stage 1 (before) and stage 3 (after)
    fresh_before: dict[str, float] = {}
    for row in attack_rows:
        if row["variant"] == "fresh" and row.get("final"):
            fresh_before[row["victim"]] = row["score"]
    fresh_after: dict[str, float] = {}
    for row in reattack_rows:
        if row.get("final"):
            fresh_after[row["victim"]] = row["score"]
    out = []
    for key, adversaries in plan.items():
        policies = {"orig": victim_ckpts[key], "adv": hardened[f"adv_{key}"],
                    "ctl": hardened[f"ctl_{key}"]}
        # 1. replay every known exploiter against the original, hardened and control policy
        known = _replay_exploiters(adversaries, policies, maps, games, cfg, device, seed)
        # 2. general strength: mean score against the scripted bots
        bots = _bot_strength(factory, key, policies, maps, bot_games, cfg, device, seed)
        # 3. the hardened and control policy head-to-head against the original
        vs_orig: dict[str, float] = {}
        for arm in ("adv", "ctl"):
            vs_orig[arm] = _duel(factory, _net(f"{arm}_{key}", policies[arm]),
                                 _net(f"orig_{key}", policies["orig"]), maps, games, cfg,
                                 device, seed)["score"]
        # 4. the known exploiters' scores per policy: mean, max and each one
        known_mean: dict[str, float] = {}
        for arm, exploit_scores in known.items():
            known_mean[arm] = sum(exploit_scores) / len(exploit_scores)
        known_summary: dict[str, dict[str, Any]] = {}
        for arm, exploit_scores in known.items():
            known_summary[arm] = {"mean": known_mean[arm], "max": max(exploit_scores),
                                  "each": exploit_scores}
        out.append({
            "victim": key, "adversaries": adversaries,
            "known": known_summary,
            "fresh": {"orig": fresh_before.get(key), "adv": fresh_after.get(f"adv_{key}"),
                      "ctl": fresh_after.get(f"ctl_{key}")},
            "bots": bots, "vs_orig": vs_orig,
        })
        logger.info("%s: known exploit %.3f -> adv %.3f / ctl %.3f", key, known_mean["orig"],
                    known_mean["adv"], known_mean["ctl"])
    return out


def write_json(path: str | Path, obj: object) -> None:
    """Pretty-printed JSON, creating the parent folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
    logger.info("wrote %s", path)
