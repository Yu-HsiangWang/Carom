"""Generalization to held-out maps/opponents and robustness to perturbed dynamics."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Sequence
from typing import Any

import torch

from carom.env.config import EnvConfig
from carom.env.maps import load_maps
from carom.eval.match import play_matches
from carom.eval.tournament import ControllerFactory

# Perturbation settings for evaluation; training domain randomization is switched off
# so "nominal" is the clean reference.
PERTURBATIONS: dict[str, dict[str, Any]] = {
    "nominal": {"dr": False},
    "lidar_noise_x3": {"dr": False, "lidar_noise": 0.06},
    "speed_pm30": {"dr": False, "dyn_range": (0.7, 1.3)},
    "delay_2": {"dr": False, "delay": 2},
}


def _row(agent: str, bot: str, r: Any, **extra: Any) -> dict[str, Any]:
    """One table row from a MatchResult ``r``: rates from the agent's point of view."""
    g = max(1, r.games)
    row: dict[str, Any] = {"agent": agent, "bot": bot, "games": r.games, "win": r.wins_a / g,
                           "draw": r.draws / g, "loss": r.wins_b / g,
                           "score": (r.wins_a + 0.5 * r.draws) / g, "mean_len": r.mean_len,
                           "accuracy": r.acc_a}
    row.update(extra)  # the extra columns (split or setting) go last
    return row


def generalization_table(
    agents: list[dict[str, Any]],
    bots: list[str],
    splits: Sequence[str] = ("test_id", "test_ood"),
    n_games: int = 512,
    cfg: EnvConfig | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Each agent vs each scripted bot on in-distribution and held-out maze maps."""
    cfg = cfg if cfg is not None else EnvConfig()
    factory = ControllerFactory(cfg, device)
    rows = []
    for split in splits:
        maps = load_maps(split)
        for agent in agents:
            for bot in bots:
                b = {"id": bot, "kind": "scripted", "bot": bot, "seed": 1}
                r = play_matches(factory(agent, n_games // 2), factory(b, n_games // 2), maps,
                                 n_games, cfg, device, seed)
                rows.append(_row(agent["id"], bot, r, split=split))
    return rows


def perturbation_table(
    agents: list[dict[str, Any]],
    bots: list[str],
    n_games: int = 512,
    cfg: EnvConfig | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
    settings: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Each agent vs each bot under sensor noise, actuation changes, and delay."""
    cfg = cfg if cfg is not None else EnvConfig()
    settings = settings if settings is not None else PERTURBATIONS
    factory = ControllerFactory(cfg, device)
    maps = load_maps("test_id")
    rows = []
    for name, dyn in settings.items():
        for agent in agents:
            for bot in bots:
                b = {"id": bot, "kind": "scripted", "bot": bot, "seed": 1}
                r = play_matches(factory(agent, n_games // 2), factory(b, n_games // 2), maps,
                                 n_games, cfg, device, seed, dynamics=dyn)
                rows.append(_row(agent["id"], bot, r, setting=name))
    return rows
