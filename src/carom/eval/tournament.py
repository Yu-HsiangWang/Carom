"""Round-robin tournament rated with Bradley-Terry Elo.

Every pair of entries plays a paired match (``eval/match.py``) on the same maps with the same
seed, and the win/draw counts are turned into Elo ratings with 95% bootstrap intervals
(``eval/bradley_terry.py``). ``carom-eval tournament`` writes the result to data/results/.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from typing import Any

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.eval.bradley_terry import bootstrap_elo, fit_bradley_terry
from carom.eval.controllers import Controller, NetController, make_controller
from carom.eval.match import play_matches
from carom.models import PolicyNet
from carom.rl.checkpoint import load_policy

logger = logging.getLogger(__name__)


class ControllerFactory:
    """Builds fresh controllers per match, loading each checkpoint only once."""

    def __init__(self, cfg: EnvConfig, device: str | torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._nets: dict[str, PolicyNet] = {}  # entry id -> loaded network

    def __call__(self, entry: dict[str, Any], num_envs: int) -> Controller:
        """A new controller for ``entry`` that drives ``num_envs`` arenas."""
        if entry["kind"] == "net":
            if entry["id"] not in self._nets:
                self._nets[entry["id"]] = load_policy(entry["path"], self.device)[0]
            return NetController(self._nets[entry["id"]], entry["id"])
        return make_controller(entry, self.cfg, num_envs, self.device)


def run_tournament(
    entries: list[dict[str, Any]],
    maps: torch.Tensor,
    games_per_pair: int,
    cfg: EnvConfig,
    device: str | torch.device,
    seed: int,
    n_boot: int = 200,
) -> dict[str, Any]:
    """Play every pair of ``entries`` and rate them with Bradley-Terry Elo.

    Args:
        entries: Controller entries (``{"id", "kind", ...}``, see ``make_controller``).
        maps: Map bank; every pair plays the same maps with the same ``seed`` (paired design).
        games_per_pair: Games per pair, half with each entry as tank 0.
        seed: Match seed, also the seed of the bootstrap.
        n_boot: Bootstrap samples for the confidence intervals.

    Returns:
        JSON-ready dict: the entries; ``wins``, ``draws`` and ``games`` as [K, K] lists
        (``wins[i][j]`` = games i won against j); ``elo`` [K] with the ``random`` entry (or else
        the first entry) at 0; ``elo_ci`` [K, 2]; ``anchor_id`` and ``games_per_pair``.
    """
    k = len(entries)
    wins, draws, games = np.zeros((k, k)), np.zeros((k, k)), np.zeros((k, k))
    factory = ControllerFactory(cfg, device)
    # every pair (i, j) with i < j, in the order (0, 1), (0, 2), ..., (1, 2), ...
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            pairs.append((i, j))
    for n in range(len(pairs)):
        i, j = pairs[n]
        # 1. entry i (as controller a) against entry j, half the games on each side
        half = games_per_pair // 2
        outcome = play_matches(factory(entries[i], half), factory(entries[j], half), maps,
                               games_per_pair, cfg, device, seed)
        # 2. fill both cells of the symmetric result matrices
        wins[i, j], wins[j, i] = outcome.wins_a, outcome.wins_b
        draws[i, j] = draws[j, i] = outcome.draws
        games[i, j] = games[j, i] = outcome.games
        if (n + 1) % 25 == 0:
            logger.info("tournament: %d / %d pairs", n + 1, len(pairs))
    # 3. Bradley-Terry Elo with the random bot as the 0 point, and bootstrap 95% intervals
    ids: list[str] = []
    for entry in entries:
        ids.append(entry["id"])
    anchor = ids.index("random") if "random" in ids else 0
    elo = fit_bradley_terry(wins, draws, anchor)
    ci = bootstrap_elo(wins, draws, games, anchor, n_boot=n_boot, seed=seed)
    return {"entries": entries, "wins": wins.tolist(), "draws": draws.tolist(),
            "games": games.tolist(), "elo": elo.tolist(), "elo_ci": ci.tolist(),
            "anchor_id": ids[anchor], "games_per_pair": games_per_pair}
