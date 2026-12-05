"""AlphaStar-style league (Vinyals et al., 2019), scaled down to three learners.

- main: PFSP over every snapshot plus ``main_self_frac`` self-play; snapshotted
  every ``snapshot_every`` iterations.
- main exploiter: plays only the live main agent; when it beats main (EMA score
  > threshold with enough games) or runs out of iterations, it is snapshotted into
  the pool and reset to main's current weights.
- league exploiter: PFSP over all snapshots (no self-play); same trigger, then reset
  to main's weights with probability ``league_reset_prob``.
The three learners split the arenas 50/25/25, so total compute matches other schemes.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from collections.abc import Sequence
from typing import Any

import torch
from omegaconf import DictConfig

from carom.rl.ppo import PPOUpdater
from carom.rl.rollout import LearnerContext
from carom.rl.samplers import LiveSampler, PFSPSampler

logger = logging.getLogger(__name__)
_EMA = 0.1  # step size of the exploiters' running (EMA) score


def split_envs(num_envs: int, shares: Sequence[float]) -> list[torch.Tensor]:
    """Contiguous, disjoint arena slices with the given shares (last takes the rest)."""
    sizes = []
    for share in shares[:-1]:
        sizes.append(int(num_envs * share))
    sizes.append(num_envs - sum(sizes))
    return list(torch.arange(num_envs).split(sizes))


class League:
    """Applies snapshot and reset rules after each PPO update."""

    def __init__(self, trainer: Any, cfg: DictConfig, ctx: dict[str, LearnerContext]) -> None:
        self.trainer = trainer
        self.cfg = cfg
        self.ctx = ctx
        # Per exploiter: EMA score, games and iterations since its last reset
        self.ema = {"main_exploiter": 0.5, "league_exploiter": 0.5}
        self.episodes = {"main_exploiter": 0.0, "league_exploiter": 0.0}
        self.iters = {"main_exploiter": 0, "league_exploiter": 0}

    def _observe(self, role: str, tallies: dict[str, float]) -> None:
        """Fold this iteration's games into the exploiter's EMA score."""
        # the main exploiter plays live main; the league exploiter plays pool snapshots
        kind = "live" if role == "main_exploiter" else "snapshot"
        games = tallies.get(f"{role}/{kind}_games", 0.0)
        if games > 0:
            score = tallies[f"{role}/{kind}_score"] / games
            self.ema[role] += _EMA * (score - self.ema[role])
            self.episodes[role] += games
        self.iters[role] += 1

    def _snapshot(self, role: str, it: int) -> dict[str, Any]:
        """Add learner ``role``'s current policy to the pool; returns the event to log."""
        tr = self.trainer
        sid = tr.pool.add(self.ctx[role].model, tr.model_cfg, {"role": role, "iteration": it})
        ema = self.ema.get(role)
        return {"event": "snapshot", "role": role, "id": sid,
                "ema": None if ema is None else round(ema, 3)}

    def _reset_to_main(self, role: str) -> dict[str, Any]:
        """Restart learner ``role`` from main's weights with a fresh optimizer and memory."""
        tr = self.trainer
        ctx = self.ctx[role]
        ctx.model.load_state_dict(self.ctx["main"].model.state_dict())
        ctx.updater = PPOUpdater(ctx.model, tr.ppo_cfg, tr.total_iters, seed=int(tr.cfg.seed))
        ctx.state.zero_()
        return {"event": "reset", "role": role}

    def after_update(self, it: int, tallies: dict[str, float]) -> list[dict[str, Any]]:
        """Snapshot main periodically; snapshot/reset exploiters when triggered."""
        events: list[dict[str, Any]] = []
        # 1. main joins the pool every snapshot_every iterations
        if (it + 1) % int(self.trainer.cfg.pool.snapshot_every) == 0:
            events.append(self._snapshot("main", it))
        for role in ("main_exploiter", "league_exploiter"):
            # 2. update the exploiter's score against its opponents
            self._observe(role, tallies)
            # 3. trigger: it wins (EMA score above the threshold over enough games) or times out
            won = (self.ema[role] > float(self.cfg.exploiter_threshold)
                   and self.episodes[role] >= float(self.cfg.exploiter_min_episodes))
            if not (won or self.iters[role] >= int(self.cfg.exploiter_max_iters)):
                continue
            # 4. freeze it into the pool; the main exploiter always restarts from main, the
            #    league exploiter only with probability league_reset_prob (one rng draw)
            events.append(self._snapshot(role, it))
            reset = role == "main_exploiter" or (
                self.trainer.rng.random() < float(self.cfg.league_reset_prob))
            if reset:
                events.append(self._reset_to_main(role))
            # 5. its trigger statistics start over
            self.ema[role], self.episodes[role], self.iters[role] = 0.5, 0.0, 0
        return events

    def state_dict(self) -> dict[str, Any]:
        """Trigger bookkeeping for resume."""
        return {"ema": dict(self.ema), "episodes": dict(self.episodes), "iters": dict(self.iters)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore trigger bookkeeping."""
        self.ema, self.episodes, self.iters = state["ema"], state["episodes"], state["iters"]


def build_league(trainer: Any) -> tuple[list[LearnerContext], League]:
    """Create the three learners over a 50/25/25 arena split (``selfplay.shares``)."""
    cfg = trainer.cfg.selfplay
    slices = split_envs(int(trainer.cfg.num_envs), list(cfg.shares))
    main = trainer.make_context(
        "main", slices[0], PFSPSampler(self_frac=float(cfg.main_self_frac), power=float(cfg.power)))
    live = {"main": main.model}  # the main exploiter plays the live, still-training main
    main_exp = trainer.make_context("main_exploiter", slices[1], LiveSampler("main"), live)
    league_exp = trainer.make_context(
        "league_exploiter", slices[2], PFSPSampler(self_frac=0.0, power=float(cfg.power)))
    contexts = {"main": main, "main_exploiter": main_exp, "league_exploiter": league_exp}
    return [main, main_exp, league_exp], League(trainer, cfg, contexts)
