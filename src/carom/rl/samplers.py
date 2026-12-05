"""Opponent sampling schemes: naive self-play, FSP, PFSP, fixed, and live opponents.

A sampler decides who one group of arenas plays next; ``OpponentManager`` (opponents.py)
calls it at the start of a run and whenever it rotates a group.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from carom.rl.pool import SnapshotPool


@dataclass(frozen=True)
class OpponentSpec:
    """Who a group of arenas plays: the learner itself, a frozen snapshot, or another
    live (still-training) learner."""

    kind: Literal["self", "snapshot", "live", "scripted"]
    snapshot_id: int = -1  # pool id, for kind "snapshot"
    live_name: str = ""  # learner name for "live", bot name for "scripted"


SELF = OpponentSpec("self")


class OpponentSampler(ABC):
    """Draws an opponent for one group of arenas."""

    @abstractmethod
    def sample(self, pool: SnapshotPool, rng: np.random.Generator) -> OpponentSpec:
        """Return an OpponentSpec."""


class NaiveSampler(OpponentSampler):
    """Always the current self (naive self-play)."""

    def sample(self, pool: SnapshotPool, rng: np.random.Generator) -> OpponentSpec:
        return SELF


class FSPSampler(OpponentSampler):
    """Fictitious self-play: uniform over past snapshots, plus ``self_frac`` current self.

    ``bot_frac`` > 0 mixes scripted bots into the opponent pool (used only for the
    deployment champions; research runs keep it at 0, which leaves sampling unchanged).
    """

    def __init__(self, self_frac: float = 0.2, roles: list[str] | None = None,
                 bot_frac: float = 0.0, bots: list[str] | None = None) -> None:
        self.self_frac = self_frac
        self.roles = roles  # only snapshots with these pool roles (None = all)
        self.bot_frac = bot_frac
        self.bots = list(bots) if bots else []

    def _ids(self, pool: SnapshotPool) -> list[int]:
        """The snapshots this sampler may draw."""
        if self.roles is None:
            return pool.ids()
        ids = []
        for role in self.roles:
            ids.extend(pool.ids(role=role))
        return ids

    def _weights(self, pool: SnapshotPool, ids: list[int]) -> np.ndarray:
        """Unnormalized sampling weights of ``ids`` (FSP: uniform)."""
        return np.ones(len(ids))

    def sample(self, pool: SnapshotPool, rng: np.random.Generator) -> OpponentSpec:
        # 1. with probability bot_frac, a scripted bot (uniform over ``bots``)
        if self.bot_frac > 0 and self.bots and rng.random() < self.bot_frac:
            return OpponentSpec("scripted", live_name=self.bots[int(rng.integers(len(self.bots)))])
        # 2. with probability self_frac (or while the pool is empty), the current self
        ids = self._ids(pool)
        if not ids or rng.random() < self.self_frac:
            return SELF
        # 3. otherwise a snapshot, drawn with probability proportional to its weight
        w = self._weights(pool, ids)
        if w.sum() <= 0:  # every PFSP weight is 0 when the learner beats every snapshot
            w = np.ones(len(ids))
        return OpponentSpec("snapshot", int(rng.choice(ids, p=w / w.sum())))


class PFSPSampler(FSPSampler):
    """Prioritized FSP (AlphaStar): weight snapshots by ``(1 - p_win) ** power``."""

    def __init__(self, self_frac: float = 0.2, power: float = 2.0,
                 roles: list[str] | None = None, bot_frac: float = 0.0,
                 bots: list[str] | None = None) -> None:
        super().__init__(self_frac, roles, bot_frac, bots)
        self.power = power

    def _weights(self, pool: SnapshotPool, ids: list[int]) -> np.ndarray:
        """Opponents the learner rarely beats get the most games (p_win: its EMA score)."""
        weights = []
        for sid in ids:
            weights.append((1.0 - pool.win_rate(sid)) ** self.power)
        return np.array(weights)


ADVERSARY = "adversary"


# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang.
class HardenSampler(PFSPSampler):
    """Adversarial fine-tuning (the stress test, docs/stress_test.md): with probability
    ``adv_frac`` a group faces one of the frozen exploiters found for this policy (pool role
    ``adversary``, uniform), otherwise PFSP over the rest of the pool, exactly as in the
    self-play scheme comparison.

    ``adv_frac=0`` is the matched control: the same pool, budget and step size, but the
    exploiters are never drawn (and no extra random number is consumed for them).
    """

    def __init__(self, adv_frac: float = 0.5, self_frac: float = 0.2, power: float = 2.0,
                 bot_frac: float = 0.0, bots: list[str] | None = None) -> None:
        super().__init__(self_frac, power, None, bot_frac, bots)
        if not 0.0 <= adv_frac <= 1.0:
            raise ValueError(f"adv_frac must be in [0, 1], got {adv_frac}")
        self.adv_frac = adv_frac

    def _ids(self, pool: SnapshotPool) -> list[int]:
        """Every snapshot except the exploiters."""
        ids = []
        for sid in pool.ids():
            if pool.meta(sid).get("role") != ADVERSARY:
                ids.append(sid)
        return ids

    def sample(self, pool: SnapshotPool, rng: np.random.Generator) -> OpponentSpec:
        adversaries = pool.ids(role=ADVERSARY)
        # ``adv_frac > 0`` is checked first, so the control run draws no extra random number
        if adversaries and self.adv_frac > 0 and rng.random() < self.adv_frac:
            return OpponentSpec("snapshot", int(rng.choice(adversaries)))
        return super().sample(pool, rng)


class FixedSampler(OpponentSampler):
    """Always one snapshot (exploiter training against a frozen target)."""

    def __init__(self, snapshot_id: int) -> None:
        self.snapshot_id = snapshot_id

    def sample(self, pool: SnapshotPool, rng: np.random.Generator) -> OpponentSpec:
        return OpponentSpec("snapshot", self.snapshot_id)


class LiveSampler(OpponentSampler):
    """Always another live learner by name (the league's main exploiter vs main)."""

    def __init__(self, live_name: str) -> None:
        self.live_name = live_name

    def sample(self, pool: SnapshotPool, rng: np.random.Generator) -> OpponentSpec:
        return OpponentSpec("live", live_name=self.live_name)


def build_sampler(name: str, **kwargs: Any) -> OpponentSampler:
    """Construct a sampler by scheme name: naive, fsp, pfsp, harden, fixed, live."""
    table: dict[str, type[OpponentSampler]] = {
        "naive": NaiveSampler, "fsp": FSPSampler, "pfsp": PFSPSampler,
        "harden": HardenSampler, "fixed": FixedSampler, "live": LiveSampler,
    }
    if name not in table:
        raise ValueError(f"unknown sampler {name!r}; choose from {sorted(table)}")
    return table[name](**kwargs)
