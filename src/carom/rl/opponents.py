"""Per-learner opponent management over a slice of arenas.

The slice is split into contiguous groups; each group faces one opponent (the learner
itself, a frozen snapshot, or a live learner). Agent rows are indexed globally as
``env * 2 + side``; the learner always drives side 0, and also side 1 in self groups.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from collections import defaultdict

import numpy as np
import torch

from carom.agents.scripted import ScriptedPolicy, make_bot
from carom.env.arena import TankArena
from carom.env.config import EnvConfig
from carom.models import PolicyNet
from carom.rl.pool import SnapshotPool
from carom.rl.samplers import OpponentSampler, OpponentSpec

logger = logging.getLogger(__name__)


class OpponentManager:
    """Assigns opponents to groups, runs opponent policies, and tracks outcomes."""

    def __init__(
        self,
        env_ids: torch.Tensor,
        n_groups: int,
        pool: SnapshotPool,
        sampler: OpponentSampler,
        rng: np.random.Generator,
        device: str | torch.device,
        num_envs_total: int,
        live_models: dict[str, PolicyNet] | None = None,
        env_cfg: EnvConfig | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.env_cfg = env_cfg if env_cfg is not None else EnvConfig()
        self._bots: dict[str, ScriptedPolicy] = {}
        self.env_ids = env_ids.to(self.device)
        self.n = len(env_ids)
        self.n_groups = max(1, min(n_groups, self.n))
        # contiguous groups: local arena i belongs to group i * n_groups // n
        self.group_of_env = torch.arange(self.n, device=self.device) * self.n_groups // self.n
        self.pool = pool
        self.sampler = sampler
        self.rng = rng
        self.total = num_envs_total
        self.live_models = live_models if live_models is not None else {}
        self.specs: list[OpponentSpec] = []  # each group's opponent
        for _ in range(self.n_groups):
            self.specs.append(sampler.sample(pool, rng))
        self.opp_states: dict[int, torch.Tensor] = {}  # recurrent state per group
        self._rot = 0  # next group to re-draw (round-robin)
        self._rebuild()

    def _rebuild(self) -> None:
        """Recompute the row layout after the group opponents changed."""
        self_groups = []  # True for the groups that play the learner itself
        for g in range(self.n_groups):
            self_groups.append(self.specs[g].kind == "self")
        is_self = torch.tensor(self_groups, device=self.device)[self.group_of_env]
        self._learner_rows = torch.cat([self.env_ids * 2, self.env_ids[is_self] * 2 + 1])
        rows, start = [], 0
        self._slices: dict[int, tuple[int, int]] = {}
        self._by_key: dict[OpponentSpec, list[int]] = defaultdict(list)
        for g in range(self.n_groups):
            if self.specs[g].kind == "self":
                continue
            envs = self.env_ids[self.group_of_env == g]
            rows.append(envs * 2 + 1)
            self._slices[g] = (start, start + len(envs))
            self._by_key[self.specs[g]].append(g)
            start += len(envs)
        empty = torch.zeros(0, dtype=torch.long, device=self.device)
        self._opponent_rows = torch.cat(rows) if rows else empty

    def learner_rows(self) -> torch.Tensor:
        """Global agent rows the learner controls this rollout."""
        return self._learner_rows

    def opponent_rows(self) -> torch.Tensor:
        """Global agent rows driven by opponents (ordered by group)."""
        return self._opponent_rows

    def _model(self, spec: OpponentSpec) -> PolicyNet:
        """The network behind ``spec``: a pool snapshot or a live learner."""
        if spec.kind == "snapshot":
            return self.pool.get(spec.snapshot_id)
        return self.live_models[spec.live_name]

    def _state(self, g: int, model: PolicyNet) -> torch.Tensor:
        """Group ``g``'s recurrent state (fresh after a change of opponent or size)."""
        lo, hi = self._slices[g]
        st = self.opp_states.get(g)
        if st is None or st.shape != (hi - lo, model.state_dim):
            st = model.initial_state(hi - lo, self.device)
        return st

    def _bot_actions(self, name: str, arena: TankArena, starts_rows: torch.Tensor,
                     idx: torch.Tensor) -> torch.Tensor:
        """Actions of scripted bot ``name`` on the opponent rows ``idx``."""
        if name not in self._bots:
            self._bots[name] = make_bot(name, self.env_cfg, self.total, self.device, seed=0)
        bot = self._bots[name]
        envs = self._opponent_rows[idx] // 2
        mask = torch.zeros(self.total, dtype=torch.bool, device=self.device)
        mask[envs[starts_rows[idx]]] = True
        bot.reset(mask)
        return bot.act(arena.state, 1)[envs]

    def opponent_actions(
        self, obs_rows: torch.Tensor, priv_rows: torch.Tensor, starts_rows: torch.Tensor,
        arena: TankArena | None = None,
    ) -> torch.Tensor:
        """Actions ``[len(opponent_rows), 4]``; each distinct opponent runs once.
        Scripted opponents read the arena state, so ``arena`` is required for them."""
        out = torch.zeros(len(self._opponent_rows), 4, dtype=torch.long, device=self.device)
        # groups that share an opponent are batched into one forward pass
        for spec, groups in self._by_key.items():
            # positions of these groups' rows in the opponent rows
            pieces = []
            for g in groups:
                lo, hi = self._slices[g]
                pieces.append(torch.arange(lo, hi, device=self.device))
            idx = torch.cat(pieces)
            if spec.kind == "scripted":
                if arena is None:
                    raise ValueError("scripted opponents need the arena")
                out[idx] = self._bot_actions(spec.live_name, arena, starts_rows, idx)
                continue
            model = self._model(spec)
            group_states = []
            for g in groups:
                group_states.append(self._state(g, model))
            state = torch.cat(group_states)
            actions, _, _, new_state = model.act(obs_rows[idx], priv_rows[idx], state,
                                                 starts_rows[idx])
            out[idx] = actions
            # split the new state back into one piece per group
            sizes = []
            for g in groups:
                lo, hi = self._slices[g]
                sizes.append(hi - lo)
            for g, st in zip(groups, new_state.split(sizes)):
                self.opp_states[g] = st
        return out

    def rotate(self, k: int) -> torch.Tensor:
        """Resample ``k`` groups round-robin; return a ``[num_envs_total]`` mask of arenas
        whose opponent changed (the caller force-resets them)."""
        mask = torch.zeros(self.total, dtype=torch.bool, device=self.device)
        changed = False
        for _ in range(k):
            g = self._rot % self.n_groups
            self._rot += 1
            new = self.sampler.sample(self.pool, self.rng)
            if new != self.specs[g]:
                self.specs[g] = new
                self.opp_states.pop(g, None)
                mask[self.env_ids[self.group_of_env == g]] = True
                changed = True
        if changed:
            self._rebuild()
        return mask

    def record(self, done: torch.Tensor, winner: torch.Tensor) -> dict[str, float]:
        """Update pool win rates from finished episodes; return per-kind tallies
        (``<kind>_games``, ``_score``, ``_wins``, ``_draws``) from side 0's view."""
        d, w = done[self.env_ids], winner[self.env_ids]
        if not bool(d.any()):
            return {}
        score = torch.where(w == 0, 1.0, torch.where(w == 1, 0.0, 0.5))
        stats: dict[str, float] = defaultdict(float)
        for g in range(self.n_groups):
            sel = d & (self.group_of_env == g)
            if not bool(sel.any()):
                continue
            group_scores = score[sel]
            kind = self.specs[g].kind
            stats[f"{kind}_games"] += float(group_scores.numel())
            stats[f"{kind}_score"] += float(group_scores.sum())
            stats[f"{kind}_wins"] += float((group_scores == 1.0).sum())
            stats[f"{kind}_draws"] += float((group_scores == 0.5).sum())
            if kind == "snapshot":
                self.pool.update(self.specs[g].snapshot_id, group_scores)
        return dict(stats)
