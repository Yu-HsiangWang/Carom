"""System 0 dodge in NumPy for one arena: the web app's tick (``web/brawl_common.py``).

At one arena the batched torch shield (``env/system0.py``) spends its time dispatching small
operations, so this twin runs the same steps on the rehearsal's NumPy kernels
(``env/rehearsal_np.py``: float32, in the same order as the arena's torch physics) and reuses
the torch shield's ``choose`` and ``shift_plans``; it was checked to choose exactly what the
torch shield chooses.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Iterable

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.env.items import ItemConfig, ItemState
from carom.env.rehearsal import HORIZON_STEPS
from carom.env.rehearsal_items import item_tracks
from carom.env.rehearsal_np import (
    F32,
    Grid,
    TrackSet,
    _numpy,
    _push_out,
    first_hits,
    in_reach,
    trace_shells_np,
)
from carom.env.state import ArenaState
from carom.env.system0 import _REACH_SLACK, MANEUVERS, Maneuver, choose, shift_plans

_PI, _TWO_PI = F32(np.pi), F32(2 * np.pi)  # float32 constants of ``physics.wrap_angle``


def plan_moves_np(state: ArenaState, cfg: EnvConfig, env: int, src: np.ndarray, substeps: int,
                  plans: np.ndarray) -> np.ndarray:
    """Positions ``[substeps, n, 2]`` of tank ``src[i]`` of arena ``env`` following the
    two-phase plan ``plans[i]`` (``(drive1, turn1, n1, drive2, turn2)``), alone in the walls:
    ``rehearsal_np.tank_moves_np`` with the keys switching after ``n1`` control steps."""
    d1, t1, n1, d2, t2 = plans[:, 0], plans[:, 1], plans[:, 2], plans[:, 3], plans[:, 4]
    pos = _numpy(state.pos[env])[src].astype(F32)
    heading = _numpy(state.heading[env])[src].astype(F32)
    lin_vel = _numpy(state.lin_vel[env])[src].astype(F32)
    yaw_vel = _numpy(state.yaw_vel[env])[src].astype(F32)
    scale = _numpy(state.dyn_scale[env])[src].astype(F32)
    spd, yaw = scale[:, 0], scale[:, 1]
    grid, dt = Grid(_numpy(state.walls[env])), F32(cfg.dt)
    acc_v, acc_w = F32(cfg.lin_accel) * spd * dt, F32(cfg.yaw_accel) * yaw * dt
    out = np.zeros((substeps, len(src), 2), F32)
    for k in range(substeps):
        # 1. this step's keys and the speed and yaw rate they ask for (physics.apply_actions)
        first = (k // cfg.action_repeat) < n1
        drive, turn = np.where(first, d1, d2), np.where(first, t1, t2)
        target_v = np.where(drive == 2, F32(cfg.max_speed) * spd, F32(0.0))
        target_v = np.where(drive == 0, F32(-cfg.reverse_frac * cfg.max_speed) * spd, target_v)
        target_w = (1 - turn).astype(F32) * F32(cfg.max_yaw_rate) * yaw
        # 2. accelerate, move and turn (apply_actions, physics.integrate), then push out of the
        #    walls (``rehearsal_np.tank_moves_np`` does the same with constant keys)
        lin_vel = lin_vel + np.minimum(np.maximum(target_v - lin_vel, -acc_v), acc_v)
        yaw_vel = yaw_vel + np.minimum(np.maximum(target_w - yaw_vel, -acc_w), acc_w)
        prev = pos
        h64 = heading.astype(np.float64)
        unit = np.stack([np.cos(h64), np.sin(h64)], axis=-1).astype(F32)
        pos = pos + unit * (lin_vel * dt)[:, None]
        heading = np.remainder(heading + yaw_vel * dt + _PI, _TWO_PI) - _PI
        before = pos
        pos = _push_out(pos, prev, grid, cfg.tank_radius)
        if not np.array_equal(before, pos):  # the arena's second collision pass
            pos = _push_out(pos, prev, grid, cfg.tank_radius)
        out[k] = pos
    return out


class DodgeShieldNp:
    """``DodgeShield`` for one arena on the CPU. ``shield(state, actions, tanks)`` returns the
    actions ``[1, K, 4]`` with the listed tanks' (drive, turn) swapped where needed and the
    tanks that changed; ``plans`` maps each planned tank to its kept plan."""

    def __init__(self, cfg: EnvConfig, icfg: ItemConfig | None = None,
                 maneuvers: tuple[Maneuver, ...] = MANEUVERS, steps: int = HORIZON_STEPS,
                 slack: float = _REACH_SLACK) -> None:
        self.cfg, self.icfg = cfg, icfg or ItemConfig()
        self.lib = np.array(maneuvers, dtype=np.int64)
        self.steps, self.slack = steps, slack
        self.plans: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        """Forget every kept plan (a new match)."""
        self.plans = {}

    def __call__(self, state: ArenaState, actions: torch.Tensor, tanks: Iterable[int],
                 items: ItemState | None = None, env: int = 0
                 ) -> tuple[torch.Tensor, list[int]]:
        """Shield the listed living ``tanks`` of arena ``env`` for one control step; ``actions``
        is long ``[1, K, 4]`` and is not modified. Returns the new actions and the tanks whose
        keys changed."""
        cfg, sub = self.cfg, self.steps * self.cfg.action_repeat
        alive = []
        for tank in tanks:
            if int(state.hp[env, tank]) > 0:
                alive.append(tank)
        # 1. the hazards, and the tanks some hazard can reach (the others drop their plans)
        tracks = trace_shells_np(state, cfg, env, sub)
        if items is not None and cfg.items:
            hazards = item_tracks(items, self.icfg, cfg, env, sub, _numpy(state.walls[env]))
            tracks = TrackSet.concat([tracks, hazards])
        cand = in_reach(tracks, state, cfg, env, alive, self.slack) if tracks.live.any() else []
        plans_in_reach = {}
        for tank, plan in self.plans.items():
            if tank in cand:
                plans_in_reach[tank] = plan
        self.plans = plans_in_reach
        if not cand:
            return actions, []
        # 2. a tank whose own keys are safe held as they are keeps them, with no full rollout
        cand = self._keep_safe_holds(state, actions, tracks, env, cand, sub)
        if not cand:
            return actions, []
        # 3. the rest roll out the library plus their kept plan, as in DodgeShield.__call__
        net = actions[0, cand, :2].numpy().astype(np.int64)  # [C, 2]
        hold = np.concatenate([net, np.zeros((len(cand), 1), np.int64), net], axis=1)
        kept_list = []
        for i, tank in enumerate(cand):  # the kept plan, or holding the controller's keys
            kept_list.append(self.plans.get(tank, hold[i]))
        kept = np.stack(kept_list)
        plans = np.concatenate([np.broadcast_to(self.lib, (len(cand), *self.lib.shape)),
                                kept[:, None]], axis=1)  # [C, P, 5]
        p_ = plans.shape[1]
        src = np.repeat(np.asarray(cand, dtype=np.int64), p_)
        paths = plan_moves_np(state, cfg, env, src, sub, plans.reshape(-1, 5))
        first = first_hits(tracks, paths, src).reshape(len(cand), p_)
        # 4. choose the keys and keep the chosen plans with the torch shield's own functions
        plans_t = torch.from_numpy(np.ascontiguousarray(plans))
        keys, pick = choose(torch.from_numpy(first), plans_t, torch.from_numpy(net),
                            cfg.action_repeat)
        chosen = shift_plans(plans_t[torch.arange(len(cand)), pick]).numpy()
        out, changed = actions.clone(), []
        for i, tank in enumerate(cand):
            out[0, tank, :2] = keys[i].to(actions.dtype)
            self.plans[tank] = chosen[i]
            if keys[i].tolist() != net[i].tolist():
                changed.append(tank)
        return out, changed

    def _keep_safe_holds(self, state: ArenaState, actions: torch.Tensor, tracks: TrackSet,
                         env: int, cand: list[int], sub: int) -> list[int]:
        """Tanks in ``cand`` that no hazard hits while they hold their own keys keep those keys
        as their plan, with no full rollout: of the plans that start with those keys the
        constant one comes first in MANEUVERS, so ``choose`` would pick it.

        Args:
            state, env: Arena state and the arena.
            actions: Long ``[1, K, 4]`` from the controller.
            tracks: The hazards over the look-ahead.
            cand: The tanks some hazard can reach.
            sub: Look-ahead in physics steps.

        Returns:
            The other tanks of ``cand``, in order.
        """
        cfg = self.cfg
        own = actions[0, cand, :2].numpy().astype(np.int64)
        hold = np.concatenate([own, np.zeros((len(cand), 1), np.int64), own], axis=1)
        safe = first_hits(tracks, plan_moves_np(state, cfg, env, np.asarray(cand), sub, hold),
                          np.asarray(cand)) < 0
        for row in np.flatnonzero(safe).tolist():
            self.plans[cand[row]] = hold[row]
        unsafe = []
        for tank, ok in zip(cand, safe.tolist()):
            if not ok:
                unsafe.append(tank)
        return unsafe
