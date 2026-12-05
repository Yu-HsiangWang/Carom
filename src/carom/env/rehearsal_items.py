"""Power-up hazards for the dodge rehearsal (Arena v2), as rehearsal tracks.

Stepped like ``item_weapons.step_weapons`` moves them, with no tank in the way:
- armed mines: a tank whose centre comes within ``mine_trigger`` of one sets it off and is
  inside the blast, so a mine is a still track with that hit radius, live once armed;
- fragments in flight: straight, gone at a wall or after ``fragment_life``, hit anyone;
- fragmentation shells until they burst: bounce like shells, never hit their owner.
Not rehearsed: the fragments of a burst still to come (their directions are random),
homing missiles (they steer toward whoever is nearest) and laser beams (instant).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.env.items import ItemConfig, ItemState
from carom.env.rehearsal_np import F32, Grid, TrackSet


def _np(t: torch.Tensor) -> np.ndarray:
    """A tensor as a NumPy array on the CPU."""
    return t.detach().cpu().numpy()


def _tracks(start: np.ndarray, end: np.ndarray, live: np.ndarray, own_ok: bool,
            owner: np.ndarray, radius: float) -> TrackSet:
    """A ``TrackSet`` whose tracks share one hit radius and may (``own_ok``) hit their owner."""
    return TrackSet(start, end, live, np.full(live.shape, own_ok), owner.astype(np.int64),
                    np.full(owner.shape, radius, dtype=F32))


def mine_tracks(it: ItemState, icfg: ItemConfig, cfg: EnvConfig, env: int,
                substeps: int) -> TrackSet:
    """Mines of arena ``env``: still, live from the step they are armed until they expire."""
    owner, slot = np.nonzero(_np(it.mine_on[env]))
    pos = _np(it.mine_pos[env])[owner, slot]
    age0 = _np(it.mine_age[env])[owner, slot]
    dt = F32(cfg.dt)
    ages = age0[None] + np.arange(1, substeps + 1, dtype=F32)[:, None] * dt  # after each step
    live = (ages >= F32(icfg.mine_arm)) & (ages - dt <= F32(icfg.mine_life))
    at = np.broadcast_to(pos, (substeps, *pos.shape)).astype(F32)
    return _tracks(at, at, live, True, owner, icfg.mine_trigger)


def fragment_tracks(it: ItemState, icfg: ItemConfig, cfg: EnvConfig, env: int, substeps: int,
                    grid: Grid) -> TrackSet:
    """Fragments in flight: straight lines that end at a wall or with their life."""
    owner, slot = np.nonzero(_np(it.bits_on[env]))
    pos = _np(it.bits_pos[env])[owner, slot]
    vel = _np(it.bits_vel[env])[owner, slot]
    age = _np(it.bits_age[env])[owner, slot]
    dt, j = F32(cfg.dt), len(owner)
    start, end = np.zeros((substeps, j, 2), F32), np.zeros((substeps, j, 2), F32)
    live = np.zeros((substeps, j), bool)
    active = np.ones(j, bool)
    for k in range(substeps):
        # a fragment whose next point is in a wall stops where it is and is gone after the step
        new = pos + vel * dt
        wall = grid.at(new[:, 0], new[:, 1])
        start[k], end[k], live[k] = pos, np.where(wall[:, None], pos, new), active
        age = age + dt * active.astype(F32)
        active = active & ~wall & (age <= F32(icfg.fragment_life))
        pos = np.where(wall[:, None], pos, new)
    return _tracks(start, end, live, True, owner, cfg.tank_radius)


def frag_shell_tracks(it: ItemState, icfg: ItemConfig, cfg: EnvConfig, env: int,
                      substeps: int, grid: Grid) -> TrackSet:
    """Fragmentation shells until their fuse burns out (shell-style wall bounces)."""
    (owner,) = np.nonzero(_np(it.frag_on[env]))
    pos, vel = _np(it.frag_pos[env])[owner], _np(it.frag_vel[env])[owner]
    age = _np(it.frag_age[env])[owner]
    dt, j = F32(cfg.dt), len(owner)
    start, end = np.zeros((substeps, j, 2), F32), np.zeros((substeps, j, 2), F32)
    live = np.zeros((substeps, j), bool)
    active = np.ones(j, bool)
    for k in range(substeps):
        age = age + dt * active.astype(F32)
        # shell bounce: reverse the velocity along the axis whose one-axis move enters the wall
        # (both at a corner, where neither does); a bouncing shell stays put this step
        new = pos + vel * dt
        in_wall = grid.at(new[:, 0], new[:, 1])
        wx, wy = grid.at(new[:, 0], pos[:, 1]), grid.at(pos[:, 0], new[:, 1])
        corner = ~wx & ~wy
        flip = np.stack([in_wall & (wx | corner), in_wall & (wy | corner)], axis=-1)
        moved = np.where(in_wall[:, None], pos, new)
        start[k], end[k], live[k] = pos, moved, active
        vel = vel * (F32(1.0) - F32(2.0) * flip.astype(F32))
        pos = moved
        active = active & (age < F32(icfg.frag_fuse))  # it bursts at the end of that step
    return _tracks(start, end, live, False, owner, cfg.tank_radius)


def item_tracks(it: ItemState, icfg: ItemConfig, cfg: EnvConfig, env: int, substeps: int,
                walls: np.ndarray) -> TrackSet:
    """Every rehearsable power-up hazard of arena ``env``."""
    grid = Grid(walls)
    return TrackSet.concat([mine_tracks(it, icfg, cfg, env, substeps),
                            fragment_tracks(it, icfg, cfg, env, substeps, grid),
                            frag_shell_tracks(it, icfg, cfg, env, substeps, grid)])
