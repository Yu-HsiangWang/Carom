"""NumPy kernels of the dodge rehearsal (``env/rehearsal.py``).

The rehearsal rolls 9 moves x every tank under fire for 44 physics steps; in torch each of the
~120 small operations per step costs a few microseconds of dispatch, which made the rehearsal
the largest part of a showcase tick. These kernels are the same float32 arithmetic in NumPy,
in the same order as ``physics.apply_actions``, ``integrate``, ``_push_out_of_walls`` and the
shell step; they were checked against the torch versions that call the arena's own
functions.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.env.state import ArenaState

F32 = np.float32
# the 3 x 3 cells around a tank, as (dx, dy) offsets [9, 2]
_OFFSETS = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0),
                     (1, 1)], dtype=F32)
_OFF_X, _OFF_Y = _OFFSETS[:, 0].astype(np.int64), _OFFSETS[:, 1].astype(np.int64)  # as ints
_PI, _TWO_PI = F32(np.pi), F32(2 * np.pi)  # float32 constants of ``physics.wrap_angle``


class Grid:
    """One map's walls for fast lookups: ``cell_is_wall`` semantics (outside = wall) through
    a flat copy padded with a ring of wall cells, so no separate bounds test is needed."""

    def __init__(self, walls: np.ndarray) -> None:
        self.g = walls.shape[0]
        self.flat = np.pad(walls.astype(bool), 1, constant_values=True).ravel()

    def cells(self, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        """Whether integer cells ``(ix, iy)`` are walls."""
        hi = self.g + 1
        return self.flat[np.minimum(np.maximum(ix + 1, 0), hi) * (hi + 1)
                         + np.minimum(np.maximum(iy + 1, 0), hi)]

    def at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether points ``(x, y)`` (metres) are in wall cells."""
        return self.cells(np.floor(x).astype(np.int64), np.floor(y).astype(np.int64))


@dataclass(frozen=True)
class TrackSet:
    """Things in flight stepped through the walls with no tank in the way (H physics steps,
    J tracks): where each step's segment starts and ends, and who may be hit."""

    start: np.ndarray  # f32 [H, J, 2]
    end: np.ndarray  # f32 [H, J, 2]: the segment the arena tests hits on
    live: np.ndarray  # bool [H, J]
    bounced: np.ndarray  # bool [H, J]: may hit its owner (a shell after a bounce)
    owner: np.ndarray  # i64 [J]
    radius: np.ndarray  # f32 [J]: a tank centre this close to the segment is hit

    @classmethod
    def concat(cls, parts: "list[TrackSet]") -> "TrackSet":
        """All tracks of ``parts`` in one set (same number of steps): each field joined along
        the track axis J (axis 1 of the [H, J] arrays, axis 0 of the [J] ones)."""
        starts: list[np.ndarray] = []
        ends: list[np.ndarray] = []
        lives: list[np.ndarray] = []
        bounced: list[np.ndarray] = []
        owners: list[np.ndarray] = []
        radii: list[np.ndarray] = []
        for part in parts:
            starts.append(part.start)
            ends.append(part.end)
            lives.append(part.live)
            bounced.append(part.bounced)
            owners.append(part.owner)
            radii.append(part.radius)
        return cls(np.concatenate(starts, axis=1), np.concatenate(ends, axis=1),
                   np.concatenate(lives, axis=1), np.concatenate(bounced, axis=1),
                   np.concatenate(owners, axis=0), np.concatenate(radii, axis=0))


def _numpy(t: torch.Tensor) -> np.ndarray:
    """A tensor as a NumPy array on the CPU."""
    return t.detach().cpu().numpy()


def trace_shells_np(state: ArenaState, cfg: EnvConfig, env: int, substeps: int) -> TrackSet:
    """``rehearsal.trace_shells`` in NumPy: every shell of arena ``env`` for ``substeps``
    physics steps with the arena's wall rule."""
    owner, slot = np.nonzero(_numpy(state.shell_active[env]))
    pos = _numpy(state.shell_pos[env])[owner, slot]
    vel = _numpy(state.shell_vel[env])[owner, slot]
    bounces = _numpy(state.shell_bounces[env])[owner, slot]
    age = _numpy(state.shell_age[env])[owner, slot]
    grid, dt = Grid(_numpy(state.walls[env])), F32(cfg.dt)
    active = np.ones(len(owner), dtype=bool)
    h, j = substeps, len(owner)
    start, step_vel = np.zeros((h, j, 2), F32), np.zeros((h, j, 2), F32)
    live, bounced = np.zeros((h, j), bool), np.zeros((h, j), bool)
    for k in range(h):
        # 1. record the step's start, velocity, and whether the shell may hit its owner
        start[k], step_vel[k], live[k], bounced[k] = pos, vel, active, bounces >= 1
        # 2. bounce: reverse the velocity along the axis whose one-axis move enters a wall
        #    (both at a corner, where neither does); a bouncing shell stays put this step
        new = pos + vel * dt
        in_wall = grid.at(new[:, 0], new[:, 1]) & active
        wx = grid.at(new[:, 0], pos[:, 1])
        wy = grid.at(pos[:, 0], new[:, 1])
        corner = ~wx & ~wy
        flip = np.stack([in_wall & (wx | corner), in_wall & (wy | corner)], axis=-1)
        vel = vel * (F32(1.0) - F32(2.0) * flip.astype(F32))
        bounces = bounces + in_wall
        pos = np.where((in_wall | ~active)[:, None], pos, new)
        # 3. a shell is gone after too many bounces or at the end of its lifetime
        age = age + dt * active.astype(F32)
        active = active & (bounces <= cfg.shell_max_bounces) & (age <= F32(cfg.shell_lifetime))
    return TrackSet(start, start + step_vel * dt, live, bounced, owner.astype(np.int64),
                    np.full(j, cfg.tank_radius, dtype=F32))


def _push_out(pos: np.ndarray, prev: np.ndarray, grid: Grid, r: float) -> np.ndarray:
    """``physics._push_out_of_walls`` for tanks ``pos [n, 2]`` on one map: up to three passes,
    each pushing every tank (radius ``r``) out of the wall cell it overlaps most."""
    rows = np.arange(len(pos))
    for _ in range(3):
        # 1. the 3 x 3 cells around each tank, and which of them are walls
        base = np.floor(pos)
        cells = base[:, None, :] + _OFFSETS  # [n, 9, 2]
        ib = base.astype(np.int64)
        is_wall = grid.cells(ib[:, 0:1] + _OFF_X, ib[:, 1:2] + _OFF_Y)
        # 2. overlap depth ``pen`` with each wall cell: r minus the distance from the tank's
        #    centre to the cell's nearest point ``q`` (-1 for open cells)
        q = np.maximum(cells, np.minimum(pos[:, None, :], cells + F32(1.0)))
        d = pos[:, None, :] - q
        dist = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])
        pen = np.where(is_wall, F32(r) - dist, F32(-1.0))
        k = pen.argmax(-1)
        pen_max = pen[rows, k]
        inside = pen_max > 0
        if not inside.any():
            return pos
        # 3. push straight out of the deepest overlap; a centre inside the wall goes back to
        #    where it was before the step
        d_sel, dist_sel = d[rows, k], dist[rows, k]
        push = (d_sel / np.maximum(dist_sel, F32(1e-6))[:, None]
                * np.maximum(pen_max, F32(0.0))[:, None])
        new = np.where(inside[:, None], pos + push, pos)
        pos = np.where((inside & (dist_sel <= F32(1e-6)))[:, None], prev, new)
    return pos


def tank_moves_np(state: ArenaState, cfg: EnvConfig, env: int, tanks: list[int], substeps: int,
                  moves: np.ndarray | None = None) -> np.ndarray:
    """``rehearsal.tank_moves`` in NumPy: positions ``[substeps, 9 * len(tanks), 2]`` of each
    tank holding each (drive, turn) of ``moves`` (default ``rehearsal.MOVES``), tank-major."""
    if moves is None:  # rehearsal.MOVES
        moves = np.array([(2, 0), (2, 1), (2, 2), (1, 0), (1, 1), (1, 2), (0, 0), (0, 1), (0, 2)],
                         dtype=np.int64)
    src = np.repeat(np.asarray(tanks, dtype=np.int64), len(moves))
    drive, turn = np.tile(moves[:, 0], len(tanks)), np.tile(moves[:, 1], len(tanks))
    pos = _numpy(state.pos[env])[src].astype(F32)
    heading = _numpy(state.heading[env])[src].astype(F32)
    lin_vel = _numpy(state.lin_vel[env])[src].astype(F32)
    yaw_vel = _numpy(state.yaw_vel[env])[src].astype(F32)
    scale = _numpy(state.dyn_scale[env])[src].astype(F32)
    spd, yaw = scale[:, 0], scale[:, 1]
    grid, dt = Grid(_numpy(state.walls[env])), F32(cfg.dt)
    target_v = np.where(drive == 2, F32(cfg.max_speed) * spd, F32(0.0))
    target_v = np.where(drive == 0, F32(-cfg.reverse_frac * cfg.max_speed) * spd, target_v)
    target_w = (1 - turn).astype(F32) * F32(cfg.max_yaw_rate) * yaw
    acc_v = F32(cfg.lin_accel) * spd * dt
    acc_w = F32(cfg.yaw_accel) * yaw * dt
    out = np.zeros((substeps, len(src), 2), F32)
    for k in range(substeps):
        # 1. accelerate toward the target speeds (physics.apply_actions)
        lin_vel = lin_vel + np.minimum(np.maximum(target_v - lin_vel, -acc_v), acc_v)
        yaw_vel = yaw_vel + np.minimum(np.maximum(target_w - yaw_vel, -acc_w), acc_w)
        # 2. drive along the current heading, then turn (physics.integrate)
        prev = pos
        h64 = heading.astype(np.float64)
        unit = np.stack([np.cos(h64), np.sin(h64)], axis=-1).astype(F32)
        pos = pos + unit * (lin_vel * dt)[:, None]
        heading = np.remainder(heading + yaw_vel * dt + _PI, _TWO_PI) - _PI
        # 3. push out of the walls; a second pass only when the first one moved a tank
        before = pos
        pos = _push_out(pos, prev, grid, cfg.tank_radius)
        if not np.array_equal(before, pos):  # the arena's second collision pass
            pos = _push_out(pos, prev, grid, cfg.tank_radius)
        out[k] = pos
    return out


def first_hits(tracks: TrackSet, paths: np.ndarray, who: np.ndarray) -> np.ndarray:
    """First physics step at which each rolled-out move ``paths [H, n, 2]`` (tank ``who [n]``)
    is hit by a track, -1 when never (``physics._segment_hits`` on every step)."""
    if tracks.owner.size == 0:
        return np.full(paths.shape[1], -1)
    start, seg = tracks.start[:, None], (tracks.end - tracks.start)[:, None]  # [H, 1, J, 2]
    centre = paths[:, :, None, :]  # [H, n, 1, 2]
    u = ((centre - start) * seg).sum(-1) / np.maximum((seg * seg).sum(-1), F32(1e-9))
    u = np.clip(u, F32(0.0), F32(1.0))
    gap = centre - (start + u[..., None] * seg)  # [H, n, J, 2]
    hit = np.sqrt(gap[..., 0] * gap[..., 0] + gap[..., 1] * gap[..., 1]) < tracks.radius
    allowed = (tracks.owner[None, None, :] != who[None, :, None]) | tracks.bounced[:, None]
    hit = (hit & allowed & tracks.live[:, None]).any(-1)  # [H, n]
    return np.where(hit.any(0), hit.argmax(0), -1)


def in_reach(tracks: TrackSet, state: ArenaState, cfg: EnvConfig, env: int, tanks: list[int],
             slack: float) -> list[int]:
    """Tanks that some track able to hit them passes within driving range of, in time."""
    if tracks.owner.size == 0 or not tanks:
        return []
    idx = np.asarray(tanks, dtype=np.int64)
    speed = np.maximum(np.abs(_numpy(state.lin_vel[env])[idx]),
                       F32(cfg.max_speed) * _numpy(state.dyn_scale[env])[idx, 0])
    t = np.arange(1, tracks.start.shape[0] + 1, dtype=F32) * F32(cfg.dt)
    reach = (speed[:, None, None] * t[None, :, None] + tracks.radius[None, None, :]
             + F32(slack))  # [T, H, J]
    centre = _numpy(state.pos[env])[idx][:, None, None, :]  # [T, 1, 1, 2]
    seg = tracks.end - tracks.start
    u = ((centre - tracks.start) * seg).sum(-1) / np.maximum((seg * seg).sum(-1), F32(1e-9))
    gap = centre - (tracks.start + np.clip(u, F32(0.0), F32(1.0))[..., None] * seg)
    dist = np.sqrt((gap * gap).sum(-1))  # [T, H, J]
    allowed = (tracks.owner[None, None] != idx[:, None, None]) | tracks.bounced[None]
    near = (dist < reach) & allowed & tracks.live[None]
    threatened = []
    for tank, hit in zip(tanks, near.reshape(len(tanks), -1).any(-1)):
        if hit:
            threatened.append(tank)
    return threatened
