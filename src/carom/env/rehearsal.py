"""Dodge rehearsal: the nine constant (drive, turn) moves a tank could hold for the next 1.47 s,
rolled out with the arena's own physics against the shells already in the air.

The LLM-written programs of the reference video rehearse like this before every key press; the
web app draws the rehearsal for every tank under fire and the dodge reflex (``env/reflex.py``)
acts on it. Only the rehearsing tank and the shells move (other tanks are left out and nobody
fires again), so a move marked hit is one the arena would punish if the rest of the world held
still. ``rehearse`` runs the NumPy kernels of ``env/rehearsal_np.py``; ``rehearse_torch`` calls
the arena's own torch functions and is the reference the tests check it against.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.env.items import ItemConfig, ItemState
from carom.env.physics import (
    _push_out_of_walls,
    _segment_hits,
    apply_actions,
    cell_is_wall,
    integrate,
)
from carom.env.rehearsal_items import item_tracks
from carom.env.rehearsal_np import (
    TrackSet,
    first_hits,
    in_reach,
    tank_moves_np,
    trace_shells_np,
)
from carom.env.state import ArenaState

__all__ = ["HORIZON_STEPS", "MOVES", "MovePlan", "Rehearsal", "ShellTrace", "rehearse",
           "rehearse_torch", "tank_moves", "tank_moves_np", "trace_shells", "trace_shells_np"]

# (drive, turn) with drive {0 back, 1 none, 2 forward} and turn {0 left, 1 none, 2 right}:
# forward, then no drive, then back, each with left, no turn and right
MOVES: tuple[tuple[int, int], ...] = ((2, 0), (2, 1), (2, 2), (1, 0), (1, 1), (1, 2),
                                      (0, 0), (0, 1), (0, 2))
HORIZON_STEPS = 22  # control steps (1.47 s at 15 per second), the dodge test's drill length
_REACH_SLACK = 0.5  # metres a tank may gain beyond top speed (wall push-out, rounding)
# the tank fields copied into the one-tank arenas of ``tank_moves``
_TANK_FIELDS = ("pos", "prev_pos", "heading", "turret_rel", "lin_vel", "yaw_vel", "hp",
                "reload", "dyn_scale")


@dataclass(frozen=True)
class ShellTrace:
    """Shells in flight stepped through the walls with no tank in the way (H physics steps,
    J shells)."""

    start: torch.Tensor  # f32 [H, J, 2]: position at the start of each physics step
    vel: torch.Tensor  # f32 [H, J, 2]: velocity during that step
    live: torch.Tensor  # bool [H, J]: in flight at the start of the step
    bounced: torch.Tensor  # bool [H, J]: hit a wall before the step (so it may hit its owner)
    owner: torch.Tensor  # i64 [J]: tank that fired it
    slot: torch.Tensor  # i64 [J]: its shell slot

    def segment_end(self, dt: float) -> torch.Tensor:
        """Where each step's segment ends before any wall bounce ``[H, J, 2]`` (the arena
        tests tank hits against this segment)."""
        return self.start + self.vel * dt


@dataclass(frozen=True)
class MovePlan:
    """One move held for the whole horizon: where the tank goes, and whether a shell hits it."""

    drive: int
    turn: int
    path: tuple[tuple[float, float], ...]  # start, one point per control step, ends at a hit
    hit_step: int | None  # control step (1-based) of the first hit; None when the move is safe


@dataclass(frozen=True)
class Rehearsal:
    """The nine moves of one tank under fire (at least one of them is hit)."""

    tank: int
    moves: tuple[MovePlan, ...]

    @property
    def safe(self) -> int:
        """How many of the nine moves no shell hits."""
        count = 0
        for m in self.moves:
            if m.hit_step is None:
                count += 1
        return count

    def to_json(self) -> dict[str, Any]:
        """Compact payload for the web client (centimetre precision)."""
        moves = []
        for m in self.moves:
            path = []
            for x, y in m.path:
                path.append([round(x, 2), round(y, 2)])
            moves.append({"keys": [m.drive, m.turn], "hit": m.hit_step, "path": path})
        return {"tank": self.tank, "safe": self.safe, "moves": moves}


@torch.no_grad()
def trace_shells(state: ArenaState, cfg: EnvConfig, env: int, substeps: int) -> ShellTrace:
    """Step every shell of arena ``env`` for ``substeps`` physics steps with the arena's wall
    rule (``physics.step_shells`` without the tank hits)."""
    owner, slot = state.shell_active[env].nonzero(as_tuple=True)
    pos = state.shell_pos[env, owner, slot]
    vel = state.shell_vel[env, owner, slot]
    bounces = state.shell_bounces[env, owner, slot]
    age = state.shell_age[env, owner, slot]
    active = torch.ones(len(owner), dtype=torch.bool, device=pos.device)
    walls, dt = state.walls[env: env + 1], cfg.dt
    starts, vels, lives, bounced = [], [], [], []
    for _ in range(substeps):
        # 1. record the step's start, velocity, and whether the shell may hit its owner
        starts.append(pos)
        vels.append(vel)
        lives.append(active)
        bounced.append(bounces >= 1)
        # 2. wall test, one lookup for the arena's three probes: the new point, the x-only move
        #    and the y-only move
        new = pos + vel * dt
        probe = cell_is_wall(walls, torch.cat([new[:, 0], new[:, 0], pos[:, 0]])[None],
                             torch.cat([new[:, 1], pos[:, 1], new[:, 1]])[None])[0]
        in_wall, wx, wy = probe.view(3, -1).unbind(0)
        in_wall = in_wall & active
        # 3. bounce: reverse the velocity along the axis whose move enters the wall (both at a
        #    corner, where neither one-axis move does); a bouncing shell stays put this step
        corner = ~wx & ~wy
        flip_x = in_wall & (wx | corner)
        flip_y = in_wall & (wy | corner)
        vel = vel * torch.stack([1.0 - 2.0 * flip_x.float(), 1.0 - 2.0 * flip_y.float()], dim=-1)
        bounces = bounces + in_wall.long()
        pos = torch.where((in_wall | ~active).unsqueeze(-1), pos, new)
        # 4. a shell is gone after too many bounces or at the end of its lifetime
        age = age + dt * active.float()
        active = active & (bounces <= cfg.shell_max_bounces) & (age <= cfg.shell_lifetime)
    return ShellTrace(torch.stack(starts), torch.stack(vels), torch.stack(lives),
                      torch.stack(bounced), owner, slot)


@torch.no_grad()
def tank_moves(state: ArenaState, cfg: EnvConfig, env: int, tanks: Sequence[int],
               substeps: int) -> torch.Tensor:
    """Positions ``[substeps, 9 * len(tanks), 2]`` after each physics step of each tank in
    ``tanks`` holding each of ``MOVES`` (tank-major), alone in arena ``env``'s walls."""
    num_tanks, dev = len(tanks), state.pos.device
    num_rows = len(MOVES) * num_tanks
    # 1. one single-tank arena per (tank, move) row, holding a copy of that tank
    sim = ArenaState.allocate(num_rows, cfg, dev, n_tanks=1)
    sim.walls.copy_(state.walls[env].expand(num_rows, -1, -1))
    src = torch.tensor(list(tanks), device=dev).repeat_interleave(len(MOVES))
    for name in _TANK_FIELDS:
        getattr(sim, name)[:, 0] = getattr(state, name)[env, src]
    # 2. each row holds its move's (drive, turn), turret still (key 1), and never fires
    acts = torch.ones(num_rows, 1, 4, dtype=torch.long, device=dev)
    acts[:, 0, :2] = torch.tensor(MOVES, device=dev).repeat(num_tanks, 1)
    acts[:, 0, 3] = 0
    out = []
    for _ in range(substeps):
        # 3. one physics step with the arena's own functions: accelerate, move, push out
        apply_actions(sim, acts, cfg, cfg.dt, allow_fire=False)
        integrate(sim, cfg, cfg.dt)
        # The arena resolves collisions twice per physics step; when the first pass moved no
        # tank, the second one would not either, so it is skipped (same result, less time).
        before = sim.pos.clone()
        _push_out_of_walls(sim, cfg)
        if not torch.equal(before, sim.pos):
            _push_out_of_walls(sim, cfg)
        out.append(sim.pos[:, 0].clone())
    return torch.stack(out)


def _in_reach(trace: ShellTrace, end: torch.Tensor, state: ArenaState, cfg: EnvConfig,
              env: int, tanks: list[int]) -> list[int]:
    """Tanks that some shell able to hit them passes within driving range of, in time."""
    idx = torch.tensor(tanks, device=end.device)
    # 1. how far each tank could drive by the end of each step (top speed, or faster if it is)
    speed = torch.maximum(state.lin_vel[env, idx].abs(),
                          cfg.max_speed * state.dyn_scale[env, idx, 0])  # [T]
    t = torch.arange(1, end.shape[0] + 1, device=end.device) * cfg.dt  # end of each step
    reach = speed[:, None] * t[None] + cfg.tank_radius + _REACH_SLACK  # [T, H]
    # 2. distance from each tank's centre to each shell's segment in each step
    start, seg = trace.start[None], end[None] - trace.start[None]  # [1, H, J, 2]
    centre = state.pos[env, idx][:, None, None]  # [T, 1, 1, 2]
    u = (((centre - start) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
    dist = (centre - (start + u.unsqueeze(-1) * seg)).norm(dim=-1)  # [T, H, J]
    # 3. a shell may hit any tank but its owner, and its owner too once it has bounced
    allowed = (trace.owner[None, None] != idx[:, None, None]) | trace.bounced[None]
    near = (dist < reach[..., None]) & allowed & trace.live[None]  # [T, H, J]
    threatened = []
    for tank, hit in zip(tanks, near.flatten(1).any(-1).tolist()):
        if hit:
            threatened.append(tank)
    return threatened


def _move_plan(move: tuple[int, int], row: int, hit: int, origin: tuple[float, float],
               ctrl: list[Any], at_hit: Any, steps: int, rep: int) -> MovePlan:
    """The rehearsed path of one move, cut where the move is first hit.

    Args:
        move: The (drive, turn) the tank holds.
        row: The move's row in ``ctrl`` and ``at_hit``.
        hit: Its first-hit physics step, -1 when never hit.
        origin: The tank's position before the move.
        ctrl, at_hit, steps, rep: As in ``_rehearsals``.

    Returns:
        The move's ``MovePlan``.
    """
    drive, turn = move
    # 1. the path: the start, then the position after each control step before the hit
    done = steps if hit < 0 else hit // rep  # control steps completed before the hit
    path = [origin]
    for positions in ctrl[:done]:  # every row's position after one control step
        path.append((round(positions[row][0], 3), round(positions[row][1], 3)))
    # 2. a hit move's path ends where the tank is hit
    hit_step: int | None = None
    if hit >= 0:
        hit_x, hit_y = at_hit(hit, row)
        path.append((round(float(hit_x), 3), round(float(hit_y), 3)))
        hit_step = hit // rep + 1
    return MovePlan(drive, turn, tuple(path), hit_step)


def _rehearsals(state: ArenaState, env: int, tanks: list[int], first: list[int],
                ctrl: list[Any], at_hit: Any, steps: int, rep: int) -> list[Rehearsal]:
    """One ``Rehearsal`` per tank in ``tanks`` with at least one move hit.

    Args:
        state, env: Arena state and the arena.
        tanks: The rehearsed tanks; row 9 * i + j is tank ``tanks[i]`` holding ``MOVES[j]``.
        first: First-hit physics step of each row, -1 when never hit.
        ctrl: Positions after each control step, ``ctrl[step][row] -> (x, y)``.
        at_hit: ``at_hit(h, row) -> (x, y)``, the position at physics step h.
        steps: Look-ahead in control steps.
        rep: Physics steps per control step.
    """
    out: list[Rehearsal] = []
    for k, tank in enumerate(tanks):
        x0, y0 = state.pos[env, tank].tolist()
        origin = (round(x0, 3), round(y0, 3))
        plans = []
        for j in range(len(MOVES)):
            row = k * len(MOVES) + j
            plans.append(_move_plan(MOVES[j], row, first[row], origin, ctrl, at_hit, steps, rep))
        # keep the tank only when some move is hit (fewer than nine are safe)
        rehearsal = Rehearsal(tank, tuple(plans))
        if rehearsal.safe < len(MOVES):
            out.append(rehearsal)
    return out


def _alive(state: ArenaState, tanks: Sequence[int], env: int) -> list[int]:
    """The tanks in ``tanks`` with hit points left."""
    alive = []
    for tank in tanks:
        if int(state.hp[env, tank]) > 0:
            alive.append(tank)
    return alive


def rehearse(state: ArenaState, cfg: EnvConfig, tanks: Sequence[int], env: int = 0,
             steps: int = HORIZON_STEPS, items: ItemState | None = None,
             icfg: ItemConfig | None = None) -> list[Rehearsal]:
    """Rehearse the nine moves of each living tank in ``tanks`` of arena ``env``.

    Args:
        state, cfg: Arena state and configuration.
        tanks, env: The tanks to rehearse and their arena.
        steps: Look-ahead in control steps.
        items, icfg: Arena v2 power-ups; with ``items``, armed mines, fragments and
            fragmentation shells count as hits too (``env/rehearsal_items.py``).

    Returns:
        A ``Rehearsal`` for each tank with at least one move hit within ``steps`` control
        steps, in the order of ``tanks``.
    """
    alive = _alive(state, tanks, env)
    if not alive:
        return []
    rep = cfg.action_repeat
    # 1. step the hazards once: their flight does not depend on the tank's move, so every move
    #    of every tank is checked against this one trace
    tracks = trace_shells_np(state, cfg, env, steps * rep)
    if items is not None:
        hazards = item_tracks(items, icfg or ItemConfig(), cfg, env, steps * rep,
                              state.walls[env].cpu().numpy())
        tracks = TrackSet.concat([tracks, hazards])
    if not tracks.live.any():
        return []
    # 2. skip the tanks no hazard can reach in time, before simulating any tank
    threatened = in_reach(tracks, state, cfg, env, alive, _REACH_SLACK)
    if not threatened:
        return []
    # 3. roll out the nine moves of each remaining tank and find each move's first hit
    paths = tank_moves_np(state, cfg, env, threatened, steps * rep, np.array(MOVES))  # [H, n, 2]
    who = np.repeat(np.asarray(threatened, dtype=np.int64), len(MOVES))  # each row's tank
    first = first_hits(tracks, paths, who).tolist()
    # 4. package the paths at control-step resolution
    ctrl = paths[rep - 1:: rep].tolist()  # [steps, n, 2] after each control step

    def position_at(h: int, n: int) -> np.ndarray:
        """Position of row ``n`` after physics step ``h``."""
        return paths[h, n]

    return _rehearsals(state, env, threatened, first, ctrl, position_at, steps, rep)


@torch.no_grad()
def rehearse_torch(state: ArenaState, cfg: EnvConfig, tanks: Sequence[int], env: int = 0,
                   steps: int = HORIZON_STEPS) -> list[Rehearsal]:
    """``rehearse`` (shells only) with the arena's own torch functions: the reference
    implementation the NumPy kernels are tested against."""
    alive = _alive(state, tanks, env)
    if not alive or not bool(state.shell_active[env].any()):
        return []
    rep = cfg.action_repeat
    # 1. step the shells once
    trace = trace_shells(state, cfg, env, steps * rep)
    end = trace.segment_end(cfg.dt)
    # 2. skip the tanks no shell can reach in time
    threatened = _in_reach(trace, end, state, cfg, env, alive)
    if not threatened:
        return []
    # 3. roll out the nine moves and test every physics step with the arena's own hit test
    paths = tank_moves(state, cfg, env, threatened, steps * rep)  # [H, n, 2]
    who = torch.tensor(threatened, device=paths.device).repeat_interleave(len(MOVES))  # [n]
    hit, _ = _segment_hits(trace.start[:, None], end[:, None], paths[:, :, None],
                           cfg.tank_radius)  # [H, n, J]
    allowed = (trace.owner[None, None] != who[None, :, None]) | trace.bounced[:, None]
    hit = (hit & allowed & trace.live[:, None]).any(-1)  # [H, n]
    first = torch.where(hit.any(0), hit.float().argmax(0), torch.full_like(who, -1)).tolist()
    # 4. package the paths at control-step resolution
    ctrl = paths[rep - 1:: rep].tolist()

    def position_at(h: int, n: int) -> list[float]:
        """Position of row ``n`` after physics step ``h``."""
        return paths[h, n].tolist()

    return _rehearsals(state, env, threatened, first, ctrl, position_at, steps, rep)
