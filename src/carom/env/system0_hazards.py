"""Hazards for System 0: every shell and power-up hazard of every arena, stepped through the
walls over the look-ahead with no tank in the way, as one batch of tensors.

These are the web rehearsal's tracks (``rehearsal_np.trace_shells_np`` and
``rehearsal_items.item_tracks``) computed in torch for all arenas at once, so they run on the
training GPU: shells, armed mines, fragments in flight, and fragmentation shells until they
burst. As in the rehearsal, homing missiles, laser beams and the fragments of a burst still to
come are left out, and a mine counts only when the planning tank itself sets it off (one that
another tank sets off hits everyone within ``mine_blast``, which is not modelled).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Callable
from dataclasses import dataclass

import torch

from carom.env.config import EnvConfig
from carom.env.items import ItemConfig, ItemState
from carom.env.physics import cell_is_wall
from carom.env.state import ArenaState

Tracks = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor]  # start, end, live, may_hit_owner, on, owner, radius


@dataclass(frozen=True)
class Hazards:
    """Things in flight over ``H`` physics steps, ``J`` per arena."""

    start: torch.Tensor  # f32 [H, N, J, 2]: where each physics step's segment starts
    end: torch.Tensor  # f32 [H, N, J, 2]: where it ends (the arena tests hits on it)
    live: torch.Tensor  # bool [H, N, J]
    may_hit_owner: torch.Tensor  # bool [H, N, J]: a bounced shell, a mine or a fragment
    owner: torch.Tensor  # i64 [N, J]: the tank that fired or laid it, -1 for padding
    radius: torch.Tensor  # f32 [N, J]: a tank centre closer than this to the segment is hit


def shell_step(pos: torch.Tensor, vel: torch.Tensor, bounces: torch.Tensor, age: torch.Tensor,
               active: torch.Tensor, walls: torch.Tensor, dt: float, max_bounces: int,
               lifetime: float) -> tuple[torch.Tensor, ...]:
    """One physics step of shells ``[N, J]`` through the walls (``trace_shells``): returns the
    segment end, then the new position, velocity, bounces, age and in-flight flag."""
    new = pos + vel * dt
    # A shell entering a wall reverses the velocity along the axis whose one-axis move enters
    # it (both at a corner, where neither does) and stays put this step.
    in_wall = cell_is_wall(walls, new[..., 0], new[..., 1]) & active
    wx = cell_is_wall(walls, new[..., 0], pos[..., 1])
    wy = cell_is_wall(walls, pos[..., 0], new[..., 1])
    corner = ~wx & ~wy
    flip_x, flip_y = in_wall & (wx | corner), in_wall & (wy | corner)
    vel = vel * torch.stack([1.0 - 2.0 * flip_x.float(), 1.0 - 2.0 * flip_y.float()], dim=-1)
    bounces = bounces + in_wall.long()
    moved = torch.where((in_wall | ~active).unsqueeze(-1), pos, new)
    age = age + dt * active.float()
    active = active & (bounces <= max_bounces) & (age <= lifetime)
    return new, moved, vel, bounces, age, active


def fragment_step(pos: torch.Tensor, vel: torch.Tensor, age: torch.Tensor, active: torch.Tensor,
                  walls: torch.Tensor, dt: float, life: float) -> tuple[torch.Tensor, ...]:
    """One physics step of fragments: straight, stopped by a wall; returns the segment end
    (= the new position), age and in-flight flag."""
    new = pos + vel * dt
    wall = cell_is_wall(walls, new[..., 0], new[..., 1])
    moved = torch.where(wall.unsqueeze(-1), pos, new)
    age = age + dt * active.float()
    return moved, age, active & ~wall & (age <= life)


def frag_shell_step(pos: torch.Tensor, vel: torch.Tensor, age: torch.Tensor,
                    active: torch.Tensor, walls: torch.Tensor, dt: float, fuse: float
                    ) -> tuple[torch.Tensor, ...]:
    """One physics step of fragmentation shells (shell bounces, burst at the fuse): returns the
    segment end (= the new position), velocity, age and in-flight flag."""
    age = age + dt * active.float()
    new = pos + vel * dt
    in_wall = cell_is_wall(walls, new[..., 0], new[..., 1])
    wx = cell_is_wall(walls, new[..., 0], pos[..., 1])
    wy = cell_is_wall(walls, pos[..., 0], new[..., 1])
    corner = ~wx & ~wy
    flip_x, flip_y = in_wall & (wx | corner), in_wall & (wy | corner)
    moved = torch.where(in_wall.unsqueeze(-1), pos, new)
    vel = vel * torch.stack([1.0 - 2.0 * flip_x.float(), 1.0 - 2.0 * flip_y.float()], dim=-1)
    return moved, vel, age, active & (age < fuse)  # it bursts at the end of that step


@dataclass(frozen=True)
class TraceKernels:
    """The per-physics-step functions of the trace (``compiled_trace_kernels`` fuses them)."""

    shell: Callable[..., tuple[torch.Tensor, ...]] = shell_step
    fragment: Callable[..., tuple[torch.Tensor, ...]] = fragment_step
    frag_shell: Callable[..., tuple[torch.Tensor, ...]] = frag_shell_step


def compiled_trace_kernels() -> TraceKernels:
    """``TraceKernels`` through ``torch.compile`` (for the GPU; the eager ones are the
    reference the tests check)."""
    return TraceKernels(torch.compile(shell_step, dynamic=True),
                        torch.compile(fragment_step, dynamic=True),
                        torch.compile(frag_shell_step, dynamic=True))


def _owners(n: int, k: int, per: int, device: torch.device) -> torch.Tensor:
    """The owner of each of the ``k * per`` slots in each of ``n`` arenas (tank-major)."""
    return torch.arange(k, device=device).repeat_interleave(per).expand(n, -1)


def _shells(s: ArenaState, cfg: EnvConfig, steps: int, kern: TraceKernels) -> Tracks:
    """Every shell slot, stepped like ``trace_shells`` (off slots never live)."""
    n, k, slots = s.shell_active.shape
    pos, vel = s.shell_pos.reshape(n, -1, 2), s.shell_vel.reshape(n, -1, 2)
    bounces, age = s.shell_bounces.reshape(n, -1), s.shell_age.reshape(n, -1)
    on = s.shell_active.reshape(n, -1)
    active = on.clone()
    starts, ends, lives, bounced = [], [], [], []
    for _ in range(steps):
        starts.append(pos)
        lives.append(active)
        bounced.append(bounces >= 1)
        new, pos, vel, bounces, age, active = kern.shell(
            pos, vel, bounces, age, active, s.walls, cfg.dt, cfg.shell_max_bounces,
            cfg.shell_lifetime)
        ends.append(new)
    radius = torch.full(on.shape, cfg.tank_radius, device=on.device)
    return (torch.stack(starts), torch.stack(ends), torch.stack(lives), torch.stack(bounced), on,
            _owners(n, k, slots, on.device), radius)


def _mines(it: ItemState, icfg: ItemConfig, cfg: EnvConfig, steps: int) -> Tracks:
    """Mines: still tracks with the trigger radius, live from the step they are armed until they
    expire; a mine may hit its owner."""
    n, k, m = it.mine_on.shape
    on = it.mine_on.reshape(n, -1)
    pos, age0 = it.mine_pos.reshape(n, -1, 2), it.mine_age.reshape(n, -1)
    dt = cfg.dt
    after = torch.arange(1, steps + 1, dtype=torch.float32, device=on.device) * dt
    ages = age0[None] + after[:, None, None]  # age after each step
    live = (ages >= icfg.mine_arm) & (ages - dt <= icfg.mine_life) & on[None]
    at = pos[None].expand(steps, -1, -1, -1)
    return (at, at, live, torch.ones_like(live), on, _owners(n, k, m, on.device),
            torch.full(on.shape, icfg.mine_trigger, device=on.device))


def _fragments(it: ItemState, icfg: ItemConfig, cfg: EnvConfig, walls: torch.Tensor,
               steps: int, kern: TraceKernels) -> Tracks:
    """Fragments in flight: straight lines that end at a wall or with their life."""
    n, k, b = it.bits_on.shape
    on = it.bits_on.reshape(n, -1)
    pos, vel = it.bits_pos.reshape(n, -1, 2), it.bits_vel.reshape(n, -1, 2)
    age, active = it.bits_age.reshape(n, -1), on.clone()
    starts, ends, lives = [], [], []
    for _ in range(steps):
        starts.append(pos)
        lives.append(active)
        pos, age, active = kern.fragment(pos, vel, age, active, walls, cfg.dt,
                                         icfg.fragment_life)
        ends.append(pos)
    live = torch.stack(lives)
    return (torch.stack(starts), torch.stack(ends), live, torch.ones_like(live), on,
            _owners(n, k, b, on.device), torch.full(on.shape, cfg.tank_radius, device=on.device))


def _frag_shells(it: ItemState, icfg: ItemConfig, cfg: EnvConfig, walls: torch.Tensor,
                 steps: int, kern: TraceKernels) -> Tracks:
    """Fragmentation shells until their fuse burns out (shell-style wall bounces)."""
    n, k = it.frag_on.shape
    on = it.frag_on.clone()
    pos, vel, age, active = it.frag_pos, it.frag_vel, it.frag_age, on.clone()
    starts, ends, lives = [], [], []
    for _ in range(steps):
        starts.append(pos)
        lives.append(active)
        pos, vel, age, active = kern.frag_shell(pos, vel, age, active, walls, cfg.dt,
                                                icfg.frag_fuse)
        ends.append(pos)
    live = torch.stack(lives)
    return (torch.stack(starts), torch.stack(ends), live, torch.zeros_like(live), on,
            _owners(n, k, 1, on.device), torch.full(on.shape, cfg.tank_radius, device=on.device))


@torch.no_grad()
def trace_hazards(state: ArenaState, cfg: EnvConfig, substeps: int,
                  items: ItemState | None = None, icfg: ItemConfig | None = None,
                  kernels: TraceKernels | None = None) -> Hazards:
    """Every hazard of every arena over ``substeps`` physics steps; power-up hazards only with
    ``items``. ``kernels`` are the per-step functions (default: eager)."""
    kern = kernels or TraceKernels()
    parts = [_shells(state, cfg, substeps, kern)]
    if items is not None:
        ic = icfg or ItemConfig()
        parts += [_mines(items, ic, cfg, substeps),
                  _fragments(items, ic, cfg, state.walls, substeps, kern),
                  _frag_shells(items, ic, cfg, state.walls, substeps, kern)]
    # join the parts along the hazard axis (dim 2 of the [H, N, J] tensors, dim 1 of [N, J])
    joined = []
    for i in range(7):  # the seven fields of a Tracks tuple
        pieces = []
        for part in parts:
            pieces.append(part[i])
        if i < 4:  # start, end, live, may_hit_owner: [H, N, J] (start and end [H, N, J, 2])
            joined.append(torch.cat(pieces, dim=2))
        else:  # on, owner, radius: [N, J]
            joined.append(torch.cat(pieces, dim=1))
    start, end, live, may, on, owner, radius = joined
    # Pack each arena's hazards that are on to the front, in the rehearsal's order (shells by
    # (owner, slot), then mines, fragments and fragmentation shells), and cut at the most any
    # arena has; the rest is padding (owner -1, never live).
    order = torch.argsort((~on).to(torch.uint8), dim=1, stable=True)  # hazards that are on first
    j = int(on.sum(1).max()) if on.numel() else 0
    order = order[:, :j]
    keep = on.gather(1, order)
    pick2 = order[None, :, :, None].expand(substeps, -1, -1, 2)
    pick = order[None].expand(substeps, -1, -1)
    return Hazards(start.gather(2, pick2), end.gather(2, pick2),
                   live.gather(2, pick) & keep[None], may.gather(2, pick),
                   torch.where(keep, owner.gather(1, order), torch.full_like(order, -1)),
                   radius.gather(1, order))
