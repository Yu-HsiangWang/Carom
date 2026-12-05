"""Dodge drills for Arena v2 (training stage 3, docs/evaluation.md §3b).

A drill is a volley of 1, 3 or 5 shells that appears 4.5-9 m from a living tank, on a clear
straight line to it, aimed at where the tank is now and fanned like a real volley. The
tank's nearest living enemy carries the shells in free shell slots, so the target sees them
as enemy fire; ``BrawlArena`` flags them so their hits damage (and can kill) without kill,
point or self-kill credit for anyone.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from dataclasses import dataclass

import torch

from carom.env.config import EnvConfig
from carom.env.csrl import segment_clear
from carom.env.physics import cell_is_wall
from carom.env.state import ArenaState

VOLLEYS = (1, 3, 5)  # shells per drill


@dataclass(frozen=True)
class DrillConfig:
    """How often and how drills are fired."""

    every: float = 6.0  # mean seconds of match time between drills per living tank (0 = off)
    min_dist: float = 4.5  # metres; closer volleys are hard to dodge at 6 m/s
    max_dist: float = 9.0
    volley_probs: tuple[float, float, float] = (0.4, 0.35, 0.25)  # 1, 3, 5 shells
    tries: int = 8  # random directions tried for a clear line
    clearance: float = 0.8  # metres from any living tank to the launch point


def _launch_points(s: ArenaState, cfg: EnvConfig, dcfg: DrillConfig, n_i: torch.Tensor,
                   target: torch.Tensor, gen: torch.Generator | None
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """A launch point per drill ``[R, 2]`` and whether one with a clear line was found.

    Tries ``dcfg.tries`` random points ``min_dist``-``max_dist`` from the target and keeps
    the first inside the map, off walls, with a clear line to the target and at least
    ``clearance`` from every living tank. ``n_i [R]`` is each drill's arena and ``target
    [R, 2]`` the position of the tank it is fired at.
    """
    r, dev = len(n_i), target.device
    ang = torch.rand(r, dcfg.tries, generator=gen, device=dev) * 2 * math.pi
    rad = dcfg.min_dist + torch.rand(r, dcfg.tries, generator=gen, device=dev) * (
        dcfg.max_dist - dcfg.min_dist)
    start = target.unsqueeze(1) + rad.unsqueeze(-1) * torch.stack([ang.cos(), ang.sin()], -1)
    walls = s.walls[n_i]
    inside = ((start > 1.0) & (start < cfg.grid_size - 1.0)).all(-1)
    ok = inside & ~cell_is_wall(walls, start[..., 0], start[..., 1])
    ok &= segment_clear(walls, start, target.unsqueeze(1).expand_as(start), 0.25)
    gap = (start.unsqueeze(2) - s.pos[n_i].unsqueeze(1)).norm(dim=-1)  # [R, T, K]
    gap = torch.where(s.alive[n_i].unsqueeze(1), gap, torch.full_like(gap, math.inf))
    ok &= gap.amin(-1) > dcfg.clearance
    pick = ok.float().argmax(1)
    return start[torch.arange(r, device=dev), pick], ok.any(1)


def _slot_offsets(key: torch.Tensor, need: torch.Tensor) -> torch.Tensor:
    """For rows sharing a ``key`` (an arena's carrier tank), how many shells earlier rows
    with the same key take first: an exclusive running total within each key. For example
    ``key = [5, 2, 5]`` and ``need = [3, 4, 1]`` give ``[0, 0, 3]``."""
    r = len(key)
    order = torch.argsort(key * (r + 1) + torch.arange(r, device=key.device))
    key_s, need_s = key[order], need[order]
    before = need_s.cumsum(0) - need_s  # non-decreasing, so cummax carries each group's start
    first = torch.ones_like(key_s, dtype=torch.bool)
    first[1:] = key_s[1:] != key_s[:-1]
    base = torch.cummax(torch.where(first, before, torch.zeros_like(before)), 0).values
    offset = torch.empty_like(before)
    offset[order] = before - base
    return offset


def _volley_sizes(r: int, dcfg: DrillConfig, gen: torch.Generator | None,
                  device: torch.device) -> torch.Tensor:
    """Shells per drill drawn from ``volley_probs`` (1, 3 or 5), ``[R]``."""
    p1, p3, p5 = dcfg.volley_probs
    u = torch.rand(r, generator=gen, device=device) * (p1 + p3 + p5)
    return 1 + 2 * (u >= p1).long() + 2 * (u >= p1 + p3).long()


def _carriers(s: ArenaState, n_i: torch.Tensor, t_i: torch.Tensor, target: torch.Tensor,
              reserve: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The carrier of each drill: the nearest living enemy of its target with ``reserve``
    free shell slots.

    Args:
        s: Arena state.
        n_i, t_i: Each drill's arena and target tank ``[R]``.
        target: The target's position ``[R, 2]``.
        reserve: Free slots a carrier needs ``[R]``.

    Returns:
        The carrier ``[R]``, and whether the drill has one (some enemy has room) ``[R]``.
    """
    rows = torch.arange(len(n_i), device=target.device)
    room = (~s.shell_active[n_i]).sum(-1) >= reserve.unsqueeze(1)  # [R, K]
    enemy = s.alive[n_i].clone()
    enemy[rows, t_i] = False
    able = enemy & room
    dist = (s.pos[n_i] - target.unsqueeze(1)).norm(dim=-1)
    carrier = torch.where(able, dist, torch.full_like(dist, math.inf)).argmin(1)
    return carrier, able.any(1)


def launch_drills(s: ArenaState, drill: torch.Tensor, cfg: EnvConfig, dcfg: DrillConfig,
                  gen: torch.Generator | None, dt: float, force: torch.Tensor | None = None,
                  volley: int | None = None) -> torch.Tensor:
    """Fire this control step's drills; returns the volleys aimed at each tank ``[N, K]``.

    Each living tank gets one with probability ``dt / dcfg.every``, or exactly when ``force
    [N, K]`` is set. ``volley`` fixes the shell count (else drawn from ``volley_probs``).
    The carrier is the nearest living enemy that still has a full volley of free shell slots
    after taking the drill, so drills never stop it firing. New drill shells are marked in
    ``drill [N, K, S]``. A drill is skipped when no clear line is found or no enemy has room.
    """
    n_env, k, slots = s.shell_active.shape
    dev = s.pos.device
    launched = torch.zeros(n_env, k, dtype=torch.long, device=dev)
    # 1. which living tanks get a drill this step
    want = s.alive.clone()
    if force is not None:
        want &= force.to(dev)
    elif dcfg.every > 0:
        want &= torch.rand(n_env, k, generator=gen, device=dev) < dt / dcfg.every
    else:
        return launched
    if not bool(want.any()):
        return launched
    # 2. one row per drill: its size, and the carrier (nearest living enemy with room)
    n_i, t_i = want.nonzero(as_tuple=True)
    r = len(n_i)
    if volley is not None:
        shells = torch.full((r,), volley, dtype=torch.long, device=dev)
    else:
        shells = _volley_sizes(r, dcfg, gen, dev)
    target = s.pos[n_i, t_i]
    reserve = shells + cfg.volley_max  # the drill plus a full volley of the carrier's own
    carrier, has_carrier = _carriers(s, n_i, t_i, target, reserve)
    # 3. a launch point with a clear line to the target
    start, clear = _launch_points(s, cfg, dcfg, n_i, target, gen)
    ok = clear & has_carrier
    # 4. free carrier slots, shared out when several drills use the same carrier
    free = ~s.shell_active[n_i, carrier]  # [R, S]
    slot_ix = torch.arange(slots, device=dev)
    free_first = torch.where(free, slot_ix, slots + slot_ix).sort(-1).values
    key = torch.where(ok, n_i * k + carrier, torch.full_like(n_i, -1))
    offset = _slot_offsets(key, torch.where(ok, shells, torch.zeros_like(shells)))
    go = ok & (offset + reserve <= free.sum(-1))
    # 5. place the shells, fanned around the line to the target like a real volley
    aim = target - start
    heading = torch.atan2(aim[:, 1], aim[:, 0])
    spread = math.radians(cfg.volley_spread_deg)
    j = torch.arange(max(VOLLEYS), device=dev)
    rr, jj = (go.unsqueeze(1) & (j.unsqueeze(0) < shells.unsqueeze(1))).nonzero(as_tuple=True)
    nn, cc, slot = n_i[rr], carrier[rr], free_first[rr, offset[rr] + jj]
    ang = heading[rr] + (jj - (shells[rr] - 1) / 2) * spread
    s.shell_pos[nn, cc, slot] = start[rr]
    s.shell_vel[nn, cc, slot] = cfg.shell_speed * torch.stack([ang.cos(), ang.sin()], -1)
    s.shell_active[nn, cc, slot] = True
    s.shell_bounces[nn, cc, slot] = 0
    s.shell_age[nn, cc, slot] = 0.0
    s.shell_unseen[nn, cc, slot] = False
    drill[nn, cc, slot] = True
    launched.index_put_((n_i, t_i), go.long(), accumulate=True)
    return launched
