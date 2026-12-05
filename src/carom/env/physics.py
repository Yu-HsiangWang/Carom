"""Batched tank and shell physics: the step functions update an ``ArenaState`` in place.

One control step of ``TankArena.step`` runs ``action_repeat`` physics steps of ``apply_actions``
(speeds, turret, firing), ``integrate`` (move), ``resolve_collisions`` and ``step_shells``
(hits, bounces). Each tank's action has 4 discrete heads: drive {0 back, 1 stop, 2 forward},
turn {0 left, 1 none, 2 right}, turret {0 left, 1 none, 2 right}, and fire {0, 1} (Arena
rules: 0..volley_max shells).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from dataclasses import dataclass

import torch

from carom.env.config import EnvConfig
from carom.env.state import ArenaState

_MUZZLE_GAP = 0.05  # shells appear this far (m) outside the hull edge


@dataclass
class ShellEvents:
    """Per-physics-step shell outcomes, each ``[N, 2]`` (index = tank)."""

    damage: torch.Tensor  # damage received
    dealt: torch.Tensor  # damage this tank's shells dealt to the enemy
    self_hit: torch.Tensor  # damage this tank's own shells dealt to itself
    ricochet_dmg: torch.Tensor  # damage received from bounced shells
    unseen_dmg: torch.Tensor  # damage received from shells fired while unseen

    @classmethod
    def zeros(cls, n: int, device: torch.device | str) -> "ShellEvents":
        """All-zero events."""
        z = torch.zeros(n, 2, dtype=torch.long, device=device)
        return cls(z.clone(), z.clone(), z.clone(), z.clone(), z.clone())

    def add_(self, other: "ShellEvents") -> None:
        """Accumulate another step's events in place."""
        for name in ("damage", "dealt", "self_hit", "ricochet_dmg", "unseen_dmg"):
            getattr(self, name).add_(getattr(other, name))


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles to [-pi, pi)."""
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def cell_is_wall(walls: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """True where the point ``(x, y)`` lies in a wall cell or outside the grid.

    Args:
        walls: Bool ``[N, G, G]`` wall grids, indexed ``walls[n, ix, iy]``.
        x, y: Coordinates in metres, any shape with leading dimension N.

    Returns:
        Bool tensor shaped like ``x``.
    """
    n, g, _ = walls.shape
    ix, iy = torch.floor(x).long(), torch.floor(y).long()
    outside = (ix < 0) | (ix >= g) | (iy < 0) | (iy >= g)
    # Read walls[n, ix, iy] through the flattened cell index ix * G + iy.
    flat_idx = (ix.clamp(0, g - 1) * g + iy.clamp(0, g - 1)).reshape(n, -1)
    hit = walls.reshape(n, g * g).gather(1, flat_idx).view_as(ix)
    return hit | outside


def apply_actions(
    s: ArenaState,
    actions: torch.Tensor,
    cfg: EnvConfig,
    dt: float,
    allow_fire: bool,
    los: torch.Tensor | None = None,
) -> None:
    """Apply the tanks' actions for one physics step.

    Hull speeds move toward the commanded targets (acceleration-limited), turrets slew,
    reloads count down, and tanks that fire spawn shells.

    Args:
        s: Arena state, updated in place.
        actions: Long ``[N, 2, 4]``: drive, turn, turret, fire for each tank.
        cfg: Game constants.
        dt: Physics time step in seconds.
        allow_fire: Fire only if true (the first physics step of each control step).
        los: Bool ``[N]`` line of sight; shells fired without it are tagged unseen.
    """
    alive = s.alive
    drive, turn, turret, fire = actions.unbind(-1)
    spd, yaw, slew = s.dyn_scale.unbind(-1)  # per-tank domain-randomization multipliers
    # 1. target velocities (dead tanks stop): drive 2 = max_speed, 0 = -reverse_frac * max_speed;
    #    turn 0 = +max_yaw_rate (left), 2 = -max_yaw_rate (right)
    target_v = torch.where(drive == 2, cfg.max_speed * spd, torch.zeros_like(spd))
    target_v = torch.where(drive == 0, -cfg.reverse_frac * cfg.max_speed * spd, target_v)
    target_w = (1 - turn).float() * cfg.max_yaw_rate * yaw
    target_v, target_w = target_v * alive, target_w * alive
    # 2. accelerate toward the targets: speed changes by at most accel * dt per step
    dv = (target_v - s.lin_vel).clamp(-cfg.lin_accel * spd * dt, cfg.lin_accel * spd * dt)
    dw = (target_w - s.yaw_vel).clamp(-cfg.yaw_accel * yaw * dt, cfg.yaw_accel * yaw * dt)
    s.lin_vel.add_(dv)
    s.yaw_vel.add_(dw)
    # 3. slew the turret (angle relative to the hull) and count the reload down
    s.turret_rel.copy_(wrap_angle(s.turret_rel + (1 - turret).float() * cfg.turret_slew * slew * dt
                                  * alive))
    s.reload.sub_(dt).clamp_(min=0.0)
    # 4. fire: one shell under classic rules, a volley of `fire` shells under Arena rules
    if allow_fire:
        if cfg.volley_max <= 1:
            _fire(s, fire.bool() & alive, cfg, los)
        else:
            _fire_volley(s, torch.where(alive, fire, torch.zeros_like(fire)), cfg, los)


def _fire(s: ArenaState, want: torch.Tensor, cfg: EnvConfig, los: torch.Tensor | None) -> None:
    """Classic rules: each tank in ``want`` fires one shell if reloaded and a slot is free."""
    n_active = s.shell_active.sum(-1)
    can = want & (s.reload <= 0) & (n_active < cfg.max_shells)
    if not bool(can.any()):
        return
    angle = s.heading + s.turret_rel
    direction = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
    muzzle = s.pos + (cfg.tank_radius + _MUZZLE_GAP) * direction
    blocked = cell_is_wall(s.walls, muzzle[..., 0], muzzle[..., 1])
    # The shot counts and reloads even when the barrel is inside a wall (then no shell).
    s.reload.copy_(torch.where(can, torch.full_like(s.reload, cfg.reload_time), s.reload))
    s.shots.add_(can.long())
    spawn = can & ~blocked
    if not bool(spawn.any()):
        return
    # Write the new shell into the first free slot of each firing tank.
    slot = (~s.shell_active).float().argmax(-1)
    onehot = torch.nn.functional.one_hot(slot, cfg.max_shells).bool() & spawn.unsqueeze(-1)
    s.shell_pos.copy_(torch.where(onehot.unsqueeze(-1), muzzle.unsqueeze(2), s.shell_pos))
    vel = (cfg.shell_speed * direction).unsqueeze(2)
    s.shell_vel.copy_(torch.where(onehot.unsqueeze(-1), vel, s.shell_vel))
    s.shell_active |= onehot
    s.shell_bounces.masked_fill_(onehot, 0)
    s.shell_age.masked_fill_(onehot, 0.0)
    # "Unseen" shells were fired while the tanks had no line of sight to each other.
    unseen = torch.zeros_like(spawn) if los is None else (~los).unsqueeze(-1).expand_as(spawn)
    s.shell_unseen.copy_(torch.where(onehot, unseen.unsqueeze(-1), s.shell_unseen))


def _fire_volley(s: ArenaState, requested: torch.Tensor, cfg: EnvConfig,
                 los: torch.Tensor | None) -> None:
    """Arena rules: fire ``requested`` (0..volley_max) shells at once, fanned around the barrel.

    Free shell slots cap the volley. The reload grows linearly from ``reload_time`` (1 shell)
    to ``volley_cooldown`` (a full volley).
    """
    free = ~s.shell_active  # [N, 2, S]
    wanted = requested.clamp(0, cfg.volley_max) * (s.reload <= 0)
    n = torch.minimum(wanted, free.sum(-1))  # shells fired per tank
    fired = n > 0
    if not bool(fired.any()):
        return
    step = (cfg.volley_cooldown - cfg.reload_time) / max(1, cfg.volley_max - 1)
    cooldown = cfg.reload_time + (n - 1).clamp(min=0).float() * step
    s.reload.copy_(torch.where(fired, cooldown, s.reload))
    s.shots.add_(n)
    angle = s.heading + s.turret_rel
    direction = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
    muzzle = s.pos + (cfg.tank_radius + _MUZZLE_GAP) * direction
    n = n * ~cell_is_wall(s.walls, muzzle[..., 0], muzzle[..., 1])  # barrel in a wall
    # Shell i of the volley goes into the i-th free slot, turned (i - (n - 1) / 2) spreads.
    rank = free.long().cumsum(-1) - 1  # index of each free slot among the free ones
    use = free & (rank < n.unsqueeze(-1))
    centre = (n.unsqueeze(-1).float() - 1) / 2
    ang = angle.unsqueeze(-1) + (rank.float() - centre) * math.radians(cfg.volley_spread_deg)
    vel = cfg.shell_speed * torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    s.shell_pos.copy_(torch.where(use.unsqueeze(-1), muzzle.unsqueeze(2), s.shell_pos))
    s.shell_vel.copy_(torch.where(use.unsqueeze(-1), vel, s.shell_vel))
    s.shell_active |= use
    s.shell_bounces.masked_fill_(use, 0)
    s.shell_age.masked_fill_(use, 0.0)
    unseen = torch.zeros_like(use) if los is None else (~los).view(-1, 1, 1).expand_as(use)
    s.shell_unseen.copy_(torch.where(use, unseen, s.shell_unseen))


def integrate(s: ArenaState, cfg: EnvConfig, dt: float) -> None:
    """Advance tank poses by one physics step: move along the heading, then turn."""
    s.prev_pos.copy_(s.pos)
    step = s.lin_vel * dt
    # x += v dt cos(theta), y += v dt sin(theta); then theta += omega dt
    s.pos.add_(torch.stack([torch.cos(s.heading), torch.sin(s.heading)], dim=-1)
               * step.unsqueeze(-1))
    s.heading.copy_(wrap_angle(s.heading + s.yaw_vel * dt))


def _separate_tanks(s: ArenaState, cfg: EnvConfig) -> None:
    """Push overlapping tanks apart along the line between their centres, half each."""
    delta = s.pos[:, 1] - s.pos[:, 0]
    dist = delta.norm(dim=-1, keepdim=True)
    # unit vector from tank 0 to tank 1 (+x if the centres coincide)
    normal = torch.where(dist > 1e-6, delta / dist.clamp(min=1e-6),
                         torch.tensor([1.0, 0.0], device=delta.device))
    overlap = (2 * cfg.tank_radius - dist).clamp(min=0.0)
    s.pos[:, 0] -= 0.5 * overlap * normal
    s.pos[:, 1] += 0.5 * overlap * normal


# the 3 x 3 cells around a tank, as (dx, dy) offsets
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]


def _push_out_of_walls(s: ArenaState, cfg: EnvConfig, iters: int = 3) -> None:
    """Push tanks out of wall cells.

    Each pass checks the 9 cells around every tank at once and resolves the deepest overlap;
    ``iters`` passes handle inner corners. A tank whose centre is inside a wall cell (no push
    direction) goes back to its previous position.
    """
    r = cfg.tank_radius
    offsets = torch.tensor(_OFFSETS, dtype=s.pos.dtype, device=s.pos.device)  # [9, 2]
    for _ in range(iters):
        # 1. overlap depth with each neighbouring wall cell: radius minus the distance from
        #    the tank centre to the closest point of the cell's square
        cells = torch.floor(s.pos).unsqueeze(2) + offsets  # [N, 2, 9, 2] lower-left corners
        is_wall = cell_is_wall(s.walls, cells[..., 0] + 0.5, cells[..., 1] + 0.5)
        closest = torch.maximum(cells, torch.minimum(s.pos.unsqueeze(2), cells + 1))
        away = s.pos.unsqueeze(2) - closest
        dist = away.norm(dim=-1)  # [N, 2, 9]
        depth = torch.where(is_wall, r - dist, torch.full_like(dist, -1.0))
        max_depth, deepest = depth.max(dim=-1)  # [N, 2]
        inside = max_depth > 0
        if not bool(inside.any()):
            return
        # 2. push each overlapping tank straight away from its deepest wall cell
        away_sel = away.gather(2, deepest[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        dist_sel = dist.gather(2, deepest.unsqueeze(-1)).squeeze(-1)
        push = (away_sel / dist_sel.clamp(min=1e-6).unsqueeze(-1)
                * max_depth.clamp(min=0).unsqueeze(-1))
        new = torch.where(inside.unsqueeze(-1), s.pos + push, s.pos)
        degenerate = inside & (dist_sel <= 1e-6)
        s.pos.copy_(torch.where(degenerate.unsqueeze(-1), s.prev_pos, new))


def resolve_collisions(s: ArenaState, cfg: EnvConfig) -> None:
    """Separate overlapping tanks, then push tanks out of wall cells (walls win)."""
    for _ in range(2):
        _separate_tanks(s, cfg)
        _push_out_of_walls(s, cfg)


def _segment_hits(prev: torch.Tensor, new: torch.Tensor, centre: torch.Tensor,
                  r: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Does the segment ``prev -> new`` pass within ``r`` of ``centre``?

    Returns the hit flags and ``u`` in [0, 1], the position along the segment of the point
    closest to ``centre`` (it tells which of two tanks a shell reaches first).
    """
    seg = new - prev
    # u = (centre - prev) . seg / |seg|^2, clamped to the segment
    u = ((centre - prev) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)
    u = u.clamp(0.0, 1.0)
    closest = prev + u.unsqueeze(-1) * seg
    return (centre - closest).norm(dim=-1) < r, u


def step_shells(
    s: ArenaState, cfg: EnvConfig, dt: float, los: torch.Tensor | None = None
) -> ShellEvents:
    """Move every shell one physics step: tank hits first, then wall bounces, then expiry.

    A shell can hit its own tank only after a bounce. ``los`` is unused (kept for callers
    that pass it). Returns the damage events of this step.
    """
    n = s.num_envs
    ev = ShellEvents.zeros(n, s.pos.device)
    active = s.shell_active.clone()
    prev = s.shell_pos
    new = prev + s.shell_vel * dt
    owner = torch.arange(2, device=s.pos.device).view(1, 2, 1)  # owner of each [N, 2, S] slot
    alive = s.alive
    # 1. which shell paths prev -> new touch each living tank, and how far along
    hits, us = [], []
    for target in (0, 1):
        centre = s.pos[:, target].view(n, 1, 1, 2)
        hit, u = _segment_hits(prev, new, centre, cfg.tank_radius)
        allowed = (owner != target) | (s.shell_bounces >= 1)
        hits.append(hit & active & allowed & alive[:, target].view(n, 1, 1))
        us.append(torch.where(hits[-1], u, torch.full_like(u, 2.0)))
    # 2. a shell touching both tanks hits the one it reaches first (smaller u)
    first = torch.where(us[1] < us[0], torch.ones_like(owner), torch.zeros_like(owner))
    any_hit = hits[0] | hits[1]
    # 3. tally damage received (all, ricochet, unseen) and dealt (to the enemy or to oneself)
    for target in (0, 1):
        hit_target = any_hit & (first == target)
        count = hit_target.sum(dim=(1, 2))
        ev.damage[:, target] += count
        ev.ricochet_dmg[:, target] += (hit_target & (s.shell_bounces >= 1)).sum(dim=(1, 2))
        ev.unseen_dmg[:, target] += (hit_target & s.shell_unseen).sum(dim=(1, 2))
        for shooter in (0, 1):
            n_hits = hit_target[:, shooter].sum(-1)
            if shooter == target:
                ev.self_hit[:, shooter] += n_hits
            else:
                ev.dealt[:, shooter] += n_hits
    s.hp.sub_(ev.damage).clamp_(min=0)
    active &= ~any_hit  # a shell that hits is used up
    # 4. bounce: a shell entering a wall stays put this step and flips the velocity component
    #    whose move alone would enter the wall (both components at a corner)
    in_wall = cell_is_wall(s.walls, new[..., 0], new[..., 1]) & active
    wx = cell_is_wall(s.walls, new[..., 0], prev[..., 1])
    wy = cell_is_wall(s.walls, prev[..., 0], new[..., 1])
    corner = ~wx & ~wy
    flip_x = in_wall & (wx | corner)
    flip_y = in_wall & (wy | corner)
    sign = torch.stack([1.0 - 2.0 * flip_x.float(), 1.0 - 2.0 * flip_y.float()], dim=-1)
    s.shell_vel.mul_(sign)
    s.shell_bounces.add_(in_wall.long())
    s.shell_pos.copy_(torch.where((in_wall | ~active).unsqueeze(-1), prev, new))
    # 5. age the shells; retire those past the bounce limit or their lifetime
    s.shell_age.add_(dt * active.float())
    active &= (s.shell_bounces <= cfg.shell_max_bounces) & (s.shell_age <= cfg.shell_lifetime)
    s.shell_active.copy_(active)
    return ev
