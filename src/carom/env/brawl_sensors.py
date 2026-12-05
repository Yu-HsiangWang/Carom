"""Sensors for K tanks per arena (Arena v2): lidar and the ballistic sight.

Same measurements as ``sensors.cast_lidar`` and ``ballistics.ballistic_sight`` (which they
reproduce exactly for two tanks), with every other living tank as a possible target.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch

from carom.env.ballistics import SIGHT_OFFSETS_DEG
from carom.env.config import EnvConfig
from carom.env.physics import _MUZZLE_GAP, cell_is_wall
from carom.env.state import ArenaState


def _others(s: ArenaState) -> torch.Tensor:
    """Bool ``[N, K, K]``: tank ``j`` is a living tank other than observer ``i``."""
    k = s.pos.shape[1]
    eye = torch.eye(k, dtype=torch.bool, device=s.pos.device)
    return s.alive.unsqueeze(1) & ~eye


def cast_lidar_k(s: ArenaState, cfg: EnvConfig, noise_std: float | torch.Tensor,
                 gen: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Lidar of every tank: ``cfg.lidar_beams`` beams evenly spaced around the hull.

    Args:
        s: Arena state (N arenas, K tanks).
        cfg: Environment rules (beams, range, sampling step).
        noise_std: Std of Gaussian noise on the normalised distance, a float or one per arena.
        gen: Generator for the noise.

    Returns:
        ``(dist, is_tank)``, each ``[N, K, B]``: distance to the first wall or living tank
        along each beam as a fraction of the range, and whether it is a tank.
    """
    n, k, b = s.pos.shape[0], s.pos.shape[1], cfg.lidar_beams
    dev = s.pos.device
    # 1. walls: march each beam in ``lidar_step`` steps to its first wall cell
    beam = torch.arange(b, device=dev, dtype=torch.float32)
    angles = s.heading.unsqueeze(-1) + 2 * math.pi * beam / b  # [N, K, B]
    dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    m = math.ceil(cfg.lidar_range / cfg.lidar_step)
    d = cfg.lidar_step * torch.arange(1, m + 1, device=dev, dtype=torch.float32)
    pts = s.pos.view(n, k, 1, 1, 2) + d.view(1, 1, 1, m, 1) * dirs.unsqueeze(3)
    wall = cell_is_wall(s.walls, pts[..., 0], pts[..., 1])  # [N, K, B, M]
    any_wall = wall.any(-1)
    first = wall.float().argmax(-1)
    wall_dist = torch.where(any_wall, d[first] - 0.5 * cfg.lidar_step,
                            torch.full_like(first, cfg.lidar_range, dtype=torch.float32))
    # 2. tanks: where each beam enters the circle of another living tank (``along``: the
    #    centre's distance along the beam, ``perp2``: its squared distance from the beam)
    rel = (s.pos.unsqueeze(1) - s.pos.unsqueeze(2)).unsqueeze(2)  # [N, K, 1, K, 2]
    along = (rel * dirs.unsqueeze(3)).sum(-1)  # [N, K, B, K]
    perp2 = (rel * rel).sum(-1) - along**2
    r2 = cfg.tank_radius**2
    hit = (along > 0) & (perp2 < r2) & _others(s).unsqueeze(2)
    tank_dist = along - torch.sqrt((r2 - perp2).clamp(min=0.0))
    tank_dist = torch.where(hit, tank_dist, torch.full_like(tank_dist, math.inf)).amin(-1)
    # 3. the nearer of the two, plus sensor noise
    is_tank = (tank_dist < wall_dist).float()
    dist = torch.minimum(wall_dist, tank_dist) / cfg.lidar_range
    if isinstance(noise_std, torch.Tensor) or noise_std > 0:
        noise = torch.randn(dist.shape, generator=gen, device=dev)
        std = noise_std.view(-1, 1, 1) if isinstance(noise_std, torch.Tensor) else noise_std
        dist = dist + std * noise
    return dist.clamp(0.0, 1.0), is_tank


@torch.no_grad()
def ballistic_sight_k(s: ArenaState, cfg: EnvConfig) -> torch.Tensor:
    """``[N, K, 2 * N_SIGHT]``: per turret offset, 1 if a shell fired there now would first
    hit another living tank, then 1 if it would first hit the shooter (after a bounce).

    One virtual shell per turret offset is traced for up to ``sight_horizon`` seconds with the
    hit and bounce rules of ``brawl_physics.step_shells_k``, the tanks frozen where they are.
    """
    n, k = s.pos.shape[0], s.pos.shape[1]
    dev = s.pos.device
    off = torch.tensor(SIGHT_OFFSETS_DEG, device=dev) * (math.pi / 180.0)
    ang = (s.heading + s.turret_rel).unsqueeze(-1) + off  # [N, K, O]
    dvec = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    p = s.pos.unsqueeze(2) + (cfg.tank_radius + _MUZZLE_GAP) * dvec
    v = cfg.shell_speed * dvec
    active = ~cell_is_wall(s.walls, p[..., 0], p[..., 1])
    bounces = torch.zeros_like(active, dtype=torch.long)
    hit_enemy = torch.zeros_like(active)
    hit_self = torch.zeros_like(active)
    centres = s.pos.view(n, 1, 1, k, 2)
    eye = torch.eye(k, dtype=torch.bool, device=dev).view(1, k, 1, k)  # target is the shooter
    target_ok = s.alive.view(n, 1, 1, k)
    dt = 1.0 / cfg.physics_hz
    for step in range(round(cfg.sight_horizon * cfg.physics_hz)):
        # 1. the first tank each virtual shell's path touches (its shooter only after a bounce)
        new = p + v * dt
        seg = (new - p).unsqueeze(3)
        rel = centres - p.unsqueeze(3)
        u = ((rel * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
        close = (centres - (p.unsqueeze(3) + u.unsqueeze(-1) * seg)).norm(dim=-1)
        hit = (close < cfg.tank_radius) & active.unsqueeze(-1) & target_ok
        hit &= ~eye | (bounces >= 1).unsqueeze(-1)  # own tank only after a bounce
        u = torch.where(hit, u, torch.full_like(u, 2.0))
        first = u.argmin(-1)  # [N, K, O]
        any_hit = hit.any(-1)
        own = first == torch.arange(k, device=dev).view(1, k, 1)
        hit_enemy |= any_hit & ~own
        hit_self |= any_hit & own
        active &= ~any_hit
        # 2. wall bounces (axis rule), then the bounce limit
        in_wall = cell_is_wall(s.walls, new[..., 0], new[..., 1]) & active
        wx = cell_is_wall(s.walls, new[..., 0], p[..., 1])
        wy = cell_is_wall(s.walls, p[..., 0], new[..., 1])
        corner = ~wx & ~wy
        flip_x, flip_y = in_wall & (wx | corner), in_wall & (wy | corner)
        v = v * torch.stack([1.0 - 2.0 * flip_x.float(), 1.0 - 2.0 * flip_y.float()], dim=-1)
        bounces += in_wall.long()
        p = torch.where((in_wall | ~active).unsqueeze(-1), p, new)
        active &= bounces <= cfg.shell_max_bounces
        if step % 20 == 19 and not bool(active.any()):
            break
    return torch.cat([hit_enemy.float(), hit_self.float()], dim=-1)
