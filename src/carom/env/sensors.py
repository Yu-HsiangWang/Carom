"""Robot sensors: a 360-degree lidar per tank and the line of sight between the two tanks."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch

from carom.env.config import EnvConfig
from carom.env.physics import cell_is_wall
from carom.env.state import ArenaState


def cast_lidar(
    s: ArenaState,
    cfg: EnvConfig,
    noise_std: float | torch.Tensor,
    gen: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast ``lidar_beams`` rays per tank, beam k at ``heading + 2*pi*k/B``.

    Walls are found by sampling every ``lidar_step`` metres (midpoint-corrected); the enemy
    tank by analytic ray-circle intersection; the closer one wins.

    Args:
        s: Arena state.
        cfg: Game constants (beam count, range, sampling step).
        noise_std: Std of the Gaussian noise added to the normalised distances: one float,
            or one value per arena ``[N]``.
        gen: Random generator for the noise.

    Returns:
        Normalised distance in [0, 1] and an is-tank flag, each ``[N, 2, B]``.
    """
    n, n_beams = s.num_envs, cfg.lidar_beams
    device = s.pos.device
    beam = torch.arange(n_beams, device=device, dtype=torch.float32)
    angles = s.heading.unsqueeze(-1) + 2 * math.pi * beam / n_beams  # [N, 2, B]
    dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # [N, 2, B, 2]
    # 1. walls: sample M points along each beam; the wall is half a step before the first
    #    sample inside it (lidar_range if no sample hits)
    m = math.ceil(cfg.lidar_range / cfg.lidar_step)
    steps = cfg.lidar_step * torch.arange(1, m + 1, device=device, dtype=torch.float32)  # [M]
    points = s.pos.view(n, 2, 1, 1, 2) + steps.view(1, 1, 1, m, 1) * dirs.unsqueeze(3)
    wall = cell_is_wall(s.walls, points[..., 0], points[..., 1])  # [N, 2, B, M]
    any_wall = wall.any(-1)
    first = wall.float().argmax(-1)
    wall_dist = torch.where(any_wall, steps[first] - 0.5 * cfg.lidar_step,
                            torch.full_like(first, cfg.lidar_range, dtype=torch.float32))
    # 2. enemy: with `along` its distance along the beam and `perp2` its squared distance
    #    from the beam line, the ray enters the circle at along - sqrt(r^2 - perp2)
    to_enemy = (s.pos.flip(1) - s.pos).unsqueeze(2)  # [N, 2, 1, 2]
    along = (to_enemy * dirs).sum(-1)
    perp2 = (to_enemy * to_enemy).sum(-1) - along**2
    r2 = cfg.tank_radius**2
    hit = (along > 0) & (perp2 < r2) & s.alive.flip(1).unsqueeze(-1)
    tank_dist = along - torch.sqrt((r2 - perp2).clamp(min=0.0))
    tank_dist = torch.where(hit, tank_dist, torch.full_like(tank_dist, math.inf))
    # 3. the closer return wins; normalise by the range, add noise, clip to [0, 1]
    is_tank = (tank_dist < wall_dist).float()
    dist = torch.minimum(wall_dist, tank_dist) / cfg.lidar_range
    if isinstance(noise_std, torch.Tensor) or noise_std > 0:
        noise = torch.randn(dist.shape, generator=gen, device=device)
        std = noise_std.view(-1, 1, 1) if isinstance(noise_std, torch.Tensor) else noise_std
        dist = dist + std * noise
    return dist.clamp(0.0, 1.0), is_tank


def line_of_sight(s: ArenaState, cfg: EnvConfig) -> torch.Tensor:
    """Bool ``[N]``: the segment between the tank centres crosses no wall cell.

    The segment is tested at K evenly spaced points, at most ``los_step`` apart even when
    it spans the whole map diagonal.
    """
    max_len = cfg.grid_size * math.sqrt(2.0)
    k = math.ceil(max_len / cfg.los_step)
    fraction = torch.arange(1, k + 1, device=s.pos.device, dtype=torch.float32) / (k + 1)
    a, b = s.pos[:, 0], s.pos[:, 1]
    points = a.unsqueeze(1) + fraction.view(1, k, 1) * (b - a).unsqueeze(1)  # [N, K, 2]
    return ~cell_is_wall(s.walls, points[..., 0], points[..., 1]).any(-1)
