"""Ballistic sight: which turret angles would hit the enemy, directly or off walls.

For each tank and each angle offset around its turret, a virtual shell is traced with the
game's own shell step (``physics.step_shells``: 30 Hz substeps, the axis reflection rule,
the bounce limit, the hit test, and self-hits allowed after a bounce) for
``cfg.sight_horizon`` seconds against the tanks' current positions. The result gives the
policy a geometric reading it would otherwise have to discover by trial and error:
"this angle banks off the wall into the enemy", "that one comes back at me".
Used under Arena rules (design doc section 18), where the enemy is always observed.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch

from carom.env.config import EnvConfig
from carom.env.physics import _MUZZLE_GAP, _segment_hits, cell_is_wall
from carom.env.state import ArenaState

# Fine near the barrel (aiming and volley fans), coarse further out (where to turn next).
SIGHT_OFFSETS_DEG = (0.0, -4.0, 4.0, -8.0, 8.0, -12.0, 12.0, -20.0, 20.0, -35.0, 35.0,
                     -60.0, 60.0)
N_SIGHT = len(SIGHT_OFFSETS_DEG)


@torch.no_grad()
def ballistic_sight(s: ArenaState, cfg: EnvConfig) -> torch.Tensor:
    """Trace a virtual shell from each tank at every offset in ``SIGHT_OFFSETS_DEG``.

    Returns:
        ``[N, 2, 2 * N_SIGHT]``: per offset, 1 if a shell fired there now would hit the
        enemy, then 1 if it would hit the shooter itself.
    """
    dev = s.pos.device
    off = torch.tensor(SIGHT_OFFSETS_DEG, device=dev) * (math.pi / 180.0)
    ang = (s.heading + s.turret_rel).unsqueeze(-1) + off  # [N, 2, K]
    d = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    p = s.pos.unsqueeze(2) + (cfg.tank_radius + _MUZZLE_GAP) * d  # shells start at the muzzle
    v = cfg.shell_speed * d
    active = ~cell_is_wall(s.walls, p[..., 0], p[..., 1])  # a barrel inside a wall: no shot
    bounces = torch.zeros_like(active, dtype=torch.long)
    hit_enemy = torch.zeros_like(active)
    hit_self = torch.zeros_like(active)
    enemy, me = s.pos.flip(1).unsqueeze(2), s.pos.unsqueeze(2)
    dt = 1.0 / cfg.physics_hz
    for step in range(round(cfg.sight_horizon * cfg.physics_hz)):
        new = p + v * dt
        # 1. hits along p -> new (the shooter only after a bounce); the tank reached first
        #    takes the hit, and a shell that hits stops
        he, ue = _segment_hits(p, new, enemy, cfg.tank_radius)
        hs, us = _segment_hits(p, new, me, cfg.tank_radius)
        he, hs = he & active, hs & active & (bounces >= 1)
        hit_enemy |= he & (~hs | (ue <= us))
        hit_self |= hs & (~he | (us < ue))
        active &= ~(he | hs)
        # 2. wall bounces and the bounce limit, as in physics.step_shells
        in_wall = cell_is_wall(s.walls, new[..., 0], new[..., 1]) & active
        wx = cell_is_wall(s.walls, new[..., 0], p[..., 1])
        wy = cell_is_wall(s.walls, p[..., 0], new[..., 1])
        corner = ~wx & ~wy
        flip_x, flip_y = in_wall & (wx | corner), in_wall & (wy | corner)
        v = v * torch.stack([1.0 - 2.0 * flip_x.float(), 1.0 - 2.0 * flip_y.float()], dim=-1)
        bounces += in_wall.long()
        p = torch.where((in_wall | ~active).unsqueeze(-1), p, new)
        active &= bounces <= cfg.shell_max_bounces
        if step % 20 == 19 and not bool(active.any()):  # rare host sync: cheap early exit
            break
    return torch.cat([hit_enemy.float(), hit_self.float()], dim=-1)
