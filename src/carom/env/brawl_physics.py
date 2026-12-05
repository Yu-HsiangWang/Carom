"""Physics for Arena v2: K tanks per arena, batched over N arenas.

``physics.py`` already drives, turns and fires any number of tanks, but its tank-tank
separation and shell stepping are written for duels. These versions handle K tanks and report
a who-hit-whom matrix instead of applying damage, so that ``BrawlArena`` can let a shield
absorb a hit and credit kills.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass

import torch

from carom.env.config import EnvConfig
from carom.env.physics import cell_is_wall
from carom.env.state import ArenaState


@dataclass
class HitEvents:
    """Hits during one or more physics steps, ``[N, K_shooter, K_target]``."""

    hits: torch.Tensor  # i64: shells of the shooter that hit the target
    ricochet: torch.Tensor  # i64: of those, shells that had bounced off a wall
    env: torch.Tensor  # i64 [N, K_target]: dodge-drill shells that hit (nobody's credit)

    @classmethod
    def zeros(cls, n: int, k: int, device: torch.device | str) -> "HitEvents":
        """No hits."""
        z = torch.zeros(n, k, k, dtype=torch.long, device=device)
        return cls(z, z.clone(), torch.zeros(n, k, dtype=torch.long, device=device))

    def add_(self, other: "HitEvents") -> "HitEvents":
        """Accumulate ``other`` in place."""
        self.hits.add_(other.hits)
        self.ricochet.add_(other.ricochet)
        self.env.add_(other.env)
        return self


def separate_tanks_k(s: ArenaState, cfg: EnvConfig) -> None:
    """Push overlapping living tanks apart: each tank moves away from every tank it overlaps
    by half the overlap (summed over pairs)."""
    delta = s.pos.unsqueeze(1) - s.pos.unsqueeze(2)  # [N, i, j, 2]: pos[j] - pos[i]
    dist = delta.norm(dim=-1)
    alive = s.alive
    k = s.pos.shape[1]
    pair = alive.unsqueeze(2) & alive.unsqueeze(1) & ~torch.eye(k, dtype=torch.bool,
                                                                device=s.pos.device)
    # Overlap of two tank circles: 2r - distance between the centres (0 if they do not touch).
    overlap = torch.where(pair, (2 * cfg.tank_radius - dist).clamp(min=0.0),
                          torch.zeros_like(dist))
    if not bool((overlap > 0).any()):
        return
    normal = delta / dist.clamp(min=1e-6).unsqueeze(-1)  # unit vector from tank i to tank j
    # Exactly coincident tanks: separate along +x (lower index moves left).
    same = (dist <= 1e-6) & pair
    upper = torch.triu(torch.ones(k, k, dtype=torch.bool, device=s.pos.device), 1)
    fallback = torch.where(upper, 1.0, -1.0).unsqueeze(-1) * torch.tensor(
        [1.0, 0.0], device=s.pos.device)
    normal = torch.where(same.unsqueeze(-1), fallback.expand_as(normal), normal)
    s.pos.sub_((0.5 * overlap.unsqueeze(-1) * normal).sum(dim=2))


def _segment_u(prev: torch.Tensor, new: torch.Tensor, centre: torch.Tensor, r: float
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """For shell segments ``[N, K, S, 1, 2]`` and tank centres ``[N, 1, 1, K, 2]``: whether
    the segment passes within ``r`` of the centre, and how far along it the closest point is."""
    seg = new - prev
    # Closest point to the centre on the segment: prev + u * seg, with u clamped to [0, 1].
    u = ((centre - prev) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)
    u = u.clamp(0.0, 1.0)
    closest = prev + u.unsqueeze(-1) * seg
    return (centre - closest).norm(dim=-1) < r, u


def step_shells_k(s: ArenaState, cfg: EnvConfig, dt: float,
                  drill: torch.Tensor | None = None) -> HitEvents:
    """Move every shell one physics step: tank hits first, then wall bounces, then expiry.

    A shell hits the first living tank along its path, and its own tank only after a bounce.

    Args:
        s: Arena state; shells move in place.
        cfg: Environment rules.
        dt: Physics step in seconds.
        drill: Optional bool ``[N, K, S]`` marking dodge-drill shells. A tank carrying them
            sees them as its own, so they reach it only after a bounce; their hits go to
            ``HitEvents.env`` instead of the carrier, and their flags clear when they end.

    Returns:
        This step's hits.
    """
    n, k, _ = s.shell_active.shape
    dev = s.pos.device
    active = s.shell_active.clone()
    prev = s.shell_pos
    new = prev + s.shell_vel * dt
    # 1. which tanks each shell path touches, and how far along it: [N, K_owner, S, K_target]
    hit, u = _segment_u(prev.unsqueeze(3), new.unsqueeze(3), s.pos.view(n, 1, 1, k, 2),
                        cfg.tank_radius)
    owner = torch.arange(k, device=dev).view(1, k, 1, 1)
    target = torch.arange(k, device=dev).view(1, 1, 1, k)
    allowed = (owner != target) | (s.shell_bounces >= 1).unsqueeze(-1)
    hit &= active.unsqueeze(-1) & allowed & s.alive.view(n, 1, 1, k)
    # 2. the first tank along the path takes the hit
    u = torch.where(hit, u, torch.full_like(u, 2.0))
    first = u.argmin(dim=-1)  # [N, K, S]
    any_hit = hit.any(-1)
    first_hit = torch.nn.functional.one_hot(first, k).bool() & any_hit.unsqueeze(-1)
    bounced = (s.shell_bounces >= 1).unsqueeze(-1)
    # 3. count hits per (shooter, target); hits by drill shells are credited to nobody
    if drill is None:
        events = HitEvents(first_hit.sum(2), (first_hit & bounced).sum(2),
                           torch.zeros(n, k, dtype=torch.long, device=dev))
    else:
        is_drill = drill.unsqueeze(-1)
        credited = first_hit & ~is_drill
        events = HitEvents(credited.sum(2), (credited & bounced).sum(2),
                           (first_hit & is_drill).sum(dim=(1, 2)))
    active &= ~any_hit
    # 4. a shell that would enter a wall cell stays where it is and reflects: flip vx if
    #    moving along x alone hits the wall, vy if moving along y alone does, both at a corner
    in_wall = cell_is_wall(s.walls, new[..., 0], new[..., 1]) & active
    wall_x = cell_is_wall(s.walls, new[..., 0], prev[..., 1])
    wall_y = cell_is_wall(s.walls, prev[..., 0], new[..., 1])
    corner = ~wall_x & ~wall_y
    flip_x = in_wall & (wall_x | corner)
    flip_y = in_wall & (wall_y | corner)
    sign = torch.stack([1.0 - 2.0 * flip_x.float(), 1.0 - 2.0 * flip_y.float()], dim=-1)
    s.shell_vel.mul_(sign)
    s.shell_bounces.add_(in_wall.long())
    s.shell_pos.copy_(torch.where((in_wall | ~active).unsqueeze(-1), prev, new))
    s.shell_age.add_(dt * active.float())
    # 5. expiry: too many bounces or too old
    active &= (s.shell_bounces <= cfg.shell_max_bounces) & (s.shell_age <= cfg.shell_lifetime)
    s.shell_active.copy_(active)
    if drill is not None:
        drill &= active
    return events
