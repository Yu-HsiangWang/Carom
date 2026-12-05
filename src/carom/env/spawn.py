"""Fair, 180-degree-symmetric spawn sampling: tank 1 mirrors tank 0 through the map centre."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch

from carom.env.config import EnvConfig

_CANDIDATES = 32


def sample_spawns(
    walls: torch.Tensor, cfg: EnvConfig, gen: torch.Generator | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample spawns for ``n`` arenas: tank 1 is tank 0 rotated 180 degrees about the
    arena centre, so both sides face mirror-image situations.

    Tank 0 takes the first of ``_CANDIDATES`` random free cells whose rotated partner
    is free and at least ``spawn_min_dist`` away (the farthest candidate otherwise).
    Returns ``pos [n, 2, 2]`` (cell centres) and ``heading [n, 2]``.
    """
    n, g, _ = walls.shape
    device = walls.device
    # 1. random scores rank the cells, free cells first (walls score -1)
    flat = walls.reshape(n, g * g)
    scores = torch.rand(n, g * g, generator=gen, device=device)
    scores = scores.masked_fill(flat, -1.0)
    cand = scores.topk(_CANDIDATES, dim=1).indices  # [n, K]
    ix, iy = cand // g, cand % g
    # 2. a candidate needs a free 180-degree partner cell far enough away
    free = ~flat.gather(1, cand)
    partner_free = ~flat.gather(1, (g - 1 - ix) * g + (g - 1 - iy))
    c = torch.stack([ix.float() + 0.5, iy.float() + 0.5], dim=-1)  # cell centres
    dist = 2.0 * (c - g / 2.0).norm(dim=-1)  # distance to the partner cell
    ok = free & partner_free & (dist >= cfg.spawn_min_dist)
    fallback_score = torch.where(free & partner_free, dist, torch.full_like(dist, -1.0))
    pick = torch.where(ok.any(1), ok.float().argmax(1), fallback_score.argmax(1))
    p0 = c[torch.arange(n, device=device), pick]
    pos = torch.stack([p0, g - p0], dim=1)
    # 3. a random heading for tank 0; tank 1 faces the opposite way (h0 + pi, wrapped)
    h0 = torch.rand(n, generator=gen, device=device) * 2 * math.pi - math.pi
    h1 = torch.remainder(h0 + 2 * math.pi, 2 * math.pi) - math.pi
    return pos, torch.stack([h0, h1], dim=1)
