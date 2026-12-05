"""Grid shortest-path navigation (the classical motion-planning baseline) for the scripted
bots: a breadth-first-search distance field computed for all arenas at once."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch


def distance_field(walls: torch.Tensor, target: torch.Tensor, iters: int = 128) -> torch.Tensor:
    """4-connected BFS distances to ``target`` cells via repeated min-plus relaxation.

    ``walls``: bool ``[n, G, G]``; ``target``: long ``[n, 2]`` (ix, iy).
    Returns float ``[n, G, G]`` with ``inf`` for walls and unreachable cells.
    """
    n, g, _ = walls.shape
    inf = torch.tensor(math.inf, device=walls.device)
    dist = torch.full((n, g, g), math.inf, device=walls.device)
    dist[torch.arange(n, device=walls.device), target[:, 0], target[:, 1]] = 0.0
    dist = torch.where(walls, inf, dist)
    for i in range(iters):
        # 1. smallest distance among the 4 neighbours of every cell (inf outside the grid)
        padded = torch.nn.functional.pad(dist, (1, 1, 1, 1), value=math.inf)
        neighbour_min = torch.minimum(
            torch.minimum(padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]),
            torch.minimum(padded[:, 1:-1, :-2], padded[:, 1:-1, 2:]),
        )
        # 2. relax: d(cell) = min(d(cell), 1 + min over neighbours); walls stay inf
        relaxed = torch.where(walls, inf, torch.minimum(dist, neighbour_min + 1.0))
        # 3. every 16 steps, stop early once nothing changes
        if i % 16 == 15 and torch.equal(relaxed, dist):
            break
        dist = relaxed
    return dist


def next_waypoint(field: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Centre of the 4-neighbour of ``cell`` with the lowest distance -> ``[n, 2]``.

    Stays in place when already at the minimum (target reached or unreachable).
    """
    n, g, _ = field.shape
    rows = torch.arange(n, device=field.device)
    offsets = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], device=field.device)
    candidates = (cell.unsqueeze(1) + offsets.unsqueeze(0)).clamp(0, g - 1)  # [n, 5, 2]
    values = field[rows.unsqueeze(1), candidates[..., 0], candidates[..., 1]]
    best = candidates[rows, values.argmin(1)]
    return best.float() + 0.5
