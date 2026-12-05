"""Maps drawn by the viewer in the web app's map editor.

A map travels as one string of ``size * size`` characters, ``'1'`` for a wall and ``'0'`` for
open floor, ordered like the ``walls`` list the client draws: ``grid[ix][iy]`` with ``ix`` the
outer index. The server checks every drawn map before a match starts on it:

- the size matches the match's rules (16 m for classic and Arena v1, 33 m for Arena v2);
- the border is wall (the editor keeps it so; a string that doesn't is refused);
- the open floor is one 4-connected region, so no tank spawns sealed off;
- duels under classic or Arena v1 rules place tank 1 at tank 0's 180-degree rotation
  (``env/spawn.py``), so those maps must be 180-degree symmetric and have a free cell pair at
  least ``spawn_min_dist`` apart; Arena v2 spawns anywhere, so its maps need not be symmetric
  but need enough floor for seven tanks.
"""
# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
# later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Sequence

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.env.maps import is_connected, is_symmetric

MIN_FREE_FRACTION = 0.25   # less open floor than this leaves no room to fight
MAX_FREE_FRACTION = 0.95   # an empty box is allowed (the border alone is ~0.12 of a 33 m map)


def encode_grid(grid: np.ndarray | torch.Tensor | Sequence[Sequence[int]]) -> str:
    """The editor's string form of a ``[size, size]`` 0/1 grid."""
    arr = np.asarray(grid, dtype=np.uint8)
    cells = []
    for v in arr.reshape(-1):
        cells.append("1" if v else "0")
    return "".join(cells)


def decode_grid(text: str, size: int) -> np.ndarray:
    """Parse the editor's string; raises ``ValueError`` with a message for the viewer."""
    text = text.strip()
    if len(text) != size * size:
        raise ValueError(f"this match needs a {size} x {size} map, but the drawn map has "
                         f"{len(text)} cells; redraw it at this size")
    if set(text) - {"0", "1"}:
        raise ValueError("a map may only contain walls (1) and floor (0)")
    return np.frombuffer(text.encode(), dtype=np.uint8).reshape(size, size) - ord("0")


def map_rules(cfg: EnvConfig) -> dict[str, object]:
    """What the editor needs for a rule set: the map size and whether it must be symmetric."""
    return {"size": cfg.grid_size, "symmetric": not cfg.items}


def map_problems(grid: np.ndarray, cfg: EnvConfig) -> list[str]:
    """Why ``grid`` can't host a match under ``cfg``'s rules (empty when it can)."""
    size = cfg.grid_size
    if grid.shape != (size, size):
        return [f"the map must be {size} x {size}"]
    problems = []
    border = np.concatenate([grid[0], grid[-1], grid[:, 0], grid[:, -1]])
    if not border.all():
        problems.append("the outer border must be wall")
    free = float((grid == 0).mean())
    if free < MIN_FREE_FRACTION:
        problems.append(f"too little open floor ({free:.0%}; at least "
                        f"{MIN_FREE_FRACTION:.0%} is needed)")
    elif free > MAX_FREE_FRACTION:
        problems.append("the map is all floor")
    if (grid == 0).any() and not is_connected(grid):
        problems.append("some open floor is sealed off from the rest: every open cell must be "
                        "reachable")
    if map_rules(cfg)["symmetric"]:
        if not is_symmetric(grid):
            problems.append("duels under these rules spawn the tanks mirror-image, so the map "
                            "must look the same turned 180 degrees (keep Mirror on)")
        elif not _mirror_spawn(grid, cfg.spawn_min_dist):
            problems.append("no spawn far enough from its mirror image: open up floor away "
                            "from the centre")
    return problems


def _mirror_spawn(grid: np.ndarray, min_dist: float) -> bool:
    """Is there a free cell whose 180-degree partner is free and ``min_dist`` away?"""
    size = grid.shape[0]
    ix, iy = np.nonzero(grid == 0)
    partner = grid[size - 1 - ix, size - 1 - iy] == 0
    # A cell and its partner sit on opposite sides of the map centre, so they are twice the
    # cell centre's distance from it apart.
    dist = 2.0 * np.hypot(ix + 0.5 - size / 2.0, iy + 0.5 - size / 2.0)
    return bool((partner & (dist >= min_dist)).any())


def custom_map(text: str, cfg: EnvConfig) -> torch.Tensor:
    """A checked map as the ``[1, size, size]`` uint8 tensor the sessions take; raises
    ``ValueError`` naming every problem."""
    grid = decode_grid(text, cfg.grid_size)
    problems = map_problems(grid, cfg)
    if problems:
        raise ValueError("can't play on this map: " + "; ".join(problems))
    return torch.from_numpy(np.ascontiguousarray(grid)).unsqueeze(0)
