"""Procedural arena maps: four symmetric families and the train/val/test map bank.

Grids are uint8 ``[16, 16]`` arrays indexed ``grid[ix, iy]`` with 1 = wall. Every map has
border walls, 180-degree rotational symmetry (fair spawns), and 4-connected free space.
``carom-make-maps`` builds the bank once (``data/maps/maps_v1.npz``, described in the README
there); training and evaluation read its splits with ``load_maps``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import hashlib
import json
import logging
import os
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

FAMILIES_TRAIN: tuple[str, ...] = ("blocks", "rooms", "pillars")
FAMILY_OOD = "mazes"  # held out of research training: the out-of-distribution test split
FAMILY_NAMES: tuple[str, ...] = (*FAMILIES_TRAIN, FAMILY_OOD)  # family id = index here
SPLITS: tuple[str, ...] = ("train", "val", "test_id", "test_ood")
DEFAULT_MAP_PATH = Path(
    os.environ.get(  # the CAROM_MAPS environment variable overrides the shipped bank
        "CAROM_MAPS",
        Path(__file__).resolve().parents[3] / "data" / "maps" / "maps_v1.npz",
    )
)
DEFAULT_MAZE_TRAIN_PATH = DEFAULT_MAP_PATH.with_name("maze_train.npz")
_TRAIN_FRAC_RANGE = (0.28, 0.45)  # wall fraction allowed for the training families


def is_symmetric(grid: np.ndarray) -> bool:
    """True if the grid equals its 180-degree rotation."""
    return bool(np.array_equal(grid, np.rot90(grid, 2)))


def is_connected(grid: np.ndarray) -> bool:
    """True if all free cells form one 4-connected component."""
    free = np.argwhere(grid == 0)
    if len(free) == 0:
        return False
    # Breadth-first search from the first free cell (no bounds checks: expects border walls).
    seen = np.zeros_like(grid, dtype=bool)
    start = tuple(free[0])
    seen[start] = True
    queue = deque([start])
    count = 1
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if grid[nx, ny] == 0 and not seen[nx, ny]:
                seen[nx, ny] = True
                count += 1
                queue.append((nx, ny))
    return count == len(free)


def wall_fraction(grid: np.ndarray) -> float:
    """Fraction of cells that are walls (border included)."""
    return float(grid.mean())


def _empty(size: int) -> np.ndarray:
    """A ``size x size`` grid with only the border walls."""
    grid = np.zeros((size, size), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    return grid


def _mirror_or(grid: np.ndarray) -> np.ndarray:
    """The grid united with its 180-degree rotation (a symmetric map)."""
    return np.maximum(grid, np.rot90(grid, 2)).astype(np.uint8)


def _blocks(rng: np.random.Generator, size: int) -> np.ndarray:
    """2-5 random rectangles of 1-3 by 1-4 cells (either orientation), mirrored."""
    grid = _empty(size)
    for _ in range(rng.integers(2, 6)):
        w, h = rng.integers(1, 4), rng.integers(1, 5)
        if rng.random() < 0.5:
            w, h = h, w
        # corner inside the border, so that x + w <= size - 1 and y + h <= size - 1
        x, y = rng.integers(1, size - 1 - w + 1), rng.integers(1, size - 1 - h + 1)
        grid[x : x + w, y : y + h] = 1
    return _mirror_or(grid)


def _wall_line(grid: np.ndarray, rng: np.random.Generator, pos: int, axis: int) -> None:
    """Add an interior wall line at index ``pos`` along ``axis``, with 2-3 two-cell doors."""
    size = grid.shape[0]
    line = np.ones(size - 2, dtype=np.uint8)
    for _ in range(rng.integers(2, 4)):
        start = rng.integers(0, size - 3)
        line[start : start + 2] = 0
    if axis == 0:
        grid[pos, 1:-1] = np.maximum(grid[pos, 1:-1], line)
    else:
        grid[1:-1, pos] = np.maximum(grid[1:-1, pos], line)


def _rooms(rng: np.random.Generator, size: int) -> np.ndarray:
    """A wall line at x = 4..6 (with probability 0.6 also one at y = 4..6), doors, mirrored."""
    grid = _empty(size)
    _wall_line(grid, rng, int(rng.integers(4, 7)), axis=0)
    if rng.random() < 0.6:
        _wall_line(grid, rng, int(rng.integers(4, 7)), axis=1)
    sym = _mirror_or(grid)
    # Mirroring can close doors; reopen symmetric door pairs until connected.
    for _ in range(20):
        if is_connected(sym):
            break
        walls = np.argwhere(sym[1:-1, 1:-1] == 1) + 1
        x, y = walls[rng.integers(len(walls))]
        sym[x, y] = sym[size - 1 - x, size - 1 - y] = 0
    return sym


def _far_from_all(x: int, y: int, cells: list[tuple[int, int]]) -> bool:
    """True if cell (x, y) is 2+ cells (Chebyshev distance) from every cell in ``cells``."""
    for px, py in cells:
        if max(abs(x - px), abs(y - py)) < 2:
            return False
    return True


def _pillars(rng: np.random.Generator, size: int) -> np.ndarray:
    """6-12 single-cell pillars placed in mirrored pairs, none touching (even diagonally)."""
    grid = _empty(size)
    placed: list[tuple[int, int]] = []
    target = int(rng.integers(6, 13))
    for _ in range(200):  # at most 200 tries
        if len(placed) >= target:
            break
        x, y = int(rng.integers(2, size - 2)), int(rng.integers(2, size - 2))
        mirror_x, mirror_y = size - 1 - x, size - 1 - y
        # the new pillar must be 2+ cells (Chebyshev) from every pillar and from its mirror
        others = placed
        if (x, y) != (mirror_x, mirror_y):
            others = placed + [(mirror_x, mirror_y)]
        if _far_from_all(x, y, others):
            placed.extend([(x, y), (mirror_x, mirror_y)])
    for x, y in placed:
        grid[x, y] = 1
    return grid


def _open_door(grid: np.ndarray, a1: int, b1: int, a2: int, b2: int) -> None:
    """Open the 2-cell door between neighbouring maze rooms (a1, b1) and (a2, b2)."""
    if a1 != a2:  # passage through vertical wall line
        wx = 3 * max(a1, a2)
        grid[wx, 3 * b1 + 1 : 3 * b1 + 3] = 0
    else:
        wy = 3 * max(b1, b2)
        grid[3 * a1 + 1 : 3 * a1 + 3, wy] = 0


def _unvisited_neighbours(visited: np.ndarray, a: int, b: int) -> list[tuple[int, int]]:
    """The rooms next to room (a, b) that the maze search has not visited yet."""
    rooms = visited.shape[0]
    options: list[tuple[int, int]] = []
    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        na, nb = a + da, b + db
        if 0 <= na < rooms and 0 <= nb < rooms and not visited[na, nb]:
            options.append((na, nb))
    return options


def _mazes(rng: np.random.Generator, size: int) -> np.ndarray:
    """Lattice maze with 2-wide corridors; wall lines at coordinates divisible by 3.

    Lines at 0, 3, ..., 15 map onto themselves under 180-degree rotation, so the
    union of a random perfect maze and its rotation stays symmetric and connected.
    """
    rooms = (size - 1) // 3  # rooms per side (2 x 2 cells between the wall lines)
    grid = _empty(size)
    for k in range(0, size, 3):
        grid[k, :] = 1
        grid[:, k] = 1
    # 1. random depth-first search over the rooms: its tree of passages is a perfect maze
    visited = np.zeros((rooms, rooms), dtype=bool)
    stack = [(int(rng.integers(rooms)), int(rng.integers(rooms)))]
    visited[stack[0]] = True
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    while stack:
        a, b = stack[-1]
        options = _unvisited_neighbours(visited, a, b)
        if not options:
            stack.pop()  # dead end: backtrack
            continue
        next_room = options[int(rng.integers(len(options)))]
        visited[next_room] = True
        edges.append(((a, b), next_room))
        stack.append(next_room)
    # 2. open a 2-cell door for every passage and for its 180-degree rotated copy
    last = rooms - 1
    for edge in edges:
        a, b = edge[0]
        c, d = edge[1]
        _open_door(grid, a, b, c, d)
        _open_door(grid, last - a, last - b, last - c, last - d)
    return grid


_GENERATORS: dict[str, Callable[[np.random.Generator, int], np.ndarray]] = {
    "blocks": _blocks,
    "rooms": _rooms,
    "pillars": _pillars,
    "mazes": _mazes,
}


def _spawn_feasible(grid: np.ndarray, min_dist: float = 6.0) -> bool:
    """True if some free cell is at least ``min_dist`` from its 180-degree rotated twin."""
    free = np.argwhere(grid == 0) + 0.5  # cell centres
    if len(free) == 0:
        return False
    dist = 2.0 * np.linalg.norm(free - grid.shape[0] / 2.0, axis=1)  # cell to rotated twin
    return bool((dist >= min_dist).any())


def _valid(grid: np.ndarray, family: str) -> bool:
    """Symmetric, connected, with a fair spawn pair; training families also need a wall
    fraction inside ``_TRAIN_FRAC_RANGE``."""
    if not (is_symmetric(grid) and is_connected(grid) and _spawn_feasible(grid)):
        return False
    if family in FAMILIES_TRAIN:
        lo, hi = _TRAIN_FRAC_RANGE
        return lo <= wall_fraction(grid) <= hi
    return True


def generate_map(family: str, rng: np.random.Generator, size: int = 16) -> np.ndarray:
    """Sample one valid map of the given family (rejection sampling)."""
    if family not in _GENERATORS:
        raise ValueError(f"unknown map family {family!r}; choose from {FAMILY_NAMES}")
    for _ in range(10_000):
        grid = _GENERATORS[family](rng, size)
        if _valid(grid, family):
            return grid
    raise RuntimeError(f"could not generate a valid {family} map")


def _unique_maps(family: str, n: int, rng: np.random.Generator, seen: set[bytes]) -> list:
    """``n`` maps of ``family`` that are not in ``seen``; adds them to ``seen``."""
    out: list[np.ndarray] = []
    while len(out) < n:
        grid = generate_map(family, rng)
        key = grid.tobytes()
        if key not in seen:
            seen.add(key)
            out.append(grid)
    return out


def _even_split(total: int, parts: int) -> list[int]:
    """``total`` in ``parts`` near-equal counts (the first ``total % parts`` get one more)."""
    counts = []
    for i in range(parts):
        if i < total % parts:
            counts.append(total // parts + 1)
        else:
            counts.append(total // parts)
    return counts


def build_map_bank(seed: int = 0, n_id: int = 25_000, n_ood: int = 2_500) -> dict[str, np.ndarray]:
    """Generate the deduplicated map bank.

    Args:
        seed: Seed of the one NumPy generator that draws every map and shuffle.
        n_id: Maps of the training families, split 80/10/10 into train/val/test_id with the
            families balanced (within 1) in each split.
        n_ood: Maze maps (test_ood).

    Returns:
        Per split, the maps ``[n, 16, 16]`` (uint8) and ``{split}_family``, each map's
        family id (index into ``FAMILY_NAMES``).
    """
    rng = np.random.default_rng(seed)
    seen: set[bytes] = set()
    # 1. maps per split, then per family within each split
    split_totals = {"train": int(n_id * 0.8), "val": int(n_id * 0.1)}
    split_totals["test_id"] = n_id - split_totals["train"] - split_totals["val"]
    per_family: dict[str, list[int]] = {}
    for split, split_total in split_totals.items():
        per_family[split] = _even_split(split_total, len(FAMILIES_TRAIN))
    bank: dict[str, list] = {}
    family_ids: dict[str, list] = {}
    for split in SPLITS:
        bank[split] = []
        family_ids[split] = []
    # 2. per training family: one batch of unique maps, dealt out to train, val and test_id
    for family_id, family in enumerate(FAMILIES_TRAIN):
        # Rotate the remainder so no family always gets the extra map.
        need: dict[str, int] = {}
        for j, split in enumerate(split_totals):
            need[split] = per_family[split][(family_id + j) % 3]
        grids = _unique_maps(family, sum(need.values()), rng, seen)
        start = 0
        for split, count in need.items():
            bank[split].extend(grids[start : start + count])
            family_ids[split].extend([family_id] * count)
            start += count
    # 3. the held-out maze family
    bank["test_ood"] = _unique_maps(FAMILY_OOD, n_ood, rng, seen)
    family_ids["test_ood"] = [FAMILY_NAMES.index(FAMILY_OOD)] * n_ood
    # 4. shuffle each split, keeping maps and family ids aligned
    out: dict[str, np.ndarray] = {}
    for split in SPLITS:
        order = rng.permutation(len(bank[split]))
        out[split] = np.stack(bank[split])[order].astype(np.uint8)
        out[f"{split}_family"] = np.asarray(family_ids[split], dtype=np.uint8)[order]
    return out


def build_extra_mazes(seed: int, n: int, exclude: set[bytes]) -> np.ndarray:
    """Maze maps for training the showcase champions, disjoint from ``exclude``
    (pass every map in the bank, so held-out test_ood mazes stay unseen)."""
    rng = np.random.default_rng(seed)
    return np.stack(_unique_maps(FAMILY_OOD, n, rng, set(exclude))).astype(np.uint8)


def save_map_bank(bank: dict[str, np.ndarray], path: Path) -> dict[str, str]:
    """Write the bank as a compressed npz; return per-split sha256 checksums."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **bank)  # type: ignore[arg-type]
    checksums = {}
    for split in SPLITS:
        checksums[split] = hashlib.sha256(bank[split].tobytes()).hexdigest()
    return checksums


def write_checksums(checksums: dict[str, str], path: Path) -> None:
    """Write checksums JSON next to the bank."""
    path.write_text(json.dumps(checksums, indent=2) + "\n")


def load_maps(
    split: str,
    families: Sequence[str] | None = None,
    path: Path = DEFAULT_MAP_PATH,
    maze_train_path: Path = DEFAULT_MAZE_TRAIN_PATH,
) -> torch.Tensor:
    """Load one split as a uint8 tensor ``[n, 16, 16]``, optionally filtered by family.

    Asking for ``mazes`` in the train split adds the extra maze-training maps (used only
    by the showcase champions); research runs never request it.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS}")
    with np.load(path) as bank:
        grids, fam = bank[split], bank[f"{split}_family"]
    if families is not None:
        wanted_ids = []
        for family in families:
            wanted_ids.append(FAMILY_NAMES.index(family))
        keep = np.isin(fam, wanted_ids)
        grids = grids[keep]
        if split == "train" and FAMILY_OOD in families:
            with np.load(maze_train_path) as extra:
                grids = np.concatenate([grids, extra["train"]])
    if len(grids) == 0:
        raise ValueError(f"no maps in split {split!r} for families {families}")
    return torch.from_numpy(np.ascontiguousarray(grids))
