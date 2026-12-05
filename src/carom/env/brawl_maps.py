"""Arena v2 maps ("brawl"): 33 x 33 m lattice mazes with loops and open plazas, sized for up
to seven tanks.

A lattice like the ``mazes`` family's but coarser: wall lines every ``SPACING`` = 4 cells, so
corridors are 3 m wide instead of 2, on an 8 x 8 grid of rooms. A random perfect maze gets a
fixed number of extra passages, which make loops so that chases can circle instead of ending
in dead ends, and two to four 2 x 2 room blocks are opened into plazas where several tanks
can meet. Spawns in a free-for-all are random, so these maps are not made symmetric.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import hashlib
import logging
from pathlib import Path

import numpy as np

from carom.env.maps import DEFAULT_MAP_PATH, SPLITS, is_connected

logger = logging.getLogger(__name__)

SPACING = 4  # lattice period in cells: corridors are SPACING - 1 metres wide
ROOMS = 8  # rooms per side
BRAWL_SIZE = SPACING * ROOMS + 1  # 33
BRAWL_MAP_PATH = DEFAULT_MAP_PATH.with_name("brawl_v1.npz")
BRAWL_SEED = 2026  # the seed that built BRAWL_MAP_PATH
EXTRA_PASSAGES = 16  # passages beyond a spanning tree (each one closes a loop)
PLAZAS = (2, 4)  # inclusive range of 2 x 2 room blocks opened per map
WALL_FRACTION = (0.18, 0.32)  # accepted range of the share of wall cells

Room = tuple[int, int]


def _lattice(size: int) -> np.ndarray:
    """A ``size`` x ``size`` grid with a wall line every ``SPACING`` cells: all rooms closed."""
    if (size - 1) % SPACING:
        raise ValueError(f"brawl maps need size = {SPACING}k + 1, got {size}")
    grid = np.zeros((size, size), dtype=np.uint8)
    grid[::SPACING, :] = 1
    grid[:, ::SPACING] = 1
    return grid


def _pairs(rooms: int) -> list[tuple[Room, Room]]:
    """Every pair of adjacent rooms."""
    pairs: list[tuple[Room, Room]] = []
    for a in range(rooms):
        for b in range(rooms):
            if a + 1 < rooms:
                pairs.append(((a, b), (a + 1, b)))
            if b + 1 < rooms:
                pairs.append(((a, b), (a, b + 1)))
    return pairs


def _gap(grid: np.ndarray, a: Room, b: Room) -> np.ndarray:
    """View of the ``SPACING - 1`` wall cells between adjacent rooms ``a`` and ``b``."""
    p, q = a
    r, s = b
    k = SPACING
    if p != r:
        return grid[k * max(p, r), k * q + 1 : k * q + k]
    return grid[k * p + 1 : k * p + k, k * max(q, s)]


def _is_open(grid: np.ndarray, a: Room, b: Room) -> bool:
    """Whether the wall between adjacent rooms ``a`` and ``b`` is fully open."""
    return not _gap(grid, a, b).any()


def _block(x: int, y: int) -> tuple[tuple[Room, Room], ...]:
    """The four inner passages of the 2 x 2 room block with corner room ``(x, y)``."""
    return (((x, y), (x + 1, y)), ((x, y + 1), (x + 1, y + 1)),
            ((x, y), (x, y + 1)), ((x + 1, y), (x + 1, y + 1)))


def _unvisited_neighbours(visited: np.ndarray, a: int, b: int) -> list[Room]:
    """The rooms next to room ``(a, b)`` that the maze search has not visited yet."""
    rooms = len(visited)
    options: list[Room] = []
    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= a + da < rooms and 0 <= b + db < rooms and not visited[a + da, b + db]:
            options.append((a + da, b + db))
    return options


def _perfect_maze(grid: np.ndarray, rng: np.random.Generator, rooms: int) -> None:
    """Carve a perfect maze (exactly one path between any two rooms) with a randomized
    depth-first search: from the room on top of the stack, open the wall to a random
    unvisited neighbour and go there; backtrack when there is none."""
    visited = np.zeros((rooms, rooms), dtype=bool)
    stack = [(int(rng.integers(rooms)), int(rng.integers(rooms)))]
    visited[stack[0]] = True
    while stack:
        a, b = stack[-1]
        options = _unvisited_neighbours(visited, a, b)
        if not options:
            stack.pop()
            continue
        next_room = options[int(rng.integers(len(options)))]
        visited[next_room] = True
        _gap(grid, (a, b), next_room)[:] = 0
        stack.append(next_room)


def _sample(rng: np.random.Generator, size: int) -> np.ndarray:
    """One candidate map (not yet checked for connectivity or wall fraction)."""
    grid = _lattice(size)
    rooms = (size - 1) // SPACING
    # 1. a perfect maze over the rooms
    _perfect_maze(grid, rng, rooms)
    # 2. open EXTRA_PASSAGES random closed walls: each one closes a loop
    closed: list[tuple[Room, Room]] = []
    for pair in _pairs(rooms):
        if not _is_open(grid, *pair):
            closed.append(pair)
    for i in rng.permutation(len(closed))[:EXTRA_PASSAGES]:
        _gap(grid, *closed[i])[:] = 0
    # 3. plazas: open every inner wall of a few random 2 x 2 room blocks
    for _ in range(int(rng.integers(PLAZAS[0], PLAZAS[1] + 1))):
        x, y = int(rng.integers(rooms - 1)), int(rng.integers(rooms - 1))
        for pair in _block(x, y):
            _gap(grid, *pair)[:] = 0
        grid[SPACING * (x + 1), SPACING * (y + 1)] = 0  # the post in the middle of the block
    return grid


def generate_brawl(rng: np.random.Generator, size: int = BRAWL_SIZE) -> np.ndarray:
    """One valid brawl map (connected, wall fraction in ``WALL_FRACTION``), redrawing
    candidates until one passes."""
    lo, hi = WALL_FRACTION
    for _ in range(1000):
        grid = _sample(rng, size)
        if is_connected(grid) and lo <= grid.mean() <= hi:
            return grid
    raise RuntimeError("could not generate a valid brawl map")


def build_brawl_bank(seed: int = BRAWL_SEED, n_train: int = 4000, n_val: int = 400,
                     n_test: int = 400) -> dict[str, np.ndarray]:
    """Deduplicated brawl maps split into train / val / test. ``test_ood`` repeats the test
    set so that every split name in ``SPLITS`` loads (there is one held-out set). The
    default seed rebuilds the shipped bank, ``BRAWL_MAP_PATH``, exactly."""
    rng = np.random.default_rng(seed)
    seen: set[bytes] = set()
    maps: list[np.ndarray] = []
    while len(maps) < n_train + n_val + n_test:
        grid = generate_brawl(rng)
        if grid.tobytes() not in seen:
            seen.add(grid.tobytes())
            maps.append(grid)
    stack = np.stack(maps).astype(np.uint8)
    parts = {"train": stack[:n_train], "val": stack[n_train:n_train + n_val],
             "test_id": stack[n_train + n_val:]}
    parts["test_ood"] = parts["test_id"]
    bank: dict[str, np.ndarray] = {}
    for split in SPLITS:
        bank[split] = parts[split]
        bank[f"{split}_family"] = np.zeros(len(parts[split]), dtype=np.uint8)
    return bank


def save_brawl_bank(bank: dict[str, np.ndarray], path: Path = BRAWL_MAP_PATH) -> str:
    """Write the bank as a compressed npz; return the sha256 of the training maps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **bank)  # type: ignore[arg-type]
    logger.info("wrote %s", path)
    return hashlib.sha256(bank["train"].tobytes()).hexdigest()
