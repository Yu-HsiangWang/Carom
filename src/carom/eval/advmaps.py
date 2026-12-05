"""Adversarial maps: search for the map on which a policy plays worst.

The exploiter test and the stress test look for a policy's blind spots with an *opponent*
trained against it; the adversarial-map search holds the opponents fixed (the chaser, sniper and
kiter bots) and evolves the *map* instead, inside the training generator's own validity rules.
A map's fitness is the policy's mean score against the bots on it (win = 1, draw = 1/2; lower
is more adversarial). Because the minimum of many noisy estimates is biased low (the winner's
curse), ``carom-adversarial-maps`` re-scores the found map, the worst map of the starting bank
and random held-out maps with fresh games before comparing them (docs/adversarial_maps.md).
"""
# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
# later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.env.maps import _TRAIN_FRAC_RANGE, is_connected, is_symmetric, wall_fraction
from carom.eval.match import play_matches
from carom.eval.tournament import ControllerFactory

logger = logging.getLogger(__name__)

BOTS: tuple[str, ...] = ("chaser", "sniper", "kiter")


# ---------------------------------------------------------------------------- the search space
def spawn_feasible(grid: np.ndarray, min_dist: float) -> bool:
    """A free cell whose 180-degree partner is free and at least ``min_dist`` away (the duel
    spawn rule of ``env/spawn.py``)."""
    size = grid.shape[0]
    ix, iy = np.nonzero(grid == 0)  # the free cells
    partner_free = grid[size - 1 - ix, size - 1 - iy] == 0
    # a cell's distance to its 180-degree image is twice its distance to the map centre
    dist = 2.0 * np.hypot(ix + 0.5 - size / 2.0, iy + 0.5 - size / 2.0)
    return bool((partner_free & (dist >= min_dist)).any())


def valid_map(grid: np.ndarray, cfg: EnvConfig,
              frac_range: tuple[float, float] = _TRAIN_FRAC_RANGE) -> bool:
    """The training generator's validity rules for a duel map: the configured size, a wall
    border, a wall fraction in ``frac_range`` (the training families' 0.28-0.45), 180-degree
    symmetry (duel spawns are mirror images), one connected floor and a feasible spawn."""
    lo, hi = frac_range
    border = np.concatenate([grid[0], grid[-1], grid[:, 0], grid[:, -1]])
    return bool(grid.shape == (cfg.grid_size, cfg.grid_size) and border.all()
                and lo <= wall_fraction(grid) <= hi and is_symmetric(grid)
                and is_connected(grid) and spawn_feasible(grid, cfg.spawn_min_dist))


def _flip_pair(grid: np.ndarray, ix: int, iy: int) -> None:
    """Flip cell (ix, iy) and its 180-degree image, in place."""
    size = grid.shape[0]
    value = 1 - grid[ix, iy]
    grid[ix, iy] = value
    grid[size - 1 - ix, size - 1 - iy] = value


def mutate(grid: np.ndarray, rng: np.random.Generator, max_flips: int = 4) -> np.ndarray:
    """Flip 1..``max_flips`` interior cells, each together with its 180-degree image."""
    child = grid.copy()
    size = grid.shape[0]
    n_flips = int(rng.integers(1, max_flips + 1))
    for _ in range(n_flips):
        ix = int(rng.integers(1, size - 1))  # interior cells only: the border stays wall
        iy = int(rng.integers(1, size - 1))
        _flip_pair(child, ix, iy)
    return child


def crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``a`` with a random interior rectangle (and its 180-degree image) taken from ``b``."""
    size = a.shape[0]
    child = a.copy()
    # 1. copy the rectangle [x0, x1) x [y0, y1) from b
    x0, y0 = int(rng.integers(1, size - 2)), int(rng.integers(1, size - 2))
    x1, y1 = int(rng.integers(x0 + 1, size - 1)), int(rng.integers(y0 + 1, size - 1))
    child[x0:x1, y0:y1] = b[x0:x1, y0:y1]
    # 2. restore the symmetry: the cells whose 180-degree image lies inside the rectangle (but
    #    that are not in it themselves) copy that image
    rotated = np.rot90(child, 2)
    region = np.zeros_like(child, dtype=bool)
    region[x0:x1, y0:y1] = True
    mirror = np.rot90(region, 2) & ~region
    child[mirror] = rotated[mirror]
    return child


def make_child(parents: Sequence[np.ndarray], rng: np.random.Generator, cfg: EnvConfig,
               p_cross: float = 0.3, tries: int = 200) -> np.ndarray | None:
    """A valid child of the parents (``None`` if ``tries`` attempts all broke a rule): with
    probability ``p_cross`` a crossover of two parents plus one flipped cell pair, otherwise
    a mutation of one parent."""
    for _ in range(tries):
        a = parents[int(rng.integers(len(parents)))]
        if len(parents) > 1 and rng.random() < p_cross:
            b = parents[int(rng.integers(len(parents)))]
            child = mutate(crossover(a, b, rng), rng, max_flips=1)
        else:
            child = mutate(a, rng)
        if valid_map(child, cfg):
            return child
    return None


# ---------------------------------------------------------------------------- scoring
def bot_entry(bot: str) -> dict[str, Any]:
    """A tournament entry for one scripted bot (seed 1, as in the generalization tables)."""
    return {"id": bot, "kind": "scripted", "bot": bot, "seed": 1}


def score_on_maps(factory: ControllerFactory, agent: dict[str, Any], maps: np.ndarray,
                  games_per_bot: int, cfg: EnvConfig, device: str | torch.device, seed: int,
                  bots: Sequence[str] = BOTS) -> tuple[np.ndarray, np.ndarray]:
    """``agent``'s summed score and game count on each map, against each bot in ``bots``.

    One batched call per bot plays ``games_per_bot`` games per map on average (the arena draws
    a map for each game), and each game is credited to the map it was played on.

    Returns:
        total, games: arrays [len(maps)], the summed score (win 1, draw 1/2) and the games.
    """
    n_maps = len(maps)
    bank = torch.from_numpy(np.ascontiguousarray(maps.astype(np.uint8)))
    total, games = np.zeros(n_maps), np.zeros(n_maps)
    for i, bot in enumerate(bots):
        n = games_per_bot * n_maps
        # a different match seed for every bot (7919 is a prime offset)
        outcome = play_matches(factory(agent, n // 2), factory(bot_entry(bot), n // 2), bank, n,
                               cfg, device, seed + 7919 * i)
        for game in outcome.episodes:
            total[game["map_idx"]] += game["result_a"]
            games[game["map_idx"]] += 1
    return total, games


def fresh_score(factory: ControllerFactory, agent: dict[str, Any], maps: np.ndarray,
                games_per_bot: int, cfg: EnvConfig, device: str | torch.device, seed: int,
                bots: Sequence[str] = BOTS) -> dict[str, Any]:
    """Mean score over ``maps`` (one map or a bank) against each bot and overall."""
    bank = torch.from_numpy(np.ascontiguousarray(np.asarray(maps).astype(np.uint8)))
    if bank.dim() == 2:  # one map [G, G]: make it a bank of one
        bank = bank.unsqueeze(0)
    per_bot = {}
    for i, bot in enumerate(bots):
        half = games_per_bot // 2
        outcome = play_matches(factory(agent, half), factory(bot_entry(bot), half), bank,
                               games_per_bot, cfg, device, seed + 7919 * i)
        per_bot[bot] = (outcome.wins_a + 0.5 * outcome.draws) / max(1, outcome.games)
    return {"score": float(np.mean(list(per_bot.values()))), "per_bot": per_bot,
            "games": games_per_bot * len(bots)}


# ---------------------------------------------------------------------------- the search
@dataclass
class SearchConfig:
    """Population size, elites, generations and games per map per bot in each generation."""

    pop: int = 64  # maps in the population
    elite: int = 16  # the best maps, kept as the parents of the next generation
    gens: int = 25
    games: int = 8
    p_cross: float = 0.3  # chance that a child is a crossover of two parents
    seed: int = 0


@dataclass
class _Member:
    """A map of the population and every game it has played so far."""

    grid: np.ndarray
    total: float = 0.0  # summed score over all its games
    games: float = 0.0
    born: int = 0  # generation that created it
    history: list[float] = field(default_factory=list)  # mean score after each generation

    @property
    def mean(self) -> float:
        """Mean score so far (NaN before the first game)."""
        return self.total / self.games if self.games else float("nan")


def _rank_key(member: _Member) -> tuple[float, float]:
    """Sort key of the search: mean score, lowest first (a map without games yet counts as a
    1.0, i.e. last); among equal scores, the map with more games first."""
    return (member.mean if member.games else 1.0, -member.games)


def _first_generation(start: np.ndarray, cfg: EnvConfig, sc: SearchConfig,
                      rng: np.random.Generator) -> list[_Member]:
    """Generation 0: ``sc.pop`` valid maps of the ``start`` bank, drawn without replacement."""
    valid_start: list[np.ndarray] = []
    for grid in np.asarray(start):
        if valid_map(grid, cfg):
            valid_start.append(grid)
    if len(valid_start) < sc.pop:
        raise ValueError(f"need {sc.pop} valid starting maps, got {len(valid_start)}")
    pick = rng.choice(len(valid_start), sc.pop, replace=False)
    pop: list[_Member] = []
    for i in pick:
        pop.append(_Member(valid_start[i].astype(np.uint8)))
    return pop


def _curve_point(gen: int, pop: list[_Member], elite: int) -> dict[str, float]:
    """Generation ``gen``'s point of the search curve, from ``pop`` ranked best first: the best
    map's mean score and games, and the mean score of the ``elite`` best maps and of all maps
    that have games."""
    played_means = []  # the mean score of every map that has games
    for member in pop:
        if member.games:
            played_means.append(member.mean)
    means = np.array(played_means)
    elite_means = []
    for member in pop[:elite]:
        elite_means.append(member.mean)
    return {"gen": gen, "best": float(pop[0].mean), "best_games": float(pop[0].games),
            "elite_mean": float(np.mean(elite_means)),
            "pop_mean": float(means.mean())}


def _children(parents: list[_Member], rng: np.random.Generator, cfg: EnvConfig,
              sc: SearchConfig, born: int) -> list[_Member]:
    """``sc.pop - sc.elite`` new valid child maps of ``parents`` (none equal to a parent or to
    another child), born in generation ``born``."""
    parent_grids = []
    seen = set()  # the maps already in the population, as bytes
    for member in parents:
        parent_grids.append(member.grid)
        seen.add(member.grid.tobytes())
    children: list[_Member] = []
    while len(children) < sc.pop - sc.elite:
        child = make_child(parent_grids, rng, cfg, sc.p_cross)
        if child is None:
            raise RuntimeError("could not make a valid child map")
        if child.tobytes() in seen:
            continue
        seen.add(child.tobytes())
        children.append(_Member(child, born=born))
    return children


def search(factory: ControllerFactory, agent: dict[str, Any], start: np.ndarray,
           cfg: EnvConfig, device: str | torch.device, sc: SearchConfig,
           bots: Sequence[str] = BOTS) -> dict[str, Any]:
    """Evolve maps on which ``agent`` scores lowest, with a (mu + lambda) search.

    Each generation every map plays new games, the ``sc.elite`` lowest-scoring maps survive as
    parents and children fill the rest of the population. Parents keep the games they already
    played, so a map that looked bad by luck is re-measured before it can stay on top.

    Args:
        factory: Builds the agent's and the bots' controllers.
        agent: Controller entry of the policy under attack.
        start: Map bank to draw generation 0 from (needs ``sc.pop`` valid maps).
        sc: Search settings.

    Returns:
        The per-generation ``curve``, the final ``population`` (best first), the best map found
        (``best``, with its search score, games and birth generation) and ``worst_bank``, the
        worst map of generation 0: the best one can do by picking from the bank.
    """
    rng = np.random.default_rng(sc.seed)
    pop = _first_generation(start, cfg, sc, rng)
    curve: list[dict[str, float]] = []
    worst_bank: np.ndarray | None = None
    for gen in range(sc.gens):
        # 1. new games for every map (sc.games per bot on average), with a new match seed
        grids = []
        for member in pop:
            grids.append(member.grid)
        total, games = score_on_maps(factory, agent, np.stack(grids), sc.games, cfg, device,
                                     sc.seed * 100_003 + gen, bots)
        # 2. add them to each map's running total
        for member, map_total, map_games in zip(pop, total, games):
            member.total += map_total
            member.games += map_games
            member.history.append(member.mean)
        # 3. rank by mean score, lowest first (see _rank_key)
        pop.sort(key=_rank_key)
        curve.append(_curve_point(gen, pop, sc.elite))
        if gen == 0:
            worst_bank = pop[0].grid.copy()
        logger.info("gen %d: best %.3f (%d games), elite %.3f, population %.3f", gen,
                    curve[-1]["best"], pop[0].games, curve[-1]["elite_mean"],
                    curve[-1]["pop_mean"])
        if gen == sc.gens - 1:
            break
        # 4. the elite survive; new valid children (no duplicates) fill the population
        parents = pop[:sc.elite]
        pop = parents + _children(parents, rng, cfg, sc, gen + 1)
    assert worst_bank is not None
    population = []
    for member in pop:
        population.append({"map": member.grid, "score": member.mean, "games": member.games,
                           "born": member.born})
    return {
        "curve": curve,
        "best": pop[0].grid, "best_search_score": pop[0].mean, "best_games": pop[0].games,
        "best_born": pop[0].born, "worst_bank": worst_bank,
        "population": population,
    }


def transfer_matrix(factory: ControllerFactory, agents: Sequence[dict[str, Any]],
                    maps: np.ndarray, games_per_bot: int, cfg: EnvConfig,
                    device: str | torch.device, seed: int,
                    bots: Iterable[str] = BOTS) -> np.ndarray:
    """``[agent, map]`` mean score of every agent on every map (games credited per map), to
    tell policy-specific blind spots from maps that are hard for every policy."""
    scores = np.zeros((len(agents), len(maps)))
    for i, agent in enumerate(agents):
        total, games = score_on_maps(factory, agent, maps, games_per_bot, cfg, device,
                                     seed + 31 * i, tuple(bots))
        scores[i] = total / np.maximum(games, 1)
    return scores
