"""Headless deathmatches: the showcase format (design doc section 17) as a measurement.

Every agent acts through its duel view, exactly as in the web showcase; results are
kills, deaths, K/D, ricochet kills (by shells that bounced off a wall) and match wins
summed over ``matches`` maps. With ``reflex`` every tank's drive and turn pass through the
dodge reflex (``env/reflex.py``), as in the web showcase; off by default, so research
numbers measure the agents alone.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from typing import Any

import torch

from carom.env.config import EnvConfig
from carom.env.ffa import DeathmatchConfig, FFAArena
from carom.env.reflex import shield_actions
from carom.env.rehearsal import rehearse
from carom.eval.controllers import Controller
from carom.eval.tournament import ControllerFactory

logger = logging.getLogger(__name__)


def decide(arena: FFAArena, ctrls: list[Controller], reflex: bool) -> torch.Tensor:
    """Every tank's action ``[T, 4]``; with ``reflex``, shielded by the dodge reflex."""
    acts = arena.act_all(ctrls)
    if not reflex:
        return acts
    with torch.inference_mode():  # read-only: skips autograd bookkeeping
        plans = rehearse(arena.state, arena.cfg, range(arena.T))
    return shield_actions(acts, plans, range(arena.T))[0]


def _ranking_key(agent: dict[str, Any]) -> tuple[int, int]:
    """Sort key of the deathmatch table: most kills first, then fewest deaths."""
    return (-agent["kills"], agent["deaths"])


def _close_controllers(ctrls: list[Controller]) -> None:
    """Stop the controllers that hold a worker process (an LLM program's)."""
    for c in ctrls:
        close = getattr(c, "close", None)
        if close is not None:
            close()


def _agent_row(n: int, entry: dict[str, Any], played: list[dict[str, Any]]) -> dict[str, Any]:
    """Agent ``n``'s row of the deathmatch table: its totals over the ``played`` matches."""
    eid = entry["id"]
    kills_each = []  # agent n's kills in each match
    deaths_each = []
    ricochets_each = []
    wins = 0
    for p in played:
        kills_each.append(p["kills"][n])
        deaths_each.append(p["deaths"][n])
        ricochets_each.append(p["ricochet_kills"][n])
        if p["winner"] == eid:
            wins += 1
    kills = sum(kills_each)
    deaths = sum(deaths_each)
    ricochets = sum(ricochets_each)
    return {"id": eid, "label": entry.get("label", eid), "kills": kills,
            "deaths": deaths, "kd": round(kills / max(1, deaths), 3),
            "ricochet_kills": ricochets,
            "ricochet_share": round(ricochets / max(1, kills), 3),
            "wins": wins,
            "kills_per_match": round(kills / max(1, len(played)), 2)}


def play_deathmatch(
    entries: list[dict[str, Any]],
    maps: torch.Tensor,
    cfg: EnvConfig,
    dm: DeathmatchConfig,
    matches: int,
    seed: int,
    reflex: bool = False,
) -> dict[str, Any]:
    """Play ``matches`` deathmatches between all ``entries`` (one tank each) on CPU, with
    the dodge reflex on every tank when ``reflex``."""
    factory = ControllerFactory(cfg, "cpu")
    ids: list[str] = []
    for entry in entries:
        ids.append(entry["id"])
    played: list[dict[str, Any]] = []
    for m in range(matches):
        # 1. fresh controllers on the next map of the bank
        ctrls: list[Controller] = []
        for entry in entries:
            ctrls.append(factory(entry, 1))
        map_idx = (seed + m) % len(maps)
        arena = FFAArena(cfg, maps[map_idx], len(entries), seed=seed + m, deathmatch=dm)
        arena.reset()
        # 2. play until the match time runs out; an LLM program's worker process is then stopped
        try:
            out = arena.step(decide(arena, ctrls, reflex))
            while not out.done:
                out = arena.step(decide(arena, ctrls, reflex))
        finally:
            _close_controllers(ctrls)
        played.append({"map": map_idx, "ids": ids, "kills": out.kills, "deaths": out.deaths,
                       "ricochet_kills": out.ricochet_kills,
                       "winner": None if out.winner is None else ids[out.winner]})
        # log one "id kills/deaths" entry per agent
        tally = []
        for agent_id, agent_kills, agent_deaths in zip(ids, out.kills, out.deaths):
            tally.append(f"{agent_id} {agent_kills}/{agent_deaths}")
        logger.info("deathmatch %d/%d: %s", m + 1, matches, ", ".join(tally))
    # 3. totals per agent over all matches, most kills (then fewest deaths) first
    agents = []
    for n, entry in enumerate(entries):
        agents.append(_agent_row(n, entry, played))
    agents.sort(key=_ranking_key)
    return {"matches": played, "agents": agents, "match_steps": dm.match_steps,
            "respawn_delay": dm.respawn_delay, "reflex": reflex}
