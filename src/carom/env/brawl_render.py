"""JSON-safe snapshot of one Arena v2 match for the web client.

Same shape as ``FFAArena.render_state`` (tanks, shells, walls, clock), so the existing client
draws tanks and shells unchanged, plus what Arena v2 adds: points, each tank's power-ups,
power-ups on the field, missiles, fragmentation shells, fragments, mines and laser beams.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from typing import Any

from carom.env.brawl import BrawlArena
from carom.env.items import ITEM_NAMES

WEAPONS = {0: None, 4: "laser", 5: "homing", 6: "frag", 7: "mine"}  # held weapon id -> name


def _p(xy: list[float]) -> list[float]:
    """A point rounded to millimetres."""
    rounded = []
    for v in xy:
        rounded.append(round(v, 3))
    return rounded


def _tanks(arena: BrawlArena, i: int, names: list[str], hz: float) -> list[dict[str, Any]]:
    """The tanks of arena ``i``: pose, HP, reload, score, respawn countdown and power-ups.

    Args:
        arena: The environment.
        i: The arena to draw.
        names: Display name of each tank.
        hz: Control steps per second (turns the respawn timer into seconds).

    Returns:
        One dict per tank.
    """
    s, it, cfg = arena.state, arena.items, arena.cfg
    pos, hp = s.pos[i].tolist(), s.hp[i].tolist()
    tanks: list[dict[str, Any]] = []
    for j in range(arena.n_tanks):
        tanks.append({
            "pos": _p(pos[j]), "heading": round(float(s.heading[i, j]), 4),
            "turret": round(math.remainder(float(s.heading[i, j] + s.turret_rel[i, j]),
                                           2 * math.pi), 4),
            "hp": hp[j], "max_hp": cfg.max_hp,
            "reload": round(float(s.reload[i, j]) / cfg.reload_time, 3),
            "alive": hp[j] > 0, "name": names[j], "kills": int(arena.kills[i, j]),
            "deaths": int(arena.deaths[i, j]), "points": float(arena.points[i, j]),
            "respawn": (round(int(arena.respawn_in[i, j]) / hz, 1)
                        if hp[j] <= 0 and int(arena.respawn_in[i, j]) > 0 else None),
            "weapon": WEAPONS.get(int(it.held[i, j])),
            "shield": round(float(it.shield[i, j]), 1), "rapid": round(float(it.rapid[i, j]), 1),
            "triple": round(float(it.triple[i, j]), 1)})
    return tanks


def _shells(arena: BrawlArena, i: int) -> list[dict[str, Any]]:
    """Shells in flight in arena ``i``, slot by slot."""
    s, cfg = arena.state, arena.cfg
    shells: list[dict[str, Any]] = []
    for o, q in s.shell_active[i].nonzero().tolist():  # owner tank, shell slot
        shells.append({"id": o * cfg.max_shells + q,
                       "pos": _p(s.shell_pos[i, o, q].tolist()), "owner": o,
                       "vel": _p(s.shell_vel[i, o, q].tolist()),
                       "bounces": int(s.shell_bounces[i, o, q]),
                       "age": round(float(s.shell_age[i, o, q]), 3)})
    return shells


def _field_items(arena: BrawlArena, i: int) -> list[dict[str, Any]]:
    """Power-ups lying on the field of arena ``i``."""
    it, icfg = arena.items, arena.icfg
    items: list[dict[str, Any]] = []
    for f in range(it.field_type.shape[1]):
        if int(it.field_type[i, f]) > 0:
            items.append({"slot": f, "type": ITEM_NAMES[int(it.field_type[i, f]) - 1],
                          "pos": _p(it.field_pos[i, f].tolist()),
                          "left": round(icfg.lifetime - float(it.field_age[i, f]), 1)})
    return items


def _weapons_in_flight(arena: BrawlArena, i: int) -> tuple[list[dict[str, Any]], ...]:
    """Power-up weapons in flight in arena ``i``: missiles, fragmentation shells, fragments,
    mines and laser beams, in that order."""
    it, icfg = arena.items, arena.icfg
    k = arena.n_tanks
    missiles: list[dict[str, Any]] = []
    for o in range(k):
        if bool(it.missile_on[i, o]):
            missiles.append({"owner": o, "pos": _p(it.missile_pos[i, o].tolist()),
                             "vel": _p(it.missile_vel[i, o].tolist()),
                             "target": int(it.missile_target[i, o])})
    frags: list[dict[str, Any]] = []
    for o in range(k):
        if bool(it.frag_on[i, o]):
            frags.append({"owner": o, "pos": _p(it.frag_pos[i, o].tolist()),
                          "fuse": round(icfg.frag_fuse - float(it.frag_age[i, o]), 2)})
    fragments: list[dict[str, Any]] = []
    for o, q in it.bits_on[i].nonzero().tolist():  # owner tank, fragment slot
        fragments.append({"owner": o, "pos": _p(it.bits_pos[i, o, q].tolist())})
    mines: list[dict[str, Any]] = []
    for o, q in it.mine_on[i].nonzero().tolist():  # owner tank, mine slot
        mines.append({"owner": o, "pos": _p(it.mine_pos[i, o, q].tolist()),
                      "armed": float(it.mine_age[i, o, q]) >= icfg.mine_arm})
    lasers: list[dict[str, Any]] = []
    for o in range(k):
        if not (int(it.laser_points[i, o]) > 1 and float(it.laser_ttl[i, o]) > 0):
            continue
        path = []
        for xy in it.laser_path[i, o, : int(it.laser_points[i, o])].tolist():
            path.append(_p(xy))
        lasers.append({"owner": o, "path": path})
    return missiles, frags, fragments, mines, lasers


def render_brawl(arena: BrawlArena, i: int = 0, names: list[str] | None = None,
                 walls: bool = True) -> dict[str, Any]:
    """Snapshot of arena ``i``; ``walls=False`` leaves out the wall grid."""
    s, cfg = arena.state, arena.cfg
    if not names:
        names = []
        for j in range(arena.n_tanks):
            names.append(f"tank{j}")
    hz = cfg.physics_hz / cfg.action_repeat  # control steps per second
    tanks = _tanks(arena, i, names, hz)
    shells = _shells(arena, i)
    items = _field_items(arena, i)
    missiles, frags, fragments, mines, lasers = _weapons_in_flight(arena, i)
    left = max(0, cfg.max_steps - int(s.t[i]))
    out: dict[str, Any] = {
        "tanks": tanks, "shells": shells, "items": items, "missiles": missiles, "frags": frags,
        "fragments": fragments, "mines": mines, "lasers": lasers, "t": int(s.t[i]),
        "zone": cfg.grid_size / 2.0, "visible": True, "mode": "deathmatch",
        "clock": round(left / hz, 1), "rules": "arena_v2", "grid": cfg.grid_size,
    }
    if walls:
        out["walls"] = s.walls[i].int().tolist()
    return out
