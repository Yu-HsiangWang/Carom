"""The ``obs`` dict LLM-written programs receive under Arena v2 rules (``spec2.py``).

Full information, like the RL tanks get: every tank on the map, every projectile, every
power-up, and the score table. Built from the batched ``BrawlArena`` state for one tank slot.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from typing import Any

import torch

from carom.env.brawl import BrawlArena
from carom.env.config import EnvConfig
from carom.env.items import ITEM_NAMES, ItemConfig

WEAPON_NAMES = {4: "laser", 5: "homing", 6: "frag", 7: "mine"}


def _r(x: float) -> float:
    """Round to 4 decimals."""
    return round(float(x), 4)


def _shell_dicts(cfg: EnvConfig, n_tanks: int, active: list[Any], pos: list[Any],
                 vel: list[Any], bounces: list[Any]) -> list[dict[str, Any]]:
    """One arena's shells in flight; the lists are indexed ``[tank o][shell slot q]``."""
    shells = []
    for o in range(n_tanks):
        for q in range(cfg.max_shells):
            if active[o][q]:
                shells.append({"x": _r(pos[o][q][0]), "y": _r(pos[o][q][1]),
                               "vx": _r(vel[o][q][0]), "vy": _r(vel[o][q][1]), "owner": o,
                               "bounces_left": max(0, cfg.shell_max_bounces - bounces[o][q])})
    return shells


def _missile_dicts(n_tanks: int, active: list[Any], pos: list[Any], vel: list[Any],
                   target: list[Any]) -> list[dict[str, Any]]:
    """One arena's homing missiles in flight; the lists are indexed ``[tank o]``."""
    missiles = []
    for o in range(n_tanks):
        if active[o]:
            missiles.append({"x": _r(pos[o][0]), "y": _r(pos[o][1]), "vx": _r(vel[o][0]),
                             "vy": _r(vel[o][1]), "owner": o, "target": target[o]})
    return missiles


def _frag_dicts(icfg: ItemConfig, n_tanks: int, active: list[Any], pos: list[Any],
                vel: list[Any], age: list[Any]) -> list[dict[str, Any]]:
    """One arena's frag grenades in flight; the lists are indexed ``[tank o]``."""
    frags = []
    for o in range(n_tanks):
        if active[o]:
            frags.append({"x": _r(pos[o][0]), "y": _r(pos[o][1]), "vx": _r(vel[o][0]),
                          "vy": _r(vel[o][1]), "owner": o,
                          "fuse_left": _r(icfg.frag_fuse - age[o])})
    return frags


def _fragment_dicts(icfg: ItemConfig, n_tanks: int, active: list[Any], pos: list[Any],
                    vel: list[Any], age: list[Any]) -> list[dict[str, Any]]:
    """One arena's fragments of exploded frags; the lists are indexed ``[tank o][slot q]``."""
    fragments = []
    for o in range(n_tanks):
        for q in range(len(active[o])):
            if active[o][q]:
                fragments.append({"x": _r(pos[o][q][0]), "y": _r(pos[o][q][1]),
                                  "vx": _r(vel[o][q][0]), "vy": _r(vel[o][q][1]), "owner": o,
                                  "life_left": _r(icfg.fragment_life - age[o][q])})
    return fragments


def _mine_dicts(icfg: ItemConfig, n_tanks: int, active: list[Any], pos: list[Any],
                age: list[Any]) -> list[dict[str, Any]]:
    """One arena's mines; the lists are indexed ``[tank o][mine slot q]``."""
    mines = []
    for o in range(n_tanks):
        for q in range(len(active[o])):
            if active[o][q]:
                mines.append({"x": _r(pos[o][q][0]), "y": _r(pos[o][q][1]), "owner": o,
                              "armed": age[o][q] >= icfg.mine_arm})
    return mines


def _item_dicts(icfg: ItemConfig, kind: list[Any], pos: list[Any], age: list[Any]
                ) -> list[dict[str, Any]]:
    """One arena's power-ups lying on the field (field slot f is empty when its type is 0)."""
    items = []
    for f in range(len(kind)):
        if kind[f] > 0:
            items.append({"type": ITEM_NAMES[kind[f] - 1], "x": _r(pos[f][0]),
                          "y": _r(pos[f][1]), "time_left": _r(icfg.lifetime - age[f])})
    return items


def build_obs_dicts_v2(arena: BrawlArena, tank: int, starts: torch.Tensor
                       ) -> list[tuple[int, bool, dict[str, Any]]]:
    """``(arena index, first step of a match, obs)`` for tank slot ``tank`` in every arena."""
    s, it, cfg, icfg = arena.state, arena.items, arena.cfg, arena.icfg
    hz = cfg.physics_hz / cfg.action_repeat  # decisions per second
    # Copy every tensor to Python lists once (the short names follow the tensor names), then
    # build the dicts per arena from the lists.
    pos, head = s.pos.tolist(), s.heading.tolist()
    tur = (s.heading + s.turret_rel).tolist()
    hp, alive = s.hp.tolist(), s.alive.tolist()
    reload, speed = s.reload.tolist(), s.lin_vel.tolist()
    left = (cfg.max_shells - s.shell_active.sum(-1)).tolist()
    points, respawn = arena.points.tolist(), arena.respawn_in.tolist()
    held, rapid = it.held.tolist(), it.rapid.tolist()
    triple, shield = it.triple.tolist(), it.shield.tolist()
    sa, sp, sv, sb = (s.shell_active.tolist(), s.shell_pos.tolist(), s.shell_vel.tolist(),
                      s.shell_bounces.tolist())
    mo, mp, mv, mt = (it.missile_on.tolist(), it.missile_pos.tolist(), it.missile_vel.tolist(),
                      it.missile_target.tolist())
    fo, fp, fv, fa = (it.frag_on.tolist(), it.frag_pos.tolist(), it.frag_vel.tolist(),
                      it.frag_age.tolist())
    bo, bp, bv, ba = (it.bits_on.tolist(), it.bits_pos.tolist(), it.bits_vel.tolist(),
                      it.bits_age.tolist())
    no, npos, na = it.mine_on.tolist(), it.mine_pos.tolist(), it.mine_age.tolist()
    ft, fpos, fage = it.field_type.tolist(), it.field_pos.tolist(), it.field_age.tolist()
    t = s.t.tolist()
    k = arena.n_tanks

    def tank_info(n: int, j: int) -> dict[str, Any]:
        """Public state of tank j in arena n."""
        return {"id": j, "x": _r(pos[n][j][0]), "y": _r(pos[n][j][1]),
                "heading": _r(head[n][j]), "turret": _r(tur[n][j]), "hp": hp[n][j],
                "alive": bool(alive[n][j]), "speed": _r(speed[n][j]),
                "respawn_in": _r(respawn[n][j] / hz), "points": points[n][j],
                "weapon": WEAPON_NAMES.get(held[n][j]), "rapid": _r(rapid[n][j]),
                "triple": _r(triple[n][j]), "shield": _r(shield[n][j])}

    out: list[tuple[int, bool, dict[str, Any]]] = []
    for n, start in enumerate(starts.tolist()):
        me = tank_info(n, tank)  # only our own tank also shows its reload and shells left
        me.update(reload=_r(reload[n][tank]), shells_left=left[n][tank])
        # 1. projectiles of every tank: shells, homing missiles, frag grenades, the fragments
        #    of exploded frags, and mines
        shells = _shell_dicts(cfg, k, sa[n], sp[n], sv[n], sb[n])
        missiles = _missile_dicts(k, mo[n], mp[n], mv[n], mt[n])
        frags = _frag_dicts(icfg, k, fo[n], fp[n], fv[n], fa[n])
        fragments = _fragment_dicts(icfg, k, bo[n], bp[n], bv[n], ba[n])
        mines = _mine_dicts(icfg, k, no[n], npos[n], na[n])
        # 2. power-ups lying on the field
        items = _item_dicts(icfg, ft[n], fpos[n], fage[n])
        # 3. every other tank
        tanks = []
        for j in range(k):
            if j != tank:
                tanks.append(tank_info(n, j))
        obs: dict[str, Any] = {
            "t": t[n], "max_steps": cfg.max_steps, "dt": 1.0 / hz, "self": me,
            "tanks": tanks,
            "shells": shells, "missiles": missiles, "frags": frags, "fragments": fragments,
            "mines": mines, "items": items, "scores": list(points[n]),
            "walls": s.walls[n].int().tolist() if start else None,
        }
        out.append((n, bool(start), obs))
    return out
