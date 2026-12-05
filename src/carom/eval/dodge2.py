"""Arena v2 dodge test: the dodge drill of training stage 3 as a measurement.

Each drill fires a 1-, 3- or 5-shell volley (``env/drills.py``) at tank 0 from 4.5-9 m on a
clear line, right after a seven-tank arena spawns on held-out brawl maps. Tank 0's controller
then drives for ``DRILL_STEPS`` while the other six tanks stand still; we count the drills in
which a drill shell hits it. Arenas whose map offers no clear line are not counted. Tank 0's
drive and turn can pass through a dodge layer (``shield``): the web dodge reflex
(``env/reflex.py``) or System 0 (``env/system0.py``). With ``oracle`` the escapability
oracle (``eval/oracle.py``) also marks the drills some maneuver could have escaped, and the
dodge rate is reported on those too. Power-ups are off so nothing but the drill can hurt the
tank.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import replace
from typing import Any

import torch

from carom.env.actions import IDLE_ACTION
from carom.env.brawl import BrawlArena
from carom.env.config import EnvConfig, arena2_config
from carom.env.drills import DrillConfig, launch_drills
from carom.env.reflex import shield_actions
from carom.env.rehearsal import rehearse
from carom.env.system0 import DodgeShield
from carom.eval.controllers import Controller
from carom.eval.oracle import escapable

DRILL_STEPS = 30  # 2 s: covers the flight from 9 m (1.5 s) plus a margin
SHIELDS = ("off", "reflex", "system0")


def _shield_tank0(arena: BrawlArena, acts: torch.Tensor) -> torch.Tensor:
    """The dodge reflex on tank 0's row of ``acts [N, K, 4]``, one rehearsal per arena."""
    out = acts.clone()
    for env in range(arena.num_envs):
        with torch.inference_mode():
            plans = rehearse(arena.state, arena.cfg, [0], env=env)
        if plans:
            out[env], _ = shield_actions(acts[env], plans, [0])
    return out


def _drilled_arena(maps: torch.Tensor, n: int, seed: int, volley: int, cfg: EnvConfig | None,
                   device: str | torch.device
                   ) -> tuple[BrawlArena, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A fresh drill arena (``n`` arenas, a volley launched at tank 0), which arenas got one,
    and the observation from just before the launch; the same for every controller at the
    same seed."""
    base = cfg if cfg is not None else arena2_config()
    run_cfg = replace(base, dr_enabled=False, items=False, max_steps=DRILL_STEPS + 1)
    arena = BrawlArena(run_cfg, maps, n, device, seed=seed)
    obs, priv = arena.reset()
    force = torch.zeros(n, arena.n_tanks, dtype=torch.bool, device=arena.device)
    force[:, 0] = True
    dt = run_cfg.action_repeat * run_cfg.dt
    drilled = launch_drills(arena.state, arena.shell_drill, run_cfg, DrillConfig(), arena.gen,
                            dt, force=force, volley=volley)[:, 0] > 0
    return arena, drilled, obs, priv


def drill_escapes(maps: torch.Tensor, n: int, seed: int, volley: int = 1,
                  cfg: EnvConfig | None = None, device: str | torch.device = "cpu"
                  ) -> torch.Tensor:
    """Bool ``[n]``: the drill of each arena happened and the oracle finds a way out of it."""
    arena, drilled, _, _ = _drilled_arena(maps, n, seed, volley, cfg, device)
    rows = drilled.nonzero().squeeze(1)
    out = torch.zeros(n, dtype=torch.bool, device=arena.device)
    out[rows] = escapable(arena.state, arena.cfg, rows, torch.zeros_like(rows), DRILL_STEPS)
    return out


def dodge_rate_v2(ctrl: Controller, maps: torch.Tensor, n: int, seed: int, volley: int = 1,
                  reflex: bool = False, cfg: EnvConfig | None = None,
                  device: str | torch.device = "cpu", shield: str | None = None,
                  oracle: bool = False, escape: torch.Tensor | None = None) -> dict[str, Any]:
    """Run ``n`` drills with ``ctrl`` driving tank 0 behind the dodge layer ``shield`` (default
    ``"reflex"`` when ``reflex`` else ``"off"``); returns the drills counted and the hit and
    dodge rates. With ``oracle`` (or the oracle's answer ``escape`` from ``drill_escapes``) it
    adds how many drills were escapable and the dodge rate on those."""
    if shield is not None:
        mode = shield
    elif reflex:
        mode = "reflex"
    else:
        mode = "off"
    if mode not in SHIELDS:
        raise ValueError(f"shield must be one of {SHIELDS}, not {mode!r}")
    arena, drilled, obs, priv = _drilled_arena(maps, n, seed, volley, cfg, device)
    if oracle and escape is None:
        escape = drill_escapes(maps, n, seed, volley, cfg, device)
    dev, k = arena.device, arena.n_tanks
    s0 = DodgeShield(arena.cfg) if mode == "system0" else None
    only = torch.zeros(n, k, dtype=torch.bool, device=dev)
    only[:, 0] = True
    ctrl.reset(torch.ones(n, dtype=torch.bool, device=dev))
    starts = torch.ones(n, dtype=torch.bool, device=dev)
    idle = torch.tensor(IDLE_ACTION, device=dev).repeat(n, k, 1)
    for _ in range(DRILL_STEPS):
        # 1. tank 0's controller acts; the other tanks stand still
        acts = idle.clone()
        acts[:, 0] = ctrl.act(arena, 0, obs[:, 0], priv[:, 0], starts).to(dev)  # type: ignore[arg-type]
        # 2. the dodge layer may override tank 0's drive and turn
        if mode == "reflex":
            acts = _shield_tank0(arena, acts)
        elif s0 is not None:
            acts, _ = s0(arena.state, acts, only=only)
        step = arena.step(acts)
        obs, priv = step.obs, step.priv
        starts = torch.zeros_like(starts)
    # 3. a drill counts as a hit when one of its shells hit tank 0
    hit = (arena.drill_hits[:, 0] > 0) & drilled
    count = int(drilled.sum())
    hit_rate = float(hit.sum()) / max(1, count)
    out: dict[str, Any] = {"drills": float(count), "volley": float(volley),
                           "reflex": float(mode == "reflex"), "shield": mode,
                           "hit_rate": hit_rate, "dodge_rate": 1.0 - hit_rate}
    if escape is not None:
        esc = escape.to(dev) & drilled
        out["escapable"] = float(esc.sum())
        out["dodge_rate_escapable"] = 1.0 - float((hit & esc).sum()) / max(1, int(esc.sum()))
    return out
