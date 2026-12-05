"""Escapability oracle: could any open-loop maneuver have got a tank out of the way?

System 0 plans over 49 two-phase maneuvers each control step. To say how close its dodging
comes to the best possible, the dodge test asks this oracle which volleys had a way out at all:
every two-phase maneuver (any of the nine (drive, turn) keys held for ``n1 = 0 .. steps - 1``
control steps, then any other) is rolled out with System 0's physics against the same hazards
(``env/system0.py``: the arena's tank physics and hit test, other tanks ignored). A volley is
escapable when at least one of them is never hit within ``steps`` control steps. Two-phase
maneuvers are a subset of all key sequences, so a volley marked inescapable might still have an
escape through three or more phases; marked escapable, it certainly has one.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch

from carom.env.config import EnvConfig
from carom.env.items import ItemConfig, ItemState
from carom.env.rehearsal import MOVES
from carom.env.state import ArenaState
from carom.env.system0 import Maneuver, first_hits, hazards_in_reach, simulate_paths
from carom.env.system0_hazards import trace_hazards


def _switches_from(d1: int, t1: int, n1: int) -> list[Maneuver]:
    """Hold ``(d1, t1)`` for ``n1`` control steps, then switch to each of the other eight moves."""
    switches: list[Maneuver] = []
    for d2, t2 in MOVES:
        if (d1, t1) != (d2, t2):
            switches.append((d1, t1, n1, d2, t2))
    return switches


def oracle_maneuvers(steps: int) -> list[Maneuver]:
    """The nine constant moves and every switch from one (drive, turn) to another after
    ``1 .. steps - 1`` control steps."""
    lib: list[Maneuver] = []
    # 1. the constant moves: the same (drive, turn) in both phases
    for d, t in MOVES:
        lib.append((d, t, 0, d, t))
    # 2. hold (d1, t1) for n1 steps, then switch to a different (d2, t2)
    for n1 in range(1, steps):
        for d1, t1 in MOVES:
            lib.extend(_switches_from(d1, t1, n1))
    return lib


@torch.no_grad()
def escapable(state: ArenaState, cfg: EnvConfig, env: torch.Tensor, tank: torch.Tensor,
              steps: int, items: ItemState | None = None, icfg: ItemConfig | None = None,
              chunk: int = 16) -> torch.Tensor:
    """Whether tank ``tank[r]`` of arena ``env[r]`` has a maneuver no hazard hits within
    ``steps`` control steps (bool ``[R]``); ``chunk`` rows are searched at a time."""
    sub = steps * cfg.action_repeat  # physics steps in the horizon
    hz = trace_hazards(state, cfg, sub, items, icfg)  # every hazard's path over the horizon
    near = hazards_in_reach(hz, state, cfg)[env, tank]  # the hazards that may reach each tank
    lib = torch.tensor(oracle_maneuvers(steps), device=env.device)
    out = torch.ones(len(env), dtype=torch.bool, device=env.device)
    for lo in range(0, len(env), chunk):
        # roll out every maneuver for ``chunk`` rows at once; a row is escapable when some
        # maneuver is never hit (first hit = -1)
        e, t = env[lo: lo + chunk], tank[lo: lo + chunk]
        plans = lib.expand(len(e), -1, -1)
        paths = simulate_paths(state, cfg, e, t, plans, sub)
        first = first_hits(hz, paths, e, t, near[lo: lo + chunk])
        out[lo: lo + chunk] = (first < 0).any(-1)
    return out
