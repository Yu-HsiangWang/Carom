"""Dodge test: standardized incoming-fire drills (design doc section 17).

Each drill is a CSRL defense goal at alpha = 0: the enemy has just fired from 4.5-7.5 m
straight at the agent, whose hull starts 45-135 degrees off the shell's path, so getting
out of the way is physically possible. The shooter then stands still. We count the drills
in which the direct shot lands. A tank that does nothing is hit in almost every drill.

Under Arena rules the same drills can be fired as volleys (``volley`` = 3 or 5): the shell
aimed at the agent becomes the centre of a fan, exactly as a volley leaves the barrel.

With ``reflex`` the agent's drive and turn pass through the dodge reflex (``env/reflex.py``)
before they reach the arena, as in the web app. Off by default: research numbers measure the
agents alone.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import replace

import torch

from carom.env.actions import IDLE_ACTION
from carom.env.arena import ResetFn, TankArena
from carom.env.config import EnvConfig
from carom.env.csrl import CSRLConfig, CSRLResetter, ResetSample
from carom.env.reflex import shield
from carom.env.rehearsal import rehearse
from carom.eval.controllers import Controller

# 22 control steps = 1.47 s: covers the direct flight from 7.5 m (1.25 s) plus a margin,
# but ends before a ricochet off the far wall could come back.
DRILL_STEPS = 22


class IdleController(Controller):
    """Does nothing: the baseline that every drill should hit."""

    name = "idle"

    def reset(self, mask: torch.Tensor) -> None:
        pass

    def act(self, arena: TankArena, side: int, obs: torch.Tensor, priv: torch.Tensor,
            starts: torch.Tensor) -> torch.Tensor:
        return torch.tensor(IDLE_ACTION, device=obs.device).expand(obs.shape[0], 4)

    def clone(self, num_envs: int) -> "IdleController":
        return IdleController()


def as_volley(reset_fn: ResetFn, volley: int) -> ResetFn:
    """The same start states, with each shell in flight fired as a ``volley``-shell fan."""
    def fire(walls: torch.Tensor, cfg: EnvConfig, gen: torch.Generator | None) -> ResetSample:
        sample = reset_fn(walls, cfg, gen)
        count = torch.full((len(walls),), volley, dtype=torch.long, device=walls.device)
        return sample._replace(shell_count=count)
    return fire


def shield_side0(arena: TankArena, acts: torch.Tensor) -> torch.Tensor:
    """The dodge reflex on side 0's actions ``acts [N, 4]``, one rehearsal per arena (each drill
    has its own walls and shells)."""
    out = acts.clone()
    for env in range(arena.num_envs):
        with torch.inference_mode():  # read-only: skips autograd bookkeeping
            plans = rehearse(arena.state, arena.cfg, [0], env=env)
        if plans:
            out[env] = torch.tensor(shield(acts[env].tolist(), plans[0]), dtype=acts.dtype,
                                    device=acts.device)
    return out


def dodge_rate(ctrl: Controller, maps: torch.Tensor, cfg: EnvConfig, n: int, seed: int,
               device: str | torch.device, volley: int = 1,
               reflex: bool = False) -> dict[str, float]:
    """Run ``n`` drills with ``ctrl`` driving side 0; returns hit and dodge rates. With
    ``volley`` > 1 every drill is a fan of that many shells (needs the Arena rules); with
    ``reflex`` the dodge reflex shields side 0's drive and turn."""
    if not 1 <= volley <= min(cfg.volley_max, cfg.max_shells):
        raise ValueError(f"a {volley}-shell volley needs volley_max and max_shells >= {volley}")
    cfg = replace(cfg, dr_enabled=False, safe_zone=False)
    dev = torch.device(device)
    arena = TankArena(cfg, maps, n, dev, seed=seed)
    # every reset starts a defense drill: side 1's shell already in flight at side 0
    drills = CSRLResetter(CSRLConfig(enabled=True, p_defense=1.0), alpha=0.0)
    arena.reset_fn = drills if volley == 1 else as_volley(drills, volley)
    obs, priv = arena.reset()
    s = arena.state
    drill = s.shell_active[:, 1, 0].clone()  # arenas whose map offered a drill
    hp0 = s.hp[:, 0].clone()
    ctrl.reset(torch.ones(n, dtype=torch.bool, device=dev))
    starts = torch.ones(n, dtype=torch.bool, device=dev)
    hit = torch.zeros(n, dtype=torch.bool, device=dev)
    shooter = torch.tensor(IDLE_ACTION, device=dev).expand(n, 4)  # stands still after firing
    for _ in range(DRILL_STEPS):
        # 1. side 0's controller acts, through the dodge reflex if asked
        mine = ctrl.act(arena, 0, obs[:, 0], priv[:, 0], starts).to(dev)
        if reflex:
            mine = shield_side0(arena, mine)
        # 2. step, and mark every arena in which side 0 has lost health
        step = arena.step(torch.stack([mine, shooter], dim=1))
        obs, priv = step.obs, step.priv
        starts = torch.zeros_like(starts)
        hit |= s.hp[:, 0] < hp0
    k = int(drill.sum())
    hit_rate = float((hit & drill).sum()) / max(1, k)
    return {"drills": float(k), "volley": float(volley), "hit_rate": hit_rate,
            "dodge_rate": 1.0 - hit_rate}
