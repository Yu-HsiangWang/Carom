"""Shared pieces of the Arena v2 web sessions (showcase and duels) on ``BrawlArena``.

A web match is one arena (N = 1) with all seven tank slots of the v2 rules, because the v2
networks read a seven-tank observation; slots beyond the lineup stay dead for the whole match
("parked"). Each step every controller decides for its slot, then System 0
(``env/system0_np.py``, the NumPy twin of the training shield) may swap a drive/turn that a
hazard in flight would hit (the ``reflex`` switch), and nets trained with System-0 aim get
their turret and trigger from ``env/aim.py``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import time
from dataclasses import replace
from typing import Any

import torch

from carom.env.actions import IDLE_ACTION
from carom.env.aim import aim_actions
from carom.env.brawl import BrawlArena
from carom.env.brawl_render import render_brawl
from carom.env.config import EnvConfig, arena2_config
from carom.env.rehearsal import Rehearsal, rehearse
from carom.env.system0_np import DodgeShieldNp
from carom.eval.controllers import Controller
from carom.web.session import brain, critic_value

# Web matches: 3 minutes, exact physics (the programs and the reflex assume no randomisation).
ARENA2_WEB = replace(arena2_config(), dr_enabled=False, max_steps=2700)
PARKED = 10**9  # respawn countdown of a parked slot: never within a match
PROJECTILES = ("shells", "missiles", "frags", "fragments", "mines", "lasers")
FEED_SECONDS = 6.0  # how long a kill stays in the on-screen feed
FEED_LEN = 5  # most kills shown at once


def is_arena2(cfg: EnvConfig) -> bool:
    """True for the Arena v2 rules (power-ups and seven-tank brawls)."""
    return cfg.items


def park(arena: BrawlArena, used: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep slots ``used..`` of arena 0 dead for this match; return fresh ``(obs, priv)``."""
    if used < arena.n_tanks:
        arena.state.hp[0, used:] = 0
        arena.respawn_in[0, used:] = PARKED
    return arena.force_reset(torch.zeros(arena.num_envs, dtype=torch.bool))


class BrawlTable:
    """One web match on ``BrawlArena``: the arena, its controllers and per-step bookkeeping."""

    def __init__(self, cfg: EnvConfig, maps: torch.Tensor, controllers: list[Controller | None],
                 seed: int) -> None:
        self.cfg = replace(cfg, n_tanks=arena2_config().n_tanks)  # all seven slots
        self.used = len(controllers)  # the lineup's slots; the rest are parked
        self.controllers = controllers  # None: a person drives that slot
        self.arena = BrawlArena(self.cfg, maps, 1, seed=seed)
        self.arena.record_feed = True  # keep kill events for the on-screen feed
        self.arena.reset()
        self.obs, self.priv = park(self.arena, self.used)
        self.starts = torch.ones(1, self.arena.n_tanks, dtype=torch.bool)  # True: reset memory
        self.decide_ms = [0.0] * self.used  # each controller's latest decision time (ms)
        self.show_rehearsal = False
        self.reflex = True  # System 0's dodge on every AI slot
        self.system0 = DodgeShieldNp(self.cfg, self.arena.icfg)
        self.aim_slots: list[int] = []  # nets trained with System-0 aim: always aimed

    @property
    def ai_slots(self) -> list[int]:
        """Slots a controller drives (rehearsed and shielded)."""
        slots = []
        for i, ctrl in enumerate(self.controllers):
            if ctrl is not None:
                slots.append(i)
        return slots

    def new_match(self) -> None:
        """After the arena restarted a match: park, and let every controller start fresh."""
        self.obs, self.priv = park(self.arena, self.used)
        self.starts[:] = True
        self.system0.reset()
        for ctrl in self.controllers:
            if ctrl is not None:
                ctrl.reset(torch.ones(1, dtype=torch.bool))

    def decide(self, human: list[int] | None = None) -> torch.Tensor:
        """Every slot's action ``[1, K, 4]`` (``human``: the keys of a person's slot 0)."""
        # Parked slots stay idle; a person's slot gets their keys; agents are asked (and timed).
        acts = torch.tensor([IDLE_ACTION] * self.arena.n_tanks, dtype=torch.long).unsqueeze(0)
        for i, ctrl in enumerate(self.controllers):
            if ctrl is None:
                acts[0, i] = torch.tensor(human if human is not None else IDLE_ACTION)
                continue
            t0 = time.perf_counter()
            act = ctrl.act(self.arena, i, self.obs[:, i], self.priv[:, i],  # type: ignore[arg-type]
                           self.starts[:, i])
            self.decide_ms[i] = 1000 * (time.perf_counter() - t0)
            acts[0, i] = act[0]
        self.starts[:] = False
        return acts

    def rehearse(self) -> list[Rehearsal]:
        """The nine-move dodge rehearsal of every AI tank under fire (shells, mines,
        fragments) at the state it has just decided in, for the overlay."""
        arena = self.arena
        return rehearse(arena.state, self.cfg, self.ai_slots, items=arena.items, icfg=arena.icfg)

    def shield(self, acts: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """System 0 on ``acts [1, K, 4]``: the dodge on the AI slots when ``reflex`` is on (and
        which slots it changed), then lead aim on the ``aim_slots``."""
        arena = self.arena
        dodged: list[int] = []
        if self.reflex:
            acts, dodged = self.system0(arena.state, acts, self.ai_slots, arena.items)
        if self.aim_slots:
            # Lead aim sets the turret key and gates the trigger; drive and turn are kept.
            aimed, _ = aim_actions(arena.state, self.cfg, acts,
                                   held=arena.items.held if self.cfg.items else None)
            acts = acts.clone()
            acts[0, self.aim_slots] = aimed[0, self.aim_slots]
        return acts, dodged

    def overlay(self, plans: list[Rehearsal], acts: torch.Tensor) -> list[dict[str, Any]]:
        """The rehearsal overlay with the keys each tank pressed (after the reflex)."""
        t = int(self.arena.state.t[0])
        payload = []
        for plan in plans:
            entry = dict(plan.to_json())
            entry["t"] = t
            entry["pressed"] = acts[0, plan.tank].tolist()
            payload.append(entry)
        return payload

    def frame(self, names: list[str], colors: list[str], acts: torch.Tensor,
              dodged: list[int]) -> dict[str, Any]:
        """``render_brawl`` cut to the lineup, with what each tank pressed and how it decided."""
        n_slots, n_used = self.arena.n_tanks, self.used
        out = render_brawl(self.arena, 0, names + [""] * (n_slots - n_used), walls=False)
        # Drop the parked slots, and anything they own, from the frame.
        out["tanks"] = out["tanks"][:n_used]
        for key in PROJECTILES:
            kept = []
            for projectile in out[key]:
                if projectile["owner"] < n_used:
                    kept.append(projectile)
            out[key] = kept
        for i in range(n_used):
            tank = out["tanks"][i]
            ctrl = self.controllers[i]
            tank["color"] = colors[i]
            tank["keys"] = acts[0, i].tolist()  # as pressed, after the reflex
            tank["reflex"] = i in dodged
            tank["value"] = critic_value(ctrl) if tank["alive"] else None
            tank["brain"] = (brain(ctrl, self.decide_ms[i]) if tank["alive"] or ctrl is None
                             else {"kind": ctrl.kind, "ms": 0.0, "probs": None})
        return out

    def close(self) -> None:
        """Stop sandbox workers of LLM-written programs."""
        for ctrl in self.controllers:
            close = getattr(ctrl, "close", None)
            if close is not None:
                close()


def feed_view(events: list[dict[str, Any]], now: int, names: list[str], colors: list[str],
              hz: float) -> list[dict[str, Any]]:
    """Recent kills, newest first, with names, colours and how the victim died.

    Args:
        events: This match's kills, oldest first (``t``: control step, ``killer`` and
            ``victim``: slots, ``kind``: how the victim died).
        now: The current control step.
        names: Display names by slot.
        colors: Display colours by slot.
        hz: Control steps per second.

    Returns:
        At most ``FEED_LEN`` kills from the last ``FEED_SECONDS`` seconds, ready for the client.
    """
    # Kills from the last FEED_SECONDS seconds, then only the newest FEED_LEN of them.
    recent = []
    for kill in events:
        if now - kill["t"] <= FEED_SECONDS * hz:
            recent.append(kill)
    recent = recent[-FEED_LEN:]
    feed = []
    for kill in reversed(recent):
        killer = kill["killer"]  # None: nobody's kill
        feed.append({"id": f"{kill['t']}-{kill['victim']}",
                     "killer": None if killer is None else names[killer],
                     "killer_color": None if killer is None else colors[killer],
                     "victim": names[kill["victim"]], "victim_color": colors[kill["victim"]],
                     "kind": kill["kind"], "ricochet": kill["kind"] == "ricochet",
                     "age": round((now - kill["t"]) / hz, 1)})
    return feed
