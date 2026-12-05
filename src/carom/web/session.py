"""One live duel in the web app under the classic or Arena v1 rules.

``GameSession`` runs a single arena on the CPU with the same environment code as training:
tank 0 is a person (Play) or a second agent (Watch), tank 1 is an agent. The server calls
``tick`` at its tick rate and streams each frame to the browser; ``brain`` and
``critic_value`` fill the live column beside the arena.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import time
from typing import Any

import torch

from carom.env.arena import EpisodeStats, TankArena
from carom.env.config import EnvConfig
from carom.env.reflex import shield_actions
from carom.env.rehearsal import Rehearsal, rehearse
from carom.eval.controllers import Controller, NetController
from carom.web.protocol import HumanInput, human_action

HEADS = ("drive", "turn", "turret", "fire")  # the four action heads, in action-vector order


def brain(ctrl: Controller | None, ms: float) -> dict[str, Any]:
    """How a tank decided this step, for the live column.

    Args:
        ctrl: The tank's controller (None: a person drives it).
        ms: How long the decision took, in milliseconds.

    Returns:
        ``{"kind", "ms", "probs"}``: who decides (``human``, ``net``, ``code`` or ``bot``), the
        time, and for a policy network each head's action probabilities (else None).
    """
    if ctrl is None:
        return {"kind": "human", "ms": 0.0, "probs": None}
    probs = getattr(ctrl, "last_probs", None)  # kept by a NetController with keep_probs
    if not probs:
        return {"kind": ctrl.kind, "ms": round(ms, 2), "probs": None}
    # probs[h] is [1, n_actions]: the policy's softmax over head h's actions
    head_probs: dict[str, list[float]] = {}
    for head, p in zip(HEADS, probs):
        rounded = []
        for v in p[0].tolist():
            rounded.append(round(float(v), 3))
        head_probs[head] = rounded
    return {"kind": ctrl.kind, "ms": round(ms, 2), "probs": head_probs}


def critic_value(ctrl: Controller | None) -> float | None:
    """The critic's estimate at the controller's latest decision (about -1 = expects to lose,
    +1 = expects to win); None for scripted bots, LLM-written programs and humans."""
    if not isinstance(ctrl, NetController) or ctrl.last_value is None:
        return None
    return round(float(ctrl.last_value[0]), 3)


class GameSession:
    """Steps the shared environment code; tank 0 is the human unless ``controller_a``. The
    dodge reflex (``env/reflex.py``) shields the agents' keys, never the human's."""

    def __init__(
        self,
        controller_b: Controller,
        map_grid: torch.Tensor,
        cfg: EnvConfig,
        seed: int,
        controller_a: Controller | None = None,
        names: tuple[str, str] = ("You", "Agent"),
        colors: tuple[str, str] = ("#0f766e", "#c53030"),
    ) -> None:
        """Start a game on one map.

        Args:
            controller_b: The agent that drives tank 1.
            map_grid: Wall grid of the map, shape [size, size].
            cfg: Rules of the match (``rules.game_config``).
            seed: Seed of the arena (spawns, randomised physics).
            controller_a: The agent that drives tank 0 in Watch (None: a person plays it).
            names: Display names of tanks 0 and 1.
            colors: Display colours of tanks 0 and 1.
        """
        self.cfg = cfg
        self.names, self.colors = names, colors
        self.arena = TankArena(cfg, map_grid.unsqueeze(0), 1, "cpu", seed=seed)  # one arena
        self.obs, self.priv = self.arena.reset()
        self.ctrl_a, self.ctrl_b = controller_a, controller_b
        self.starts = torch.ones(1, dtype=torch.bool)  # True: an episode starts (reset memory)
        self.done = False
        self.winner: str | None = None
        self.started = time.time()
        self.episode: dict[str, int] = {}
        self.show_rehearsal = False  # dodge rehearsal overlay (switched by the client)
        self.reflex = True  # dodge reflex on the agents (the server's ``reflex`` query flag)

    @property
    def human(self) -> bool:
        """True when a person drives tank 0."""
        return self.ctrl_a is None

    def walls(self) -> list[list[int]]:
        """Map grid (sent once at session start)."""
        return self.arena.state.walls[0].int().tolist()

    @torch.no_grad()
    def tick(self, inp: HumanInput | None) -> dict[str, Any]:
        """Advance one control step.

        Args:
            inp: The person's latest input (ignored when two agents play).

        Returns:
            A ``state`` frame for the browser, or an ``end`` frame once the game is over.
        """
        if self.done:
            return {"type": "end", "winner": self.winner}
        state = self.arena.state
        # 1. tank 0's action: the person's keys mapped to the action heads, or its agent's
        t0 = time.perf_counter()
        if self.ctrl_a is None:
            action_a = torch.tensor([human_action(inp or HumanInput(), float(state.heading[0, 0]),
                                                  float(state.turret_rel[0, 0]))])
        else:
            action_a = self.ctrl_a.act(self.arena, 0, self.obs[:, 0], self.priv[:, 0],
                                       self.starts)
        # 2. tank 1's action from its agent (each decision is timed for the live column)
        t1 = time.perf_counter()
        action_b = self.ctrl_b.act(self.arena, 1, self.obs[:, 1], self.priv[:, 1], self.starts)
        t2 = time.perf_counter()
        values = [critic_value(self.ctrl_a), critic_value(self.ctrl_b)]
        brains = [brain(self.ctrl_a, 1000 * (t1 - t0)), brain(self.ctrl_b, 1000 * (t2 - t1))]
        acts = torch.stack([action_a, action_b], dim=1)  # [1 arena, 2 tanks, 4 heads]
        # 3. dodge rehearsal of the agent tanks under fire (for the reflex and the overlay)
        under_fire = self._rehearse() if self.reflex or self.show_rehearsal else []
        # 4. the reflex swaps an agent's drive/turn that a shell in flight would hit
        dodged: list[int] = []
        if self.reflex:
            shielded, dodged = shield_actions(acts[0], under_fire, self.ai_tanks)
            acts = shielded.unsqueeze(0)
        plans = self._overlay(under_fire, acts) if self.show_rehearsal else None
        # 5. step the arena
        step = self.arena.step(acts)
        if bool(step.done[0]):
            # 6. game over: keep the winner and the shot and hit counts for the game log
            return self._end(step.episode)
        # 7. the state frame: the arena as drawn, plus what each tank pressed and how it decided
        self.obs, self.priv = step.obs, step.priv
        self.starts = step.done
        frame = self.arena.render_state(0)
        frame.pop("walls")  # sent once, in the init message
        for k, tank in enumerate(frame["tanks"]):
            tank["name"], tank["color"], tank["value"] = self.names[k], self.colors[k], values[k]
            tank["keys"], tank["brain"] = acts[0, k].tolist(), brains[k]  # keys: as pressed
            tank["reflex"] = k in dodged  # the reflex swapped its drive/turn this step
        # value: tank 1's critic estimate (0 without one); zone: half-size of the shrinking
        # safe zone (m); lidar: tank 1's beam distances (its lidar features alternate distance
        # and an is-tank flag)
        layout = self.arena.layout
        lidar = []
        for distance in self.obs[0, 1, layout.lidar][0::2].tolist():
            lidar.append(round(distance, 3))
        frame.update(type="state", value=values[1] or 0.0,
                     zone=round(float(self.arena.zone_half()[0]), 3), lidar=lidar)
        if plans is not None:
            frame["rehearsal"] = plans
        return frame

    def _end(self, episode: EpisodeStats) -> dict[str, Any]:
        """Finish the game from the stats of the episode that ended; return the end frame."""
        self.done = True
        winner_slot = int(episode.winner[0])  # -1: a draw
        sides = ("human", "agent") if self.human else ("a", "b")
        self.winner = "draw" if winner_slot < 0 else sides[winner_slot]
        self.episode = {"length": int(episode.length[0]), "shots_a": int(episode.shots[0, 0]),
                        "shots_b": int(episode.shots[0, 1]), "hits_a": int(episode.dealt[0, 0]),
                        "hits_b": int(episode.dealt[0, 1])}
        return {"type": "end", "winner": self.winner, "t": self.episode["length"]}

    @property
    def ai_tanks(self) -> list[int]:
        """Tanks an agent drives (rehearsed and shielded); a human's tank is neither."""
        return [1] if self.human else [0, 1]

    def _rehearse(self) -> list[Rehearsal]:
        """Dodge rehearsal of each agent tank under fire, at the state it has just decided in."""
        with torch.inference_mode():  # read-only: skips autograd bookkeeping
            return rehearse(self.arena.state, self.arena.cfg, self.ai_tanks)

    def _overlay(self, plans: list[Rehearsal], acts: torch.Tensor) -> list[dict[str, Any]]:
        """The rehearsal overlay (``t`` is the previous frame's) with the keys each agent
        pressed (``acts [1, 2, 4]``, after the reflex)."""
        t = int(self.arena.state.t[0])
        payload = []
        for plan in plans:
            entry = dict(plan.to_json())
            entry["t"] = t
            entry["pressed"] = acts[0, plan.tank].tolist()
            payload.append(entry)
        return payload

    def close(self) -> None:
        """Stop sandbox workers of LLM-written programs."""
        for ctrl in (self.ctrl_a, self.ctrl_b):
            close = getattr(ctrl, "close", None)
            if close is not None:
                close()

    def summary(self) -> dict[str, Any]:
        """Fields for the game log."""
        ep = self.episode
        return {"winner": self.winner, "duration_s": round(time.time() - self.started, 2),
                "human_shots": ep.get("shots_a"), "human_hits": ep.get("hits_a"),
                "agent_shots": ep.get("shots_b"), "agent_hits": ep.get("hits_b")}
