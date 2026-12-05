"""Watch and Play under Arena v2 rules: a three-minute two-tank brawl on a 33 m maze with
power-ups and respawns; most points wins. Tank 0 is the person unless ``controller_a``; the
dodge reflex (System 0) shields the agents' keys, never the person's, and agents trained with
System-0 aim (``aim``) play with it."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import time
from typing import Any

import torch

from carom.env.config import EnvConfig
from carom.eval.controllers import Controller
from carom.web.brawl_common import BrawlTable, feed_view
from carom.web.protocol import HumanInput, human_action


class BrawlGameSession:
    """Same interface as ``session.GameSession`` (``tick``, ``walls``, ``summary``)."""

    def __init__(self, controller_b: Controller, maps: torch.Tensor, cfg: EnvConfig, seed: int,
                 controller_a: Controller | None = None,
                 names: tuple[str, str] = ("You", "Agent"),
                 colors: tuple[str, str] = ("#0f766e", "#c53030"),
                 aim: tuple[bool, bool] = (False, False)) -> None:
        self.table = BrawlTable(cfg, maps, [controller_a, controller_b], seed)
        # System-0 aim helps an agent trained with it, never a person.
        agents = (controller_a is not None, True)
        aim_slots = []
        for i in range(2):
            if aim[i] and agents[i]:
                aim_slots.append(i)
        self.table.aim_slots = aim_slots
        self.names, self.colors = list(names), list(colors)
        self.human = controller_a is None
        self.done = False
        self.winner: str | None = None
        self.started = time.time()
        self.events: list[dict[str, Any]] = []
        self.episode: dict[str, Any] = {}

    @property
    def show_rehearsal(self) -> bool:
        """Dodge rehearsal overlay (switched by the client)."""
        return self.table.show_rehearsal

    @show_rehearsal.setter
    def show_rehearsal(self, on: bool) -> None:
        self.table.show_rehearsal = on

    @property
    def reflex(self) -> bool:
        """Dodge reflex on the agents (the server's ``reflex`` query flag)."""
        return self.table.reflex

    @reflex.setter
    def reflex(self, on: bool) -> None:
        self.table.reflex = on

    def walls(self) -> list[list[int]]:
        """Map grid (sent once at session start)."""
        return self.table.arena.state.walls[0].int().tolist()

    @torch.no_grad()
    def tick(self, inp: HumanInput | None) -> dict[str, Any]:
        """Advance one control step and return a state (or end) frame."""
        if self.done:
            return {"type": "end", "winner": self.winner}
        table, state = self.table, self.table.arena.state
        # 1. both slots decide: the person's keys mapped to the action heads, or the agents'
        keys = (human_action(inp or HumanInput(), float(state.heading[0, 0]),
                             float(state.turret_rel[0, 0]))
                if self.human else None)
        acts = table.decide(keys)
        # 2. dodge rehearsal for the overlay, then System 0 (reflex and aim) on the agents
        under_fire = table.rehearse() if table.show_rehearsal else []
        acts, dodged = table.shield(acts)
        plans = table.overlay(under_fire, acts) if table.show_rehearsal else None
        # 3. step the arena and keep this step's kills for the feed
        step = table.arena.step(acts)
        table.obs, table.priv = step.obs, step.priv
        self.events.extend(table.arena.feed)
        table.arena.feed.clear()
        if bool(step.done[0]):
            return self._end(step.episode)
        # 4. the state frame
        frame = table.frame(self.names, self.colors, acts, dodged)
        hz = table.cfg.physics_hz / table.cfg.action_repeat  # control steps per second
        frame.update(type="state", time_left=frame["clock"], colors=self.colors,
                     feed=feed_view(self.events, frame["t"], self.names, self.colors, hz))
        if plans is not None:
            frame["rehearsal"] = plans
        return frame

    def _end(self, episode: Any) -> dict[str, Any]:
        """Finish the game (``episode``: the arena's ``BrawlStats``); return the end frame."""
        points = []
        for v in episode.points[0, :2].tolist():
            points.append(float(v))
        sides = ("human", "agent") if self.human else ("a", "b")
        self.done = True
        # Most points wins.
        if points[0] == points[1]:
            self.winner = "draw"
        elif points[0] > points[1]:
            self.winner = sides[0]
        else:
            self.winner = sides[1]
        shots, kills = episode.shots[0, :2].tolist(), episode.kills[0, :2].tolist()
        self.episode = {"length": int(episode.length[0]), "shots_a": shots[0],
                        "shots_b": shots[1], "hits_a": kills[0], "hits_b": kills[1],
                        "points": points}
        return {"type": "end", "winner": self.winner, "t": self.episode["length"],
                "points": points}

    def summary(self) -> dict[str, Any]:
        """Fields for the game log (hits: kills under Arena v2)."""
        ep = self.episode
        return {"winner": self.winner, "duration_s": round(time.time() - self.started, 2),
                "human_shots": ep.get("shots_a"), "human_hits": ep.get("hits_a"),
                "agent_shots": ep.get("shots_b"), "agent_hits": ep.get("hits_b"),
                "points": ep.get("points"), "rules": "arena_v2"}

    def close(self) -> None:
        """Stop sandbox workers of LLM-written programs."""
        self.table.close()
