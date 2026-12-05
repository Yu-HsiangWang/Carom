"""Arena v2 showcase: back-to-back three-minute brawls between up to seven named agents, with
power-ups, kill points and the dodge reflex, for the broadcast view (rules: ``env/brawl.py``).

The scoreboard adds up points, kills, deaths and match wins over the matches.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import random
from typing import Any

import torch

from carom.env.config import EnvConfig
from carom.eval.controllers import Controller
from carom.web.brawl_common import BrawlTable, feed_view
from carom.web.model_cache import ModelCache

# Tank colours for registry entries without a "color".
PALETTE = ("#c05621", "#7c3aed", "#0f766e", "#6b46c1", "#2b6cb0", "#be185d", "#b7791f")


class BrawlShowcaseSession:
    """Plays ``rounds`` Arena v2 matches on random brawl mazes; controllers persist across
    matches."""

    def __init__(self, entries: list[dict[str, Any]], cache: ModelCache, maps: torch.Tensor,
                 cfg: EnvConfig, seed: int, rounds: int) -> None:
        """Build every agent's controller and start the first match.

        Args:
            entries: Registry entries of the lineup (at most seven), one tank slot each.
            cache: The server's model cache (makes the controllers).
            maps: Brawl map bank, shape [n_maps, size, size]; the arena draws one per match.
            cfg: Arena v2 rules of the matches (``rules.game_config``).
            seed: Seed of the arena.
            rounds: Number of matches to play.
        """
        self.entries, self.cache, self.rounds = entries, cache, rounds
        self.rng = random.Random(seed)
        # Display name and colour of each agent (the registry's, else its id and a palette
        # colour), and its scoreboard row.
        self.names: list[str] = []
        self.colors: list[str] = []
        self.board: list[dict[str, Any]] = []
        for i, entry in enumerate(entries):
            name = entry.get("label") or entry["id"]
            color = entry.get("color") or PALETTE[i % len(PALETTE)]
            self.names.append(name)
            self.colors.append(color)
            self.board.append({"id": entry["id"], "name": name, "color": color, "wins": 0,
                               "kills": 0, "deaths": 0, "points": 0.0})
        controllers: list[Controller | None] = []
        for entry in entries:
            controllers.append(cache.controller(entry["id"]))
        self.table = BrawlTable(cfg, maps, controllers, seed=self.rng.randrange(2**31))
        # Nets trained with System-0 aim always play with it.
        aim_slots = []
        for i, entry in enumerate(entries):
            if entry.get("system0") == "aim":
                aim_slots.append(i)
        self.table.aim_slots = aim_slots
        self.round, self.done = 1, False
        self.events: list[dict[str, Any]] = []  # this match's kills

    # ------------------------------------------------------------------ switches
    @property
    def show_rehearsal(self) -> bool:
        """Dodge rehearsal overlay (switched by the client)."""
        return self.table.show_rehearsal

    @show_rehearsal.setter
    def show_rehearsal(self, on: bool) -> None:
        self.table.show_rehearsal = on

    @property
    def reflex(self) -> bool:
        """Dodge reflex on every tank (the server's ``reflex`` query flag)."""
        return self.table.reflex

    @reflex.setter
    def reflex(self, on: bool) -> None:
        self.table.reflex = on

    # ------------------------------------------------------------------ messages
    def agents(self) -> list[dict[str, Any]]:
        """Display info for the client."""
        info = []
        for i, entry in enumerate(self.entries):
            info.append({"id": entry["id"], "name": self.names[i], "color": self.colors[i],
                         "kind": entry.get("kind"), "tier": entry.get("tier"),
                         "subtitle": entry.get("subtitle", "")})
        return info

    def round_start(self) -> dict[str, Any]:
        """Message announcing the current match's map (and the lineup's current names)."""
        arena = self.table.arena
        return {"type": "round_start", "round": self.round, "rounds": self.rounds,
                "map": int(arena.map_idx[0]), "walls": arena.state.walls[0].int().tolist(),
                "agents": self.agents()}

    def _round_end(self, episode: Any) -> dict[str, Any]:
        """Add a finished match (the arena's ``BrawlStats``) to the scoreboard; return the
        ``round_end`` message."""
        n_agents = self.table.used  # the lineup's slots; the others were parked
        points = []
        for v in episode.points[0, :n_agents].tolist():
            points.append(float(v))
        kills = episode.kills[0, :n_agents].tolist()
        deaths = episode.deaths[0, :n_agents].tolist()
        # The most points wins the match; a tie at the top has no winner.
        best = max(points)
        winner = points.index(best) if points.count(best) == 1 else None
        for i in range(n_agents):
            self.board[i]["points"] += points[i]
            self.board[i]["kills"] += kills[i]
            self.board[i]["deaths"] += deaths[i]
        if winner is not None:
            self.board[winner]["wins"] += 1

        # Standings: most points first, fewer deaths break ties.
        def standing(i: int) -> tuple[float, int]:
            return (-points[i], deaths[i])

        order = sorted(range(n_agents), key=standing)
        standings = []
        for i in order:
            standings.append({"name": self.names[i], "color": self.colors[i],
                              "points": points[i], "kills": kills[i], "deaths": deaths[i]})
        return {"type": "round_end", "round": self.round, "clock_steps": int(episode.length[0]),
                "winner": None if winner is None else self.names[winner],
                "points": points, "kills": kills, "deaths": deaths, "standings": standings,
                "scoreboard": self.board}

    # ------------------------------------------------------------------ stepping
    def tick(self, steps: int = 1) -> list[dict[str, Any]]:
        """Advance up to ``steps`` control steps (the viewer's speed-up).

        Args:
            steps: Control steps to play before the next frame.

        Returns:
            The messages to send: the ``state`` frame of the last step or, when a match ends
            within these steps, its ``round_end`` (and the next match's ``round_start``).
        """
        table, arena = self.table, self.table.arena
        msgs: list[dict[str, Any]] = []
        plans = None
        dodged: list[int] = []
        acts = torch.ones(1, arena.n_tanks, 4, dtype=torch.long)  # [1 arena, 7 slots, 4 heads]
        for k in range(steps):
            # 1. every slot's controller decides
            acts = table.decide()
            shown = k == steps - 1  # the step the client will see
            # 2. dodge rehearsal for the overlay (System 0 runs its own check in shield)
            under_fire = table.rehearse() if table.show_rehearsal and shown else []
            # 3. System 0: the dodge reflex, then lead aim on the aim slots
            acts, dodged = table.shield(acts)
            if table.show_rehearsal and shown:
                plans = table.overlay(under_fire, acts)
            # 4. step the arena and keep this step's kills for the feed
            step = arena.step(acts)
            table.obs, table.priv = step.obs, step.priv
            self.events.extend(arena.feed)
            arena.feed.clear()
            if not bool(step.done[0]):
                continue
            # 5. the match is over: score it, then finish or start the next match
            msgs.append(self._round_end(step.episode))
            if self.round >= self.rounds:
                self.done = True
                return msgs
            self._new_round()
            msgs.append(self.round_start())
            return msgs
        # 6. the frame of the last step
        frame = table.frame(self.names, self.colors, acts, dodged)
        hz = table.cfg.physics_hz / table.cfg.action_repeat  # control steps per second
        frame.update(type="state", round=self.round, colors=self.colors,
                     time_left=frame["clock"],
                     feed=feed_view(self.events, frame["t"], self.names, self.colors, hz))
        if plans is not None:
            frame["rehearsal"] = plans
        return msgs + [frame]

    def _new_round(self) -> None:
        """Start the next match."""
        self.round += 1
        self.events = []
        self.table.new_match()

    def close(self) -> None:
        """Stop sandbox workers of LLM-written programs."""
        self.table.close()
