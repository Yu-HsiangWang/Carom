"""Showcase under the classic and Arena v1 rules: back-to-back free-for-all matches between
named agents, for the broadcast view and the demo video.

The server runs each match as a timed deathmatch (``docs/design.md`` section 17): dead tanks
respawn after 5 s and kills decide the winner. Every tank decides through its own controller;
the dodge reflex (``env/reflex.py``) may then swap a drive/turn that a shell in flight would
hit for the closest safe one. The rehearsal the reflex needs is computed once per control step
and also feeds the client's rehearsal overlay.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import random
from typing import Any

import torch

from carom.env.config import EnvConfig
from carom.env.ffa import DeathmatchConfig
from carom.env.ffa_batch import BatchedFFAArena
from carom.env.reflex import shield_actions
from carom.env.rehearsal import Rehearsal, rehearse
from carom.eval.controllers import Controller
from carom.web.model_cache import ModelCache
from carom.web.session import brain, critic_value

# Tank colours for registry entries without a "color".
PALETTE = ("#2b6cb0", "#c53030", "#2f855a", "#b7791f", "#6b46c1", "#0f766e")
FEED_SECONDS = 6.0  # how long a kill stays in the on-screen feed
FEED_LEN = 5  # most kills shown at once


class ShowcaseSession:
    """Plays ``rounds`` matches on random maps; controllers persist across matches.

    The scoreboard is cumulative: match wins, kills and deaths per agent.
    """

    def __init__(self, entries: list[dict[str, Any]], cache: ModelCache, maps: torch.Tensor,
                 cfg: EnvConfig, seed: int, rounds: int,
                 deathmatch: DeathmatchConfig | None = None) -> None:
        """Build every agent's controller and start the first match.

        Args:
            entries: Registry entries of the lineup, one tank each.
            cache: The server's model cache (makes the controllers).
            maps: Map bank, shape [n_maps, size, size]; each match draws one at random.
            cfg: Rules of the matches.
            seed: Seed of the map draws and the arenas.
            rounds: Number of matches to play.
            deathmatch: Timed-deathmatch settings (None: last tank standing wins).
        """
        self.entries, self.cache, self.maps, self.cfg = entries, cache, maps, cfg
        self.dm = deathmatch
        self.rng = random.Random(seed)
        self.rounds = rounds
        self.round = 0
        self.done = False
        # Display name and colour of each agent (the registry's, else its id and a palette
        # colour), its scoreboard row and its controller.
        self.names: list[str] = []
        self.colors: list[str] = []
        self.board: list[dict[str, Any]] = []
        for i, entry in enumerate(entries):
            name = entry.get("label") or entry["id"]
            color = entry.get("color") or PALETTE[i % len(PALETTE)]
            self.names.append(name)
            self.colors.append(color)
            self.board.append({"id": entry["id"], "name": name, "color": color, "wins": 0,
                               "kills": 0, "deaths": 0})
        self.controllers: list[Controller] = []
        for entry in entries:
            self.controllers.append(cache.controller(entry["id"]))
        self.map_idx = 0
        self.feed: list[dict[str, Any]] = []  # this match's kills
        self.show_rehearsal = False  # dodge rehearsal overlay (switched by the client)
        self.reflex = True  # dodge reflex on every tank (the server's ``reflex`` query flag)
        self._new_round()

    def agents(self) -> list[dict[str, Any]]:
        """Display info for the client."""
        info = []
        for i, entry in enumerate(self.entries):
            info.append({"id": entry["id"], "name": self.names[i], "color": self.colors[i],
                         "kind": entry.get("kind"), "tier": entry.get("tier"),
                         "subtitle": entry.get("subtitle", "")})
        return info

    def _new_round(self) -> None:
        """Start the next match on a random map; every controller forgets the last one."""
        self.round += 1
        self.map_idx = self.rng.randrange(len(self.maps))
        self.arena = BatchedFFAArena(self.cfg, self.maps[self.map_idx], len(self.entries),
                                     seed=self.rng.randrange(2**31), deathmatch=self.dm)
        self.arena.reset()
        self.feed = []
        for ctrl in self.controllers:
            ctrl.reset(torch.ones(1, dtype=torch.bool))

    def round_start(self) -> dict[str, Any]:
        """Message announcing the current round's map."""
        return {"type": "round_start", "round": self.round, "rounds": self.rounds,
                "map": self.map_idx, "walls": self.arena.state.walls[0].int().tolist()}

    def _feed_view(self) -> list[dict[str, Any]]:
        """Recent kills, newest first, with names and colors for the client."""
        now, hz = int(self.arena.state.t[0]), self.arena.steps_per_second
        # Kills from the last FEED_SECONDS seconds, then only the newest FEED_LEN of them.
        recent = []
        for kill in self.feed:
            if now - kill["t"] <= FEED_SECONDS * hz:
                recent.append(kill)
        recent = recent[-FEED_LEN:]
        feed = []
        for kill in reversed(recent):
            killer = kill["killer"]  # None: nobody's kill
            feed.append({"id": f"{kill['t']}-{kill['victim']}",
                         "killer": None if killer is None else self.names[killer],
                         "killer_color": None if killer is None else self.colors[killer],
                         "victim": self.names[kill["victim"]],
                         "victim_color": self.colors[kill["victim"]],
                         "ricochet": bool(kill.get("ricochet", False)),
                         "age": round((now - kill["t"]) / hz, 1)})
        return feed

    def _round_end(self, result: Any) -> dict[str, Any]:
        """Add a finished match (the arena's ``FFAStep``) to the scoreboard; return the
        ``round_end`` message."""
        if result.winner is not None:
            self.board[result.winner]["wins"] += 1
        for i in range(len(result.kills)):
            self.board[i]["kills"] += result.kills[i]
            self.board[i]["deaths"] += result.deaths[i]

        # Standings: most kills first, fewer deaths break ties.
        def standing(i: int) -> tuple[int, int]:
            return (-result.kills[i], result.deaths[i])

        order = sorted(range(len(self.names)), key=standing)
        standings = []
        for i in order:
            standings.append({"name": self.names[i], "color": self.colors[i],
                              "kills": result.kills[i], "deaths": result.deaths[i]})
        return {"type": "round_end", "round": self.round, "clock_steps": result.t,
                "winner": None if result.winner is None else self.names[result.winner],
                "kills": result.kills, "deaths": result.deaths, "standings": standings,
                "scoreboard": self.board}

    def tick(self, steps: int = 1) -> list[dict[str, Any]]:
        """Advance up to ``steps`` control steps (the viewer's speed-up).

        Args:
            steps: Control steps to play before the next frame.

        Returns:
            The messages to send: the ``state`` frame of the last step or, when a match ends
            within these steps, its ``round_end`` (and the next match's ``round_start``).
        """
        msgs: list[dict[str, Any]] = []
        plans = None
        dodged: list[int] = []
        acts = torch.ones(self.arena.T, 4, dtype=torch.long)  # T tanks x 4 action heads
        for k in range(steps):
            # 1. every tank decides through its own controller
            acts = self.arena.act_all(self.controllers)
            shown = k == steps - 1  # the step the client will see
            # 2. dodge rehearsal of the tanks under fire (for the reflex and the overlay)
            under_fire = (self._rehearse() if self.reflex or (self.show_rehearsal and shown)
                          else [])
            # 3. the reflex swaps a drive/turn that a shell in flight would hit
            if self.reflex:
                acts, dodged = shield_actions(acts, under_fire, range(self.arena.T))
            if self.show_rehearsal and shown:
                plans = self._overlay(under_fire, acts)
            # 4. step the arena and keep its kills for the feed
            step = self.arena.step(acts)
            self.feed.extend(step.feed)
            if not step.done:
                continue
            # 5. the match is over: score it, then finish or start the next one
            msgs.append(self._round_end(step))
            if self.round >= self.rounds:
                self.done = True
                return msgs
            self._new_round()
            msgs.append(self.round_start())
            return msgs
        # 6. the frame of the last step, with each tank's value, keys and decision
        frame = self.arena.render_state(self.names)
        frame.pop("walls")  # sent once per match (in init, then in each round_start)
        for i in range(len(self.controllers)):
            tank = frame["tanks"][i]
            ctrl = self.controllers[i]
            acted = tank["alive"] and not self.arena.starts[i]  # decided since its last spawn
            tank["value"] = critic_value(ctrl) if acted else None
            tank["keys"] = acts[i].tolist()  # what it pressed, after the reflex
            tank["reflex"] = i in dodged  # the reflex swapped its drive/turn this step
            tank["brain"] = (brain(ctrl, self.arena.decide_ms[i]) if acted else
                             {"kind": ctrl.kind, "ms": 0.0, "probs": None})
        # A deathmatch has a clock; otherwise the time left comes from the step budget.
        hz = self.arena.steps_per_second
        if frame["clock"] is not None:
            seconds_left = frame["clock"]
        else:
            seconds_left = (self.cfg.max_steps - frame["t"]) / hz
        frame.update(type="state", round=self.round, colors=self.colors,
                     time_left=round(seconds_left, 1), feed=self._feed_view())
        if plans is not None:
            frame["rehearsal"] = plans
        msgs.append(frame)
        return msgs

    def _rehearse(self) -> list[Rehearsal]:
        """Dodge rehearsal of each tank under fire, at the state it has just decided in."""
        with torch.inference_mode():  # read-only: skips autograd bookkeeping
            return rehearse(self.arena.state, self.arena.cfg, range(self.arena.T))

    def _overlay(self, plans: list[Rehearsal], acts: torch.Tensor) -> list[dict[str, Any]]:
        """The rehearsal overlay: each plan with its step and the keys the tank pressed
        (``acts [T, 4]``, after the reflex)."""
        t = int(self.arena.state.t[0])
        payload = []
        for plan in plans:
            entry = dict(plan.to_json())
            entry["t"] = t
            entry["pressed"] = acts[plan.tank].tolist()
            payload.append(entry)
        return payload

    def close(self) -> None:
        """Stop sandbox workers of code controllers."""
        for ctrl in self.controllers:
            close = getattr(ctrl, "close", None)
            if close is not None:
                close()
