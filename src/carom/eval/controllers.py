"""Uniform controller interface over learned policies, scripted bots and LLM-written programs.

A controller drives one tank slot in N arenas at once. Matches, tournaments, the dodge tests
and the web app all play through this interface.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from abc import ABC, abstractmethod
from typing import Any

import torch

from carom.agents.scripted import ScriptedPolicy, make_bot
from carom.env.arena import TankArena
from carom.env.config import EnvConfig
from carom.models import PolicyNet
from carom.rl.checkpoint import load_policy


class Controller(ABC):
    """Chooses actions for one side of a fixed set of N arenas (stateful per arena)."""

    name: str
    kind: str = "bot"  # what decides: "net", "code" (an LLM-written program) or "bot"

    @abstractmethod
    def reset(self, mask: torch.Tensor) -> None:
        """Forget per-arena memory where ``mask`` (a new episode started)."""

    @abstractmethod
    def act(
        self,
        arena: TankArena,
        side: int,
        obs: torch.Tensor,
        priv: torch.Tensor,
        starts: torch.Tensor,
    ) -> torch.Tensor:
        """Long actions ``[N, 4]`` given this side's ``obs [N, D]`` and ``priv [N, Q]``."""

    @abstractmethod
    def clone(self, num_envs: int) -> "Controller":
        """Fresh controller with the same policy and seeds but empty memory."""


class NetController(Controller):
    """Wraps a PolicyNet; keeps one recurrent state per arena. With ``keep_probs`` it also
    keeps each head's action probabilities from its latest decision (the app shows them)."""

    kind = "net"

    def __init__(self, model: PolicyNet, name: str, deterministic: bool = False,
                 keep_probs: bool = False) -> None:
        self.model = model.eval()
        self.name = name
        self.deterministic = deterministic
        self.keep_probs = keep_probs
        self.state: torch.Tensor | None = None
        self.pending: torch.Tensor | None = None
        self.last_value: torch.Tensor | None = None
        self.last_probs: list[torch.Tensor] | None = None

    def reset(self, mask: torch.Tensor) -> None:
        self.pending = mask.clone() if self.pending is None else self.pending | mask

    def act(
        self,
        arena: TankArena,
        side: int,
        obs: torch.Tensor,
        priv: torch.Tensor,
        starts: torch.Tensor,
    ) -> torch.Tensor:
        n = obs.shape[0]
        if self.state is None or self.state.shape[0] != n:
            # first call, or a new number of arenas: fresh memory everywhere
            self.state = self.model.initial_state(n, obs.device)
            starts = torch.ones_like(starts)
        if self.pending is not None:
            # arenas reset since the last call start a new episode (memory is cleared)
            starts = starts | self.pending.to(starts.device)
            self.pending = None
        probs: list[torch.Tensor] | None = [] if self.keep_probs else None
        actions, _, self.last_value, self.state = self.model.act(obs, priv, self.state, starts,
                                                                 self.deterministic, probs)
        self.last_probs = probs or None
        return actions

    def clone(self, num_envs: int) -> "NetController":
        return NetController(self.model, self.name, self.deterministic, self.keep_probs)


class ScriptedController(Controller):
    """Wraps a ScriptedPolicy (which reads the arena state directly)."""

    def __init__(self, bot: ScriptedPolicy, name: str) -> None:
        self.bot = bot
        self.name = name
        self._seed = int(bot.gen.initial_seed())

    def reset(self, mask: torch.Tensor) -> None:
        self.bot.reset(mask)

    def act(
        self,
        arena: TankArena,
        side: int,
        obs: torch.Tensor,
        priv: torch.Tensor,
        starts: torch.Tensor,
    ) -> torch.Tensor:
        return self.bot.act(arena.state, side)

    def clone(self, num_envs: int) -> "ScriptedController":
        bot = make_bot(self.bot.name, self.bot.cfg, num_envs, self.bot.device, seed=self._seed)
        return ScriptedController(bot, self.name)


def make_controller(
    entry: dict[str, Any], cfg: EnvConfig, num_envs: int, device: str | torch.device
) -> Controller:
    """Build from ``{"id", "kind": "net"|"scripted"|"code", "path"|"bot", "seed"?}``
    (``code`` = an LLM-written controller program)."""
    if entry["kind"] == "net":
        model, _ = load_policy(entry["path"], device)
        return NetController(model, entry["id"], bool(entry.get("deterministic", False)))
    if entry["kind"] == "scripted":
        bot = make_bot(entry["bot"], cfg, num_envs, device, seed=int(entry.get("seed", 0)))
        return ScriptedController(bot, entry["id"])
    if entry["kind"] == "code":
        # imported here: CodeController subclasses Controller, so a top-level import would loop
        from pathlib import Path

        from carom.agents.codegen.controller import CodeController

        return CodeController(Path(entry["path"]).read_text(), entry["id"], num_envs)
    raise ValueError(f"unknown controller kind {entry['kind']!r}")
