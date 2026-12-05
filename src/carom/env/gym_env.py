"""Single-arena Gymnasium wrapper: the agent drives tank 0 against a scripted bot."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from typing import Any

import gymnasium
import numpy as np
import torch
from gymnasium import spaces

from carom.agents.scripted import make_bot
from carom.env.arena import TankArena
from carom.env.config import EnvConfig
from carom.env.maps import load_maps


class TankDuelEnv(gymnasium.Env):
    """Gymnasium ``Env`` over one arena. Uses autoreset internally: after
    ``terminated``, the returned observation already belongs to the next episode.

    Args:
        maps: Map pool (default: the train split).
        opponent: Name of the scripted bot driving tank 1 (see ``agents.scripted.make_bot``).
        cfg: Game constants (default: ``EnvConfig()``).
        seed: Seed of the arena; the bot uses ``seed + 1``.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        maps: torch.Tensor | None = None,
        opponent: str = "random",
        cfg: EnvConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg if cfg is not None else EnvConfig()
        self.arena = TankArena(self.cfg, maps if maps is not None else load_maps("train"),
                               num_envs=1, seed=seed)
        self.opponent_name = opponent
        self.bot = make_bot(opponent, self.cfg, 1, "cpu", seed=seed + 1)
        dim = self.arena.layout.dim
        self.observation_space = spaces.Box(-2.0, 2.0, (dim,), np.float32)
        self.action_space = spaces.MultiDiscrete([3, 3, 3, 2])

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode."""
        super().reset(seed=seed)
        if seed is not None:
            self.arena.gen.manual_seed(seed)
            self.bot = make_bot(self.opponent_name, self.cfg, 1, "cpu", seed=seed + 1)
        obs, _ = self.arena.reset()
        self.bot.reset(torch.ones(1, dtype=torch.bool))
        return obs[0, 0].numpy().copy(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply the agent's MultiDiscrete action and the bot's action."""
        a0 = torch.as_tensor(np.asarray(action), dtype=torch.long).view(1, 4)
        a1 = self.bot.act(self.arena.state, side=1)
        step = self.arena.step(torch.stack([a0, a1], dim=1))
        terminated = bool(step.done[0])
        info: dict[str, Any] = {}
        if terminated:
            info["winner"] = int(step.episode.winner[0])
            self.bot.reset(step.done)
        return step.obs[0, 0].numpy().copy(), float(step.reward[0, 0]), terminated, False, info
