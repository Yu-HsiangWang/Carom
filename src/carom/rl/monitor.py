"""Periodic evaluation against the scripted bots on validation maps (curves only;
never used for checkpoint selection)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import copy

import torch

from carom.agents.scripted import make_bot
from carom.env.config import EnvConfig
from carom.eval.controllers import NetController, ScriptedController
from carom.eval.match import play_matches
from carom.models import PolicyNet


def monitor_vs_bots(
    model: PolicyNet,
    env_cfg: EnvConfig,
    maps: torch.Tensor,
    bots: list[str],
    games: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Score (win + 0.5 draw) of a frozen copy of ``model`` against each bot."""
    net = copy.deepcopy(model).eval()
    out: dict[str, float] = {}
    for name in bots:
        bot = ScriptedController(make_bot(name, env_cfg, games // 2, device, seed=seed), name)
        r = play_matches(NetController(net, "agent"), bot, maps, games, env_cfg, device, seed)
        out[f"monitor/{name}_win"] = (r.wins_a + 0.5 * r.draws) / max(1, r.games)
    return out
