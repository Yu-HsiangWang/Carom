"""Arena v2 matches between controllers, one per tank slot.

Used to try out and pick LLM-written programs (``agents/codegen/generate2.py``) and for
headless showcase matches. ``net_controller`` also lets an Arena v1 duel network play Arena v2.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from carom.env.brawl import BrawlArena
from carom.env.brawl_obs import brawl_layout
from carom.env.config import EnvConfig, arena2_config
from carom.eval.controllers import Controller, NetController
from carom.models import ModelConfig, PolicyNet, build_model
from carom.models.entity_gru2 import EntityGRU2, warm_start_from_v1
from carom.rl.checkpoint import load_policy


def v1_policy_as_v2(path: str | Path, device: str = "cpu") -> PolicyNet:
    """An Arena v1 network (a ``final.pt`` of the Arena v1 training or the Dodger imitation) as
    an Arena v2 policy. It plays exactly as in its duels against the nearest enemy-like input
    and ignores power-ups."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    # the v1 network's sizes, built as the v2 architecture and warm-started from its weights
    mcfg = replace(ModelConfig(**payload["model_cfg"]), name="entity_gru2")
    model = build_model(mcfg, brawl_layout(arena2_config()))  # type: ignore[arg-type]
    assert isinstance(model, EntityGRU2)
    warm_start_from_v1(model, payload["state_dict"])
    return model.to(device).eval()


def net_controller(path: str | Path, name: str, device: str = "cpu") -> NetController:
    """A controller for a v1 or v2 network checkpoint."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload["model_cfg"]["name"] == "entity_gru2":
        model, _ = load_policy(path, device)
    else:
        model = v1_policy_as_v2(path, device)
    return NetController(model, name)


def play_brawl(controllers: list[Controller], maps: torch.Tensor, n_arenas: int = 2,
               seconds: float = 60.0, seed: int = 0, cfg: EnvConfig | None = None,
               ) -> dict[str, Any]:
    """Play one timed match per arena, with tank slot i driven by ``controllers[i]``.

    Args:
        controllers: One controller per tank; the match has ``len(controllers)`` tanks.
        maps: Arena v2 map bank; each arena draws its map from it.
        n_arenas: Matches played at once.
        seconds: Match length in game seconds.
        seed: Arena seed.
        cfg: Arena v2 config (default: ``arena2_config()`` without domain randomization).

    Returns:
        Per-slot ``points``, ``kills``, ``deaths`` and ``self_kills`` summed over the arenas,
        each arena's ``winners``, and the ``seconds`` and ``arenas`` played.
    """
    base = cfg if cfg is not None else replace(arena2_config(), dr_enabled=False)
    # control steps per match = seconds * physics steps per second / physics steps per action
    steps = round(seconds * base.physics_hz / base.action_repeat)
    run_cfg = replace(base, max_steps=steps, n_tanks=len(controllers))
    arena = BrawlArena(run_cfg, maps, n_arenas, seed=seed)
    obs, priv = arena.reset()
    n_tanks = arena.n_tanks
    starts = torch.ones(n_arenas, n_tanks, dtype=torch.bool)
    for c in controllers:
        c.reset(torch.ones(n_arenas, dtype=torch.bool))
    for _ in range(steps):
        # 1. every controller picks the actions of its own tank: [n_arenas, n_tanks, 4]
        tank_acts = []
        for i, c in enumerate(controllers):
            tank_acts.append(c.act(arena, i, obs[:, i], priv[:, i], starts[:, i]))  # type: ignore[arg-type]
        acts = torch.stack(tank_acts, dim=1)
        # 2. step all arenas
        step = arena.step(acts)
        obs, priv = step.obs, step.priv
        starts = torch.zeros(n_arenas, n_tanks, dtype=torch.bool)
        # 3. the matches are timed, so every arena ends on the last step
        if bool(step.done.all()):
            stats = step.episode
            return {"points": stats.points.sum(0).tolist(), "kills": stats.kills.sum(0).tolist(),
                    "deaths": stats.deaths.sum(0).tolist(),
                    "self_kills": stats.self_kills.sum(0).tolist(),
                    "winners": stats.winner.tolist(), "seconds": seconds, "arenas": n_arenas}
    raise RuntimeError("match did not finish")
