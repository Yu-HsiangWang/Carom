"""Roll a trained policy against scripted opponents and record its recurrent features
next to the game state they might encode (for probes, counterfactuals, and the SAE)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from carom.agents.scripted import make_bot
from carom.env.arena import TankArena
from carom.env.config import EnvConfig
from carom.models import FactorizedCategorical
from carom.rl.checkpoint import load_policy

SINCE_CAP = 90  # "steps since the enemy was last visible" stops counting here
_INCOMING_RANGE = 3.0  # metres: a closing enemy shell nearer than this counts as incoming


@torch.no_grad()
def collect_rollouts(
    agent_ckpt: str | Path,
    opponents: list[str],
    maps: torch.Tensor,
    n_rows: int,
    cfg: EnvConfig,
    device: str | torch.device,
    seed: int,
    n_envs: int = 256,
) -> dict[str, np.ndarray]:
    """At least ``n_rows`` steps of (features, ground truth) for the agent in slot 0."""
    model, _ = load_policy(Path(agent_ckpt), device)
    arena = TankArena(cfg, maps, n_envs, device, seed=seed)
    lay = arena.layout
    obs, priv = arena.reset()
    bots = []  # opponent i is seeded with i
    for i, name in enumerate(opponents):
        bots.append(make_bot(name, cfg, n_envs, device, seed=i))
    which = torch.arange(n_envs, device=arena.device) % len(bots)
    state = model.initial_state(n_envs, arena.device)
    starts = torch.ones(n_envs, dtype=torch.bool, device=arena.device)
    since = torch.full((n_envs,), SINCE_CAP, device=arena.device)
    episode = torch.arange(n_envs, device=arena.device) * 100_000  # arena i counts from i * 1e5
    rows: dict[str, list[np.ndarray]] = defaultdict(list)
    total = 0
    while total < n_rows:
        # 1. the agent's network: recurrent features and a sampled action for slot 0
        out = model(obs[:, 0].unsqueeze(0), priv[:, 0].unsqueeze(0), state, starts.unsqueeze(0))
        state = out.state
        logits = out.logits[0].float()
        a0 = FactorizedCategorical(logits).sample()
        # 2. the ground truth: enemy visible, steps since it was seen, an enemy shell incoming
        visible = obs[:, 0, lay.enemy_mask] > 0.5
        since = torch.where(starts, torch.full_like(since, SINCE_CAP), since)
        since = torch.where(visible, torch.zeros_like(since), (since + 1).clamp(max=SINCE_CAP))
        s = arena.state
        rel = s.shell_pos[:, 1] - s.pos[:, 0].unsqueeze(1)  # enemy shells relative to the agent
        closing = (rel * s.shell_vel[:, 1]).sum(-1) < 0
        incoming = (s.shell_active[:, 1] & closing & (rel.norm(dim=-1) < _INCOMING_RANGE)).any(-1)
        # 3. one row per arena (enemy_rel: the enemy's position in the agent's frame, metres)
        rows["features"].append(out.features[0].float().cpu().numpy().astype(np.float16))
        rows["enemy_rel"].append((priv[:, 0, 0:2] * 16.0).cpu().numpy())
        rows["visible"].append(visible.long().cpu().numpy())
        rows["since_seen"].append(since.long().cpu().numpy())
        rows["shell_incoming"].append(incoming.long().cpu().numpy())
        rows["logits"].append(logits.cpu().numpy())
        rows["actions"].append(a0.cpu().numpy())
        rows["episode_id"].append(episode.cpu().numpy())
        # 4. arena i plays bot i % len(bots); step, and give finished episodes a new id
        bot_acts = []
        for b in bots:
            bot_acts.append(b.act(s, 1))
        acts = torch.stack(bot_acts)  # [B, N, 4]
        a1 = acts[which, torch.arange(n_envs, device=arena.device)]
        step = arena.step(torch.stack([a0, a1], dim=1))
        for b in bots:
            b.reset(step.done)
        episode = episode + step.done.long()
        obs, priv, starts = step.obs, step.priv, step.done
        total += n_envs
    # join each variable's per-step pieces into one array
    arrays = {}
    for key, pieces in rows.items():
        arrays[key] = np.concatenate(pieces)
    return arrays
