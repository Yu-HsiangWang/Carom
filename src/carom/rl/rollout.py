"""Experience collection for PPO: one rollout of the batched arena.

One or more learners (the league has three) share the arenas. Each learner drives its own agent
rows and fills its own ``RolloutBuffer``; its ``OpponentManager`` drives the rows it plays
against. Agent rows are flattened as ``row = env * 2 + side``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from carom.env.arena import StepResult, TankArena
from carom.models import ModelConfig, PolicyNet
from carom.rl.buffer import RolloutBuffer
from carom.rl.gae import compute_gae
from carom.rl.opponents import OpponentManager
from carom.rl.ppo import PPOConfig


@dataclass
class LearnerContext:
    """One trainable policy with its optimizer, opponents, and arena slice."""

    name: str  # role name, also the prefix of its metrics ("main", "main_exploiter", ...)
    model: PolicyNet
    model_cfg: ModelConfig
    updater: Any  # PPOUpdater, or DQNLearner for the off-policy trainer
    manager: OpponentManager  # picks and runs this learner's opponents
    env_ids: torch.Tensor  # the arenas this learner plays in
    state: torch.Tensor  # recurrent state for every global agent row [2N, S]
    buffer: RolloutBuffer | None = None  # the latest rollout
    env_steps: int = 0  # agent-steps collected so far
    rows: torch.Tensor | None = None  # agent rows the learner drives in the latest rollout


@dataclass
class Carry:
    """Environment state carried between rollouts."""

    obs: torch.Tensor  # [N, 2, D]
    priv: torch.Tensor  # [N, 2, Q]
    starts: torch.Tensor  # [2N] bool, True where the next step opens an episode


def collect_rollout(
    arena: TankArena,
    contexts: list[LearnerContext],
    carry: Carry,
    ppo: PPOConfig,
    amp: bool,
    on_step: Callable[[StepResult], None] | None = None,
) -> tuple[Carry, dict[str, float]]:
    """Run ``ppo.rollout_len`` arena steps and fill every learner's rollout buffer.

    Args:
        arena: The batched arena of ``N`` games, two tanks each.
        contexts: The learners sharing the arena.
        carry: Observations and episode-start flags left by the previous rollout.
        ppo: PPO settings (rollout and chunk length, gamma, GAE lambda).
        amp: Run the networks under bfloat16 autocast.
        on_step: Optional callback on every ``StepResult`` (OmniReset feedback, tests).

    Returns:
        carry, tallies: the state for the next rollout, and finished-episode counts with keys
        prefixed by the learner's name.
    """
    n, num_steps = arena.num_envs, ppo.rollout_len
    layout = arena.layout
    dev = arena.device
    for ctx in contexts:
        ctx.rows = ctx.manager.learner_rows()
        ctx.buffer = RolloutBuffer(num_steps, len(ctx.rows), layout.dim, layout.priv_dim,
                                   ctx.model.state_dim, ppo.chunk_len, dev)
    tallies: dict[str, float] = defaultdict(float)
    obs = carry.obs.reshape(2 * n, layout.dim)
    priv = carry.priv.reshape(2 * n, layout.priv_dim)
    starts = carry.starts
    autocast = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp)
    res: StepResult | None = None
    for t in range(num_steps):
        actions = torch.zeros(2 * n, 4, dtype=torch.long, device=dev)
        pending = []
        for ctx in contexts:
            rows = ctx.rows
            assert rows is not None
            # 1. the learner samples actions for its rows and advances its recurrent state
            before = ctx.state[rows]
            with autocast:
                a, logp, v, new_state = ctx.model.act(obs[rows], priv[rows], before, starts[rows])
            ctx.state[rows] = new_state.float()
            actions[rows] = a
            # the state before the step is kept at chunk starts, so PPO can replay each chunk
            keep = before if t % ppo.chunk_len == 0 else None
            pending.append((ctx, obs[rows], priv[rows], a, logp.float(), v.float(), starts[rows],
                            keep))
            # 2. its opponents act on their rows
            opp = ctx.manager.opponent_rows()
            if len(opp):
                with autocast:
                    actions[opp] = ctx.manager.opponent_actions(obs[opp], priv[opp], starts[opp],
                                                                arena=arena)
        # 3. step every arena at once
        res = arena.step(actions.view(n, 2, 4))
        if on_step is not None:
            on_step(res)
        # 4. store the transitions; an arena's done flag ends the episode of both its tanks
        reward = res.reward.reshape(2 * n)
        done_rows = res.done.repeat_interleave(2)
        for ctx, o, p, a, lp, v, st, keep in pending:
            assert ctx.buffer is not None and ctx.rows is not None
            ctx.buffer.store(t, o, p, a, lp, v, reward[ctx.rows], done_rows[ctx.rows], st, keep)
        # 5. count the finished episodes; the arena restarts them, so the next step is a start
        if bool(res.done.any()):
            for ctx in contexts:
                tally_episodes(tallies, ctx, res)
        obs = res.obs.reshape(2 * n, layout.dim)
        priv = res.priv.reshape(2 * n, layout.priv_dim)
        starts = done_rows
    # Bootstrap with the value of the observation after the last step, then run GAE.
    for ctx in contexts:
        assert ctx.buffer is not None and ctx.rows is not None
        rows = ctx.rows
        with autocast:
            _, _, last_value, _ = ctx.model.act(obs[rows], priv[rows], ctx.state[rows].clone(),
                                                starts[rows])
        buf = ctx.buffer
        buf.advantages, buf.returns = compute_gae(buf.rewards, buf.values, buf.dones,
                                                  last_value.float(), ppo.gamma, ppo.gae_lambda)
        ctx.env_steps += num_steps * len(rows)
    assert res is not None
    return Carry(res.obs, res.priv, starts), dict(tallies)


def tally_episodes(tallies: dict[str, float], ctx: LearnerContext, res: StepResult) -> None:
    """Add finished episodes of ``ctx``'s arenas to ``tallies`` (keys prefixed by name)."""
    done = res.done[ctx.env_ids]
    if not bool(done.any()):
        return
    ids = ctx.env_ids[done]
    ep = res.episode
    prefix = ctx.name
    tallies[f"{prefix}/episodes"] += float(len(ids))
    tallies[f"{prefix}/len_sum"] += float(ep.length[ids].sum())
    tallies[f"{prefix}/shots"] += float(ep.shots[ids, 0].sum())  # side 0 is always the learner
    tallies[f"{prefix}/dealt"] += float(ep.dealt[ids, 0].sum())
    tallies[f"{prefix}/draws"] += float((ep.winner[ids] == -1).sum())
    tallies[f"{prefix}/ricochet_kills"] += float(ep.ricochet_kill[ids].sum())
    for k, v in ctx.manager.record(res.done, ep.winner).items():
        tallies[f"{prefix}/{k}"] += v
