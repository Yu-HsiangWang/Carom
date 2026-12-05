"""Generalized advantage estimation (GAE, Schulman et al., 2016): the advantages and value
targets that PPO trains on, computed once per rollout at the end of ``collect_rollout``."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and value targets for a rollout.

    Args:
        rewards: Rewards, shape [T, B] (T steps, B parallel games).
        values: Value estimates V(s_t), shape [T, B].
        dones: True where the episode ended at step t (no bootstrapping past it).
        last_value: V(s_T), the value of the observation after the last step, shape [B].
        gamma: Discount factor.
        lam: GAE lambda (0 = one-step TD error, 1 = Monte Carlo return).

    Returns:
        advantages, returns: both shape [T, B]; returns = advantages + values.
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    # Walk backwards through time, accumulating discounted TD errors.
    for t in reversed(range(num_steps)):
        next_value = last_value if t == num_steps - 1 else values[t + 1]
        not_done = 1.0 - dones[t].float()
        # 1. TD error: delta = r + gamma * V(s') - V(s)
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        # 2. GAE: A_t = delta_t + gamma * lambda * A_{t+1}, reset at episode ends
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
    return advantages, advantages + values
