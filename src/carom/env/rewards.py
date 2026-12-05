"""Zero-sum duel rewards: +1 for a win, -1 for a loss, plus annealed hit shaping.

The other reward terms live next to the state they read: the dense reward's potential-based
aim and zone shaping in ``env/arena.py`` (``_potential``), and the Arena v2 brawl rewards in
``env/brawl.py`` (``BrawlReward``), with their presets (binary, sparse, dense, kda, hunt) in
``cli/brawl_train.py`` (``REWARDS``).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch

from carom.env.physics import ShellEvents


def compute_rewards(
    ev: ShellEvents, winner: torch.Tensor, done: torch.Tensor, hit_coef: float
) -> torch.Tensor:
    """Per-tank rewards ``[N, 2]`` for one control step.

    Shaping: ``r_i = hit_coef * (damage_j - damage_i)``, counting all damage sources
    (self-hits and the safe zone included), so the game stays zero-sum. Terminal: +1 winner,
    -1 loser, 0 for a draw (timeout or simultaneous death).

    Args:
        ev: Damage events of the step (``ev.damage`` is the damage each tank received).
        winner: Long ``[N]``: the winning tank, or -1 for none.
        done: Bool ``[N]``: the episode ended this step.
        hit_coef: Shaping reward per point of damage.
    """
    damage = ev.damage.float()
    shaped = hit_coef * (damage.flip(1) - damage)
    sign = torch.tensor([1.0, -1.0], device=damage.device)  # (tank 0, tank 1) if tank 0 won
    outcome = torch.zeros_like(shaped)
    outcome = torch.where((done & (winner == 0)).unsqueeze(1), sign.expand_as(outcome), outcome)
    outcome = torch.where((done & (winner == 1)).unsqueeze(1), -sign.expand_as(outcome), outcome)
    return shaped + outcome
