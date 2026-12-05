"""Factorized categorical distribution over the 4 discrete action heads.

Drive, turn and turret always have 3 options; the fire head has ``volley_max + 1``
(2 under classic rules: hold or fire; 6 under Arena rules: hold or 1-5 shells), so the
split is inferred from the logit width.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch

ACTION_SPLITS: tuple[int, ...] = (3, 3, 3, 2)  # classic rules: drive, turn, turret, fire
N_LOGITS = sum(ACTION_SPLITS)  # 11
_MOVE = (3, 3, 3)  # drive, turn and turret heads


def action_splits(fire_options: int) -> tuple[int, ...]:
    """Head sizes for a fire head with ``fire_options`` choices."""
    return _MOVE + (fire_options,)


class FactorizedCategorical:
    """Independent categoricals for drive, turn, turret, fire.

    The heads are independent, so the joint log-probability and the entropy are sums over
    the heads.
    """

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        splits = action_splits(logits.shape[-1] - sum(_MOVE))
        # per-head log-probabilities in float32: a list of [..., options]
        self.logp: list[torch.Tensor] = []
        for head_logits in torch.split(logits, list(splits), dim=-1):
            self.logp.append(torch.log_softmax(head_logits.float(), dim=-1))

    def sample(self) -> torch.Tensor:
        """Sample long actions ``[..., 4]`` with the Gumbel-max trick."""
        actions = []
        for lp in self.logp:
            # argmax(log p + g) with Gumbel noise g = -log(-log(u)), u ~ U(0, 1), samples from p
            u = torch.rand_like(lp).clamp_(1e-9, 1.0 - 1e-9)
            actions.append(torch.argmax(lp - torch.log(-torch.log(u)), dim=-1))
        return torch.stack(actions, dim=-1)

    def mode(self) -> torch.Tensor:
        """Most likely action per head ``[..., 4]``."""
        best = []
        for lp in self.logp:
            best.append(lp.argmax(-1))
        return torch.stack(best, dim=-1)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Joint log-probability ``[...]`` of long actions ``[..., 4]``."""
        head_logps = []
        for i, lp in enumerate(self.logp):
            # log p of the option chosen in head i
            head_logps.append(lp.gather(-1, actions[..., i : i + 1]).squeeze(-1))
        return sum(head_logps)  # type: ignore[return-value]

    def entropy(self) -> torch.Tensor:
        """Sum of per-head entropies ``[...]``: H = -sum_a p(a) log p(a)."""
        head_entropies = []
        for lp in self.logp:
            head_entropies.append(-(lp.exp() * lp).sum(-1))
        return sum(head_entropies)  # type: ignore[return-value]
