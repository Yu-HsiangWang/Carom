"""Dueling Q-network over the joint action space, on the MLP frame-stack body (for DQN).

The 4 factorized action heads (3 x 3 x 3 x 2 options under classic rules) are flattened into
54 joint actions, so DQN can take one argmax over Q(s, a).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch
from torch import nn

from carom.env.obs import ObsLayout
from carom.models.base import ModelConfig, PolicyNet, PolicyOutput, init_linear, mlp
from carom.models.distributions import ACTION_SPLITS
from carom.models.mlp_stack import stack_frames
from carom.models.registry import register_model

N_JOINT = math.prod(ACTION_SPLITS)  # 3 * 3 * 3 * 2 = 54 joint actions


def decode_joint(j: torch.Tensor) -> torch.Tensor:
    """Joint index ``[...]`` -> factorized actions ``[..., 4]``."""
    parts = []
    # peel off the last digit first: fire, then turret, turn and drive
    for n in reversed(ACTION_SPLITS):
        parts.append(j % n)
        j = torch.div(j, n, rounding_mode="floor")
    return torch.stack(parts[::-1], dim=-1)


def max_marginals(q: torch.Tensor) -> torch.Tensor:
    """Per-head max of Q over the other heads, ``[..., 54] -> [..., 11]``. The per-head
    argmax of these equals the joint argmax, so factorized tools see the greedy action."""
    grid = q.reshape(*q.shape[:-1], *ACTION_SPLITS)  # [..., 3, 3, 3, 2]
    lead = q.dim() - 1  # number of leading axes
    heads = []
    for i in range(len(ACTION_SPLITS)):
        # max over the axes of every other head -> [..., options of head i]
        others = []
        for d in range(len(ACTION_SPLITS)):
            if d != i:
                others.append(lead + d)
        heads.append(grid.amax(dim=others))
    return torch.cat(heads, dim=-1)


@register_model("q_stack")
class QStack(PolicyNet):
    """``Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)`` (dueling, Wang et al. 2016) over the
    54 joint actions; the input is the same ``frame_stack`` history as ``mlp_stack``.

    ``forward`` returns the max-marginals of Q as ``logits`` and ``max_a Q`` as ``value``,
    so the PolicyNet interface holds; ``act`` is greedy (exploration lives in the trainer).
    """

    def __init__(self, cfg: ModelConfig, layout: ObsLayout) -> None:
        super().__init__(cfg, layout)
        self.k = cfg.frame_stack
        self.state_dim = (self.k - 1) * layout.dim  # the k-1 previous frames
        self.feature_dim = cfg.hidden
        # body: k stacked frames [k*D] -> hidden layer 1 [H] -> hidden layer 2 [H]
        self.enc = mlp([self.k * layout.dim, cfg.hidden, cfg.hidden])
        # value stream: [H] -> V(s) [1]
        self.value_head = init_linear(nn.Linear(cfg.hidden, 1), gain=1.0)
        # advantage stream: [H] -> A(s, a) for the 54 joint actions
        self.adv_head = init_linear(nn.Linear(cfg.hidden, N_JOINT), gain=0.01)

    def q_from_frames(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stacked frames ``[..., k*D]`` -> ``(Q [..., 54], features [..., H])``."""
        h = self.enc(frames)
        adv = self.adv_head(h)
        # subtracting the mean advantage makes V and A identifiable
        return self.value_head(h) + adv - adv.mean(dim=-1, keepdim=True), h

    def q_values(
        self, obs: torch.Tensor, state: torch.Tensor, starts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequence ``[T, B, D]`` -> ``(Q [T, B, 54], new state)``."""
        frames, hist = stack_frames(obs, state, starts, self.layout.dim)
        return self.q_from_frames(frames)[0], hist

    def forward(
        self, obs: torch.Tensor, priv: torch.Tensor, state: torch.Tensor, starts: torch.Tensor
    ) -> PolicyOutput:
        """PolicyNet view of Q: max-marginals as logits, ``max_a Q`` as value."""
        frames, hist = stack_frames(obs, state, starts, self.layout.dim)
        q, h = self.q_from_frames(frames)
        return PolicyOutput(max_marginals(q), q.max(dim=-1).values, hist, h)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        priv: torch.Tensor,
        state: torch.Tensor,
        starts: torch.Tensor,
        deterministic: bool = False,
        probs_out: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Greedy step: ``(actions [B,4], zeros [B], max Q [B], state [B,S])``. A greedy
        Q-network has no action probabilities, so ``probs_out`` stays empty."""
        q, hist = self.q_values(obs.unsqueeze(0), state, starts.unsqueeze(0))
        best = q[0].max(dim=-1)  # argmax_a Q(s, a) over the joint actions
        return decode_joint(best.indices), torch.zeros_like(best.values), best.values, hist
