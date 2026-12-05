"""MLP with a frame stack: short-term history but no recurrent memory."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch

from carom.env.obs import ObsLayout
from carom.models.base import ModelConfig, PolicyNet, PolicyOutput, mlp
from carom.models.registry import register_model


def stack_frames(
    obs: torch.Tensor, hist: torch.Tensor, starts: torch.Tensor, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame stacks for a ``[T, B, D]`` sequence: ``[o_t, o_{t-1}, ...]`` with zeros for
    frames before an episode start. ``hist [B, (k-1)*D]`` holds the previous frames.
    Returns ``(frames [T, B, k*D], new hist)``."""
    frames = []
    for t in range(obs.shape[0]):
        # 1. games whose episode starts at step t forget the previous frames
        hist = torch.where(starts[t].unsqueeze(-1), torch.zeros_like(hist), hist)
        # 2. the stack: the current frame, then the k-1 previous ones
        frames.append(torch.cat([obs[t], hist], dim=-1))
        # 3. push o_t to the front of the history and drop the oldest frame
        hist = torch.cat([obs[t], hist[:, :-dim]], dim=-1)
    return torch.stack(frames), hist


@register_model("mlp_stack")
class MLPStack(PolicyNet):
    """Concatenate the last ``frame_stack`` observations (zeros before the episode
    start) and feed them to an MLP. The state holds the previous frames."""

    def __init__(self, cfg: ModelConfig, layout: ObsLayout) -> None:
        super().__init__(cfg, layout)
        self.k = cfg.frame_stack
        self.state_dim = (self.k - 1) * layout.dim  # the k-1 previous frames
        # encoder: k stacked frames [k*D] -> hidden layer 1 [H] -> hidden layer 2 [H]
        self.enc = mlp([self.k * layout.dim, cfg.hidden, cfg.hidden])
        self._make_heads(cfg.hidden)  # actor and critic on the [H] features

    def forward(
        self, obs: torch.Tensor, priv: torch.Tensor, state: torch.Tensor, starts: torch.Tensor
    ) -> PolicyOutput:
        """Stack the frames, encode each stack, then apply the heads."""
        frames, hist = stack_frames(obs, state, starts, self.layout.dim)
        features = self.enc(frames)
        logits, value = self.heads(features, priv)
        return PolicyOutput(logits, value, hist, features)
