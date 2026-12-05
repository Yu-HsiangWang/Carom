"""MLP+GRU baseline: memory but no attention or convolution (an ablation of EntityGRU)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch

from carom.env.obs import ObsLayout
from carom.models.base import ModelConfig, RecurrentPolicy, mlp
from carom.models.registry import register_model


@register_model("mlp_gru")
class MLPGRU(RecurrentPolicy):
    """Flat observation -> 2-layer MLP -> GRU."""

    def __init__(self, cfg: ModelConfig, layout: ObsLayout) -> None:
        super().__init__(cfg, layout)
        # encoder: flat observation [D] -> hidden layer 1 [H] -> hidden layer 2 [H]
        self.enc = mlp([layout.dim, cfg.hidden, cfg.hidden])
        self._make_core(cfg.hidden)  # GRU memory [H] -> [H], then actor and critic heads

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Embed observations ``[..., D] -> [..., H]``."""
        return self.enc(obs)
