"""Policy networks: EntityGRU (ours), MLP+GRU and MLP frame-stack baselines, and the
Q-network for DQN."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from carom.models import (  # noqa: F401  (importing a module registers its architecture)
    entity_gru,
    entity_gru2,
    mlp_gru,
    mlp_stack,
    q_stack,
)
from carom.models.base import ModelConfig, PolicyNet, PolicyOutput
from carom.models.distributions import ACTION_SPLITS, N_LOGITS, FactorizedCategorical
from carom.models.registry import MODEL_REGISTRY, build_model, register_model

__all__ = [
    "ACTION_SPLITS",
    "MODEL_REGISTRY",
    "N_LOGITS",
    "FactorizedCategorical",
    "ModelConfig",
    "PolicyNet",
    "PolicyOutput",
    "build_model",
    "register_model",
]
