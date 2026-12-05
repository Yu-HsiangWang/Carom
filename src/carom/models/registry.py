"""Model registry and factory: ``@register_model(name)`` adds an architecture and
``build_model`` builds the one named in a ``ModelConfig``."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Callable

from carom.env.obs import ObsLayout
from carom.models.base import ModelConfig, PolicyNet

MODEL_REGISTRY: dict[str, type[PolicyNet]] = {}


def register_model(name: str) -> Callable[[type[PolicyNet]], type[PolicyNet]]:
    """Class decorator adding an architecture to the registry."""

    def decorator(cls: type[PolicyNet]) -> type[PolicyNet]:
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def build_model(cfg: ModelConfig, layout: ObsLayout) -> PolicyNet:
    """Instantiate the architecture named ``cfg.name``."""
    if cfg.name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {cfg.name!r}; choose from {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[cfg.name](cfg, layout)
