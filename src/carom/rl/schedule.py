"""Learning-rate and coefficient schedules, as functions of the training iteration."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from typing import Protocol


class _LRConfig(Protocol):
    """Any config with these three fields (PPOConfig)."""

    @property
    def lr(self) -> float: ...

    @property
    def lr_final_frac(self) -> float: ...

    @property
    def warmup_iters(self) -> int: ...


def lr_at(it: int, total: int, cfg: _LRConfig) -> float:
    """Linear warmup over ``warmup_iters``, then cosine decay to ``lr * lr_final_frac``."""
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / cfg.warmup_iters
    progress = min(1.0, max(0.0, (it - cfg.warmup_iters) / max(1, total - cfg.warmup_iters)))
    final = cfg.lr * cfg.lr_final_frac
    return final + (cfg.lr - final) * 0.5 * (1.0 + math.cos(math.pi * progress))


def linear_anneal(it: int, total: int, start: float, end: float, frac: float = 1.0) -> float:
    """Linear interpolation from ``start`` to ``end``, reached at ``frac * total``."""
    progress = min(1.0, it / max(1e-9, frac * total))
    return start + (end - start) * progress
