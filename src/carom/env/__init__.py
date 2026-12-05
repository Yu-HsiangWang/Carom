"""Vectorized tank-duel environment; the batched duel itself is ``TankArena`` in ``arena.py``."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from carom.env.config import EnvConfig
from carom.env.maps import FAMILIES_TRAIN, FAMILY_OOD, SPLITS, generate_map, load_maps

__all__ = ["FAMILIES_TRAIN", "FAMILY_OOD", "SPLITS", "EnvConfig", "generate_map", "load_maps"]
