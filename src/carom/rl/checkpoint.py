"""Policy checkpoints (rebuilt through the model registry) and trainer state for resume.

A policy file holds ``state_dict``, ``model_cfg``, ``env_cfg`` and ``meta``; every trainer,
the evaluation code and the web app read it through ``load_policy``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import torch

from carom.env.brawl_obs import brawl_layout
from carom.env.config import EnvConfig
from carom.env.obs import obs_layout
from carom.models import ModelConfig, PolicyNet, build_model

logger = logging.getLogger(__name__)


def save_policy(
    path: Path,
    model: PolicyNet,
    model_cfg: ModelConfig,
    meta: dict[str, Any],
    env_cfg: EnvConfig | None = None,
) -> None:
    """Save weights plus everything needed to rebuild the network."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {}  # CPU tensors, so the file loads on any machine
    for name, tensor in model.state_dict().items():
        weights[name] = tensor.detach().cpu()
    payload = {
        "state_dict": weights,
        "model_cfg": asdict(model_cfg),
        "env_cfg": asdict(env_cfg if env_cfg is not None else EnvConfig()),
        "meta": dict(meta),
    }
    torch.save(payload, path)


def _env_cfg_from(d: dict[str, Any]) -> EnvConfig:
    """EnvConfig from a saved dict, ignoring keys that are no longer EnvConfig fields."""
    known = set()
    for f in fields(EnvConfig):
        known.add(f.name)
    kept = {}
    for key, value in d.items():
        if key in known:
            kept[key] = value
    return EnvConfig(**kept)


def load_policy(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[PolicyNet, dict[str, Any]]:
    """Rebuild the policy from a checkpoint; returns ``(model in eval mode, meta)``.

    ``meta`` also carries ``model_cfg`` and ``env_cfg`` dicts.
    """
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    model_cfg = ModelConfig(**payload["model_cfg"])
    env_cfg = _env_cfg_from(payload.get("env_cfg", {}))
    # Arena v2 networks read the K-tank observation (env/brawl_obs.py).
    layout = brawl_layout(env_cfg) if model_cfg.name == "entity_gru2" else obs_layout(env_cfg)
    model = build_model(model_cfg, layout).to(device)  # type: ignore[arg-type]
    model.load_state_dict(payload["state_dict"])
    model.eval()
    meta = dict(payload.get("meta", {}))
    meta["model_cfg"] = payload["model_cfg"]
    meta["env_cfg"] = payload.get("env_cfg", {})
    return model, meta


def save_trainer_state(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write the full trainer state (for crash resume)."""
    path = Path(path)
    temp_path = path.with_suffix(".tmp")
    torch.save(payload, temp_path)
    temp_path.replace(path)


def load_trainer_state(path: Path) -> dict[str, Any] | None:
    """Load trainer state if present."""
    path = Path(path)
    if not path.exists():
        return None
    logger.info("resuming from %s", path)
    return torch.load(path, map_location="cpu", weights_only=False)
