"""Frozen snapshot pool with learner win-rate tracking (for PFSP)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
import logging
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from carom.env.obs import ObsLayout
from carom.models import ModelConfig, PolicyNet, build_model

logger = logging.getLogger(__name__)


class SnapshotPool:
    """Stores CPU copies of past policies; serves frozen device copies through an LRU."""

    def __init__(
        self, layout: ObsLayout, device: str | torch.device, cache_size: int = 16,
        ema: float = 0.05,
    ) -> None:
        self.layout = layout
        self.device = torch.device(device)
        self.cache_size = cache_size
        self.ema = ema
        self._snaps: dict[int, dict[str, Any]] = {}
        self._win: dict[int, float] = {}
        self._cache: OrderedDict[int, PolicyNet] = OrderedDict()
        self._next_id = 0

    def __len__(self) -> int:
        return len(self._snaps)

    def add(self, model: PolicyNet, model_cfg: ModelConfig, meta: dict[str, Any]) -> int:
        """Snapshot ``model``; returns its id."""
        sid = self._next_id
        self._next_id += 1
        state = {}  # a CPU copy of every weight
        for name, tensor in model.state_dict().items():
            state[name] = tensor.detach().cpu().clone()
        self._snaps[sid] = {"state_dict": state, "model_cfg": model_cfg, "meta": dict(meta)}
        return sid

    def get(self, sid: int) -> PolicyNet:
        """Frozen eval-mode copy of snapshot ``sid`` on the pool device."""
        if sid in self._cache:
            self._cache.move_to_end(sid)
            return self._cache[sid]
        snap = self._snaps[sid]
        net = build_model(snap["model_cfg"], self.layout).to(self.device)
        net.load_state_dict(snap["state_dict"])
        net.eval().requires_grad_(False)
        self._cache[sid] = net
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return net

    def ids(self, role: str | None = None) -> list[int]:
        """Snapshot ids, optionally filtered by ``meta['role']``."""
        found = []
        for sid, snap in self._snaps.items():
            if role is None or snap["meta"].get("role") == role:
                found.append(sid)
        return found

    def meta(self, sid: int) -> dict[str, Any]:
        """Metadata of snapshot ``sid``."""
        return self._snaps[sid]["meta"]

    def win_rate(self, sid: int) -> float:
        """Learner's EMA score against ``sid`` (win 1, draw 0.5); 0.5 if unplayed."""
        return self._win.get(sid, 0.5)

    def update(self, sid: int, outcomes: torch.Tensor) -> None:
        """Fold a batch of k outcomes into the EMA, as k updates toward the batch mean."""
        k = int(outcomes.numel())
        if k == 0:
            return
        alpha = 1.0 - (1.0 - self.ema) ** k
        w = self.win_rate(sid)
        self._win[sid] = w + alpha * (float(outcomes.float().mean()) - w)

    def save(self, directory: Path) -> None:
        """Persist snapshots and win rates."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for sid, snap in self._snaps.items():
            torch.save({"state_dict": snap["state_dict"], "model_cfg": asdict(snap["model_cfg"]),
                        "meta": snap["meta"]}, directory / f"snap_{sid:05d}.pt")
        win = {}  # JSON keys must be strings
        for sid, rate in self._win.items():
            win[str(sid)] = rate
        index = {"next_id": self._next_id, "win": win}
        (directory / "index.json").write_text(json.dumps(index))

    @classmethod
    def load(cls, directory: Path, layout: ObsLayout, device: str | torch.device,
             cache_size: int = 16) -> "SnapshotPool":
        """Restore a saved pool."""
        directory = Path(directory)
        pool = cls(layout, device, cache_size)
        for f in sorted(directory.glob("snap_*.pt")):
            sid = int(f.stem.split("_")[1])
            d = torch.load(f, map_location="cpu", weights_only=False)
            pool._snaps[sid] = {"state_dict": d["state_dict"],
                                "model_cfg": ModelConfig(**d["model_cfg"]), "meta": d["meta"]}
        index = json.loads((directory / "index.json").read_text())
        pool._next_id = int(index["next_id"])
        win = {}
        for key, rate in index["win"].items():
            win[int(key)] = float(rate)
        pool._win = win
        return pool
