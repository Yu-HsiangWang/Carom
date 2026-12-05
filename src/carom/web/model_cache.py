"""Opponent registry and an LRU cache of loaded policies.

Entries with ``"rules": "arena_v2"`` play the Arena v2 brawls: their ``path`` may point at a
v2 checkpoint (Arena v2 training, Dodger v2) or at an Arena v1 one (Arena v1 training, Dodger
imitation), which is warm-started into the v2 network, so moving an entry to a newer checkpoint
is a one-line registry edit.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

from carom.env.config import EnvConfig
from carom.eval.controllers import Controller, NetController, make_controller
from carom.models import PolicyNet
from carom.rl.checkpoint import load_policy

PUBLIC_FIELDS = ("id", "label", "tier", "elo", "kind", "color", "subtitle", "lineup",
                 "generation", "group", "rules")
ARENA2 = "arena_v2"


def arena2_policy(path: str | Path) -> PolicyNet:
    """An Arena v2 policy from a v2 checkpoint, or from an Arena v1 one warm-started."""
    from carom.eval.brawl_match import v1_policy_as_v2

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload["model_cfg"]["name"] == "entity_gru2":
        return load_policy(path, "cpu")[0]
    return v1_policy_as_v2(path)


def load_registry(path: Path) -> list[dict[str, Any]]:
    """Read ``registry.json``; checkpoint paths are relative to its directory."""
    path = Path(path)
    entries = json.loads(path.read_text())
    for entry in entries:
        if entry.get("kind") in ("net", "code") and not Path(entry["path"]).is_absolute():
            entry["path"] = str(path.parent / entry["path"])
    return entries


class ModelCache:
    """Builds a fresh controller per session; network weights are cached (LRU)."""

    def __init__(self, registry: list[dict[str, Any]], cfg: EnvConfig, size: int = 8) -> None:
        self.entries: dict[str, dict[str, Any]] = {}  # registry entries by id
        for entry in registry:
            self.entries[entry["id"]] = entry
        self.cfg = cfg
        self.size = size
        self._models: OrderedDict[str, PolicyNet] = OrderedDict()
        self._rules: dict[str, str] = {}

    def public(self) -> list[dict[str, Any]]:
        """Display fields only (no file paths); ``rules`` is the rule set each agent really
        plays (``rules()``), so the client can tell which agents can share a match even when
        the registry has no ``rules`` field."""
        rows = []
        for entry_id, entry in self.entries.items():
            row: dict[str, Any] = {}
            for key in PUBLIC_FIELDS:
                row[key] = entry.get(key)
            row["rules"] = self.rules(entry_id)
            rows.append(row)
        return rows

    def rules(self, entry_id: str) -> str:
        """``arena`` or ``classic`` for networks (from the checkpoint's game config, since
        their observation size depends on it); ``any`` for bots, or the entry's ``rules``
        field for LLM programs (they read a dict and play under either rule set);
        ``arena_v2`` wherever the entry says so. Worked out once per entry."""
        if entry_id not in self._rules:
            entry = self.entries[entry_id]
            if entry["kind"] != "net" or entry.get("rules") == ARENA2:
                self._rules[entry_id] = str(entry.get("rules", "any"))
            else:
                self.controller(entry_id)  # loads and caches the weights
                # The fire head has volley_max + 1 actions: 2 under classic rules, more in Arena.
                splits = self._models[entry_id].layout.action_splits
                self._rules[entry_id] = "arena" if splits[-1] > 2 else "classic"
        return self._rules[entry_id]

    def controller(self, entry_id: str) -> Controller:
        """New controller for ``entry_id``; raises ``KeyError`` if unknown."""
        entry = self.entries[entry_id]
        if entry["kind"] != "net":
            return make_controller(entry, self.cfg, 1, "cpu")
        # LRU: a hit moves to the most-recent end; a miss loads the weights, and the least
        # recently used networks are dropped beyond ``size``.
        if entry_id in self._models:
            self._models.move_to_end(entry_id)
        else:
            self._models[entry_id] = (arena2_policy(entry["path"]) if entry.get("rules") == ARENA2
                                      else load_policy(entry["path"], "cpu")[0])
            while len(self._models) > self.size:
                self._models.popitem(last=False)
        # A fresh controller (its own recurrent memory) around the shared weights.
        return NetController(self._models[entry_id], entry_id, keep_probs=True)
