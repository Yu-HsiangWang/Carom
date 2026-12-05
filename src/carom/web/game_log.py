"""Append-only log of finished web games (no personal data)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
from pathlib import Path
from typing import Any

RECORD_KEYS = ("ts", "opponent", "mode", "map", "winner", "duration_s", "human_shots",
               "human_hits", "agent_shots", "agent_hits", "cfg_version")


def append_game(log_path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line with exactly ``RECORD_KEYS``."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        line = {}
        for key in RECORD_KEYS:
            line[key] = record.get(key)
        f.write(json.dumps(line) + "\n")
