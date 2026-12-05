"""Keep training while the learning curve is still climbing.

When a run reaches its planned budget, compare the mean monitor score (win rate against
the scripted bots) over the last ``window`` of the run with the window before it. If it
gained at least ``min_gain`` and is not saturated, add ``step`` of the original budget, up
to ``max_factor`` times the original. The cosine learning-rate schedule stretches with the
new total, so an extension acts as a mild warm restart.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExtendConfig:
    """Extension rule (off by default)."""

    enabled: bool = False
    window: float = 0.25  # share of the current total compared with the share before it
    min_gain: float = 0.02  # mean monitor-score gain that counts as "still climbing"
    step: float = 0.5  # each extension adds this share of the original budget
    max_factor: float = 2.0  # never train past this multiple of the original budget
    saturation: float = 0.97  # a curve this high has nothing left to show


def still_climbing(history: list[tuple[int, float]], total: int, cfg: ExtendConfig) -> bool:
    """``history`` holds ``(iteration, monitor score)`` pairs; ``total`` is the current plan."""
    width = cfg.window * total
    recent = []  # scores in the last window of the plan
    before = []  # scores in the window before it
    for it, score in history:
        if it > total - width:
            recent.append(score)
        if total - 2 * width < it <= total - width:
            before.append(score)
    if not recent or not before:
        return False
    now = sum(recent) / len(recent)
    return now < cfg.saturation and now - sum(before) / len(before) >= cfg.min_gain


def _monitor_scores(row: dict[str, str]) -> list[float]:
    """The monitor scores in one metrics.csv row (empty cells: not monitored)."""
    scores = []
    for key, value in row.items():
        if key.startswith("monitor/") and value:
            scores.append(float(value))
    return scores


def monitor_history(metrics_csv: Path) -> list[tuple[int, float]]:
    """``(iteration, mean monitor score over bots)`` for every monitored iteration."""
    if not Path(metrics_csv).exists():
        return []
    out = []
    with Path(metrics_csv).open() as f:
        for row in csv.DictReader(f):
            scores = _monitor_scores(row)
            if scores:
                out.append((int(float(row["it"])) + 1, sum(scores) / len(scores)))
    return out
