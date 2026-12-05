"""Why agents lose: a rule-based failure taxonomy and death-location heatmaps.

Matches are always played with the analysed agent as controller ``a``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from typing import Any

import numpy as np

LOSS_CAUSES: tuple[str, ...] = (
    "self_hit", "ricochet", "unseen_shot", "zone", "stuck", "out_aimed", "timeout",
)


def _key(d: dict[str, Any]) -> tuple[int, int]:
    """(match half, arena): which game an episode record or death event belongs to."""
    return int(d["a_slot"]), int(d["env"])


def classify_losses(
    events: list[dict[str, Any]], episodes: list[dict[str, Any]], max_steps: int = 900
) -> list[str]:
    """One cause per game agent ``a`` did not win, first matching rule:
    timeout draw -> killed by own shell -> by a ricochet -> by an unseen shooter ->
    by the safe zone -> while stuck (< 0.5 m moved in 3 s) -> out-aimed."""
    # agent a's death in each game, by (match half, arena)
    deaths = {}
    for e in events:
        if e.get("victim_role") == "a":
            deaths[_key(e)] = e
    causes = []
    for g in episodes:
        if g["result_a"] == 1.0:
            continue
        death = deaths.get(_key(g))
        if death is None:
            causes.append("timeout" if g["length"] >= max_steps else "out_aimed")
        elif death.get("killer_role") == "a":
            causes.append("self_hit")
        elif death.get("ricochet"):
            causes.append("ricochet")
        elif death.get("unseen"):
            causes.append("unseen_shot")
        elif death.get("zone"):
            causes.append("zone")
        elif death.get("victim_disp_45", 99.0) < 0.5:
            causes.append("stuck")
        else:
            causes.append("out_aimed")
    return causes


def death_heatmap(
    events: list[dict[str, Any]], focal_role: str = "a", size: int = 16
) -> np.ndarray:
    """Counts of death locations (cells) for the focal role."""
    hm = np.zeros((size, size), dtype=int)
    for e in events:
        if e.get("victim_role") != focal_role:
            continue
        x, y = e["victim_pos"]
        hm[min(size - 1, max(0, int(x))), min(size - 1, max(0, int(y)))] += 1
    return hm
