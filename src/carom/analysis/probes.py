"""Linear probes on the policy's recurrent state: does it remember where a hidden enemy is?

A probe is a linear model that reads one game variable out of the network's features
(``analysis/collect.py``). Rows are split into train and test by episode, so a probe cannot
memorise a game.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

# (low, high, label) bins of "steps since the enemy was last visible"
SINCE_BINS: tuple[tuple[int, int, str], ...] = (
    (0, 0, "0"), (1, 5, "1-5"), (6, 15, "6-15"), (16, 45, "16-45"), (46, 90, "46-90"),
)


def _split(episode_id: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (train, test) row masks: a random fifth of the episodes (at least one) is test."""
    rng = np.random.default_rng(seed)
    episodes = np.unique(episode_id)
    test_episodes = rng.choice(episodes, size=max(1, len(episodes) // 5), replace=False)
    test = np.isin(episode_id, test_episodes)
    return ~test, test


def fit_probes(data: dict[str, np.ndarray], seed: int = 0) -> dict[str, Any]:
    """Ridge probe for the enemy's relative position (R^2 overall and by time since last
    seen) and logistic probes for "enemy visible" and "shell incoming", scored on test rows.

    ``data`` holds the rows of ``collect_rollouts``: ``features`` [N, D], ``enemy_rel`` [N, 2]
    and ``visible``, ``shell_incoming``, ``since_seen`` and ``episode_id`` [N]. A score is
    ``None`` for a time bin with under 20 test rows or a variable with one class in training.
    """
    train, test = _split(data["episode_id"], seed)
    # standardize the features with the train rows' mean and variance
    scaler = StandardScaler().fit(data["features"][train])
    x_tr = scaler.transform(data["features"][train])
    x_te = scaler.transform(data["features"][test])
    out: dict[str, Any] = {"n_train": int(train.sum()), "n_test": int(test.sum())}
    # 1. ridge regression: features -> enemy position relative to the agent
    ridge = Ridge(alpha=1.0).fit(x_tr, data["enemy_rel"][train])
    pred = ridge.predict(x_te)
    y_te = data["enemy_rel"][test]
    out["enemy_rel_r2"] = float(r2_score(y_te, pred))
    # 2. the same R^2 by steps since the enemy was last visible: does the memory fade?
    since = data["since_seen"][test]
    by_bin: dict[str, float | None] = {}
    for lo, hi, label in SINCE_BINS:
        in_bin = (since >= lo) & (since <= hi)
        by_bin[label] = (float(r2_score(y_te[in_bin], pred[in_bin])) if in_bin.sum() >= 20
                         else None)
    out["enemy_rel_r2_by_since"] = by_bin
    # 3. logistic regression for the two yes/no variables
    for name in ("visible", "shell_incoming"):
        y = data[name].astype(int)
        if len(np.unique(y[train])) < 2:
            out[f"{name}_acc"] = out[f"{name}_bal_acc"] = None
            continue
        clf = LogisticRegression(max_iter=500).fit(x_tr, y[train])
        predicted = clf.predict(x_te)
        out[f"{name}_acc"] = float((predicted == y[test]).mean())
        out[f"{name}_bal_acc"] = float(balanced_accuracy_score(y[test], predicted))
    return out
