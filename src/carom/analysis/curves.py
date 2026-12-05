"""Training curves from the runs' logs, as one compact JSON for the notebooks.

Every training run logs one row per iteration to ``runs/<run>/metrics.csv``: the PPO trainer
(``rl/trainer.py``), the DQN trainer (``rl/dqn_trainer.py``) and the Arena v2 trainer
(``rl/brawl_trainer.py``). For each run this keeps:

- what it was: experiment, arm and seed (or Arena v2 stage) from the run name, and reward,
  network and learner from its saved config;
- ``steps`` and cumulative wall-clock ``hours``, rebuilt from each iteration's logged speed;
- a few per-iteration ``series`` (draw rate, accuracy, ricochet share, entropy, and kills and
  points per tank for the Arena v2 runs, counted only on iterations where a match ended),
  averaged into at most ``points`` bins;
- the ``monitor``: every 50 iterations the trainer plays 128 games against each of the four
  scripted bots on validation maps (``rl/monitor.py``). ``bot_score`` is the mean of those
  four scores, with draws counting half.

Imitation runs (Dodger) log DAgger rounds to ``rounds.json`` instead, kept as they are.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

STEP_COLUMNS = ("env_steps", "agent_steps")
SPEED_COLUMNS = ("sps", "agent_steps_per_s")
MONITOR_BOTS = ("random", "chaser", "sniper", "kiter")
SERIES: dict[str, tuple[str, ...]] = {
    "draw_rate": ("main/draw_rate",),
    "accuracy": ("main/accuracy",),
    "ricochet": ("main/ricochet_kill_rate",),
    "scripted_score": ("main/scripted_score",),
    "snapshot_score": ("main/snapshot_score",),
    "entropy": ("main/entropy", "ppo/entropy"),
    "q_mean": ("main/q_mean",),  # DQN: mean predicted action value
    "td_abs": ("main/td_abs",),  # DQN: mean absolute TD error
    "kills_per_tank_min": ("kills_per_tank_min",),
    "deaths_per_tank_min": ("deaths_per_tank_min",),
    "points_per_tank": ("points_per_tank",),
    "vs_snap_win": ("vs_snap_win",),
    "vs_league_win": ("vs_league_win",),
}
PER_MATCH = ("kills_per_tank_min", "deaths_per_tank_min", "points_per_tank")  # Arena v2
ROUND_FIELDS = ("round", "beta", "samples", "teacher_share", "agreement_before",
                "agreement_after", "loss")
_STAMP = re.compile(r"_\d{8}_\d{6}$")  # runs/E1_naive_s0_20261128_183828
_INDEX = re.compile(r"_s(\d+)$")  # a seed, or the stage of an Arena v2 run


@dataclass(frozen=True)
class RunInfo:
    """What a run was: from its folder name and its saved config (None where unknown)."""

    run: str
    experiment: str
    arm: str
    n: int | None  # the seed, or the stage of an Arena v2 run
    reward: str | None
    model: str | None
    learner: str | None


def _name(value: Any) -> str | None:
    """A config entry's name: Hydra groups are dicts with a ``name``."""
    if isinstance(value, dict):
        name = value.get("name")
        return None if name is None else str(name)
    return None if value is None else str(value)


def run_info(run_dir: Path) -> RunInfo:
    """Experiment, arm and seed from the run's folder name; reward, network and learner from
    its ``config.yaml`` (Hydra runs, PPO unless ``algo`` says otherwise) or ``config.json``
    (Arena v2 runs, all PPO)."""
    tag = _STAMP.sub("", run_dir.name)
    experiment, _, rest = tag.partition("_")
    match = _INDEX.search(rest)
    arm = _INDEX.sub("", rest) if match else rest
    n = int(match.group(1)) if match else None
    reward = model = learner = None
    if (run_dir / "config.yaml").is_file():
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
        reward, model = _name(cfg.get("reward")), _name(cfg.get("model"))
        learner = str(cfg.get("algo", "ppo"))  # runs before the DQN arm were all PPO
    elif (run_dir / "config.json").is_file():
        cfg = json.loads((run_dir / "config.json").read_text())
        reward, model, learner = _name(cfg.get("reward")), _name(cfg.get("model")), "ppo"
    return RunInfo(run_dir.name, experiment, arm, n, reward, model, learner)


def _first(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    """The first of ``names`` that is a column of ``df`` with at least one value."""
    for name in names:
        if name in df.columns and df[name].notna().any():
            return name
    return None


def _clean(values: Any) -> list[float | None]:
    """JSON-ready floats: 7 significant digits, NaN as None."""
    out: list[float | None] = []
    for v in values:
        f = float(v)
        out.append(None if math.isnan(f) else float(f"{f:.7g}"))
    return out


def _bin_means(values: list[float], bins: list[np.ndarray]) -> list[float]:
    """The mean of ``values`` over each bin's rows, skipping NaN (NaN where a bin has none)."""
    arr = np.asarray(values, dtype=float)
    means = []
    for rows in bins:
        if np.isfinite(arr[rows]).any():
            means.append(float(np.nanmean(arr[rows])))
        else:
            means.append(math.nan)  # no value in this bin
    return means


def bin_series(steps: list[float], series: dict[str, list[float]], points: int
               ) -> tuple[list[float], dict[str, list[float]]]:
    """At most ``points`` consecutive bins: the mean step of each bin and each series' mean
    over it (NaN where a bin has no value). Shorter inputs come back unchanged."""
    if len(steps) <= points:
        return steps, series
    bins = np.array_split(np.arange(len(steps)), points)  # the row indices of each bin
    step_arr = np.asarray(steps, dtype=float)
    binned_steps = []
    for rows in bins:
        binned_steps.append(float(step_arr[rows].mean()))
    binned: dict[str, list[float]] = {}
    for name, values in series.items():
        binned[name] = _bin_means(values, bins)
    return binned_steps, binned


def load_curves(run_dir: Path, points: int = 120) -> dict[str, Any]:
    """Steps, hours, binned series and the monitor's bot score of one run's ``metrics.csv``."""
    df = pd.read_csv(run_dir / "metrics.csv")
    if "matches" in df.columns:  # Arena v2 logs these only where a match ended, 0 elsewhere
        ended = df["matches"].astype(float) > 0
        for stat in PER_MATCH:
            if stat in df.columns:
                df[stat] = df[stat].where(ended)
    step_col = _first(df, STEP_COLUMNS)
    if step_col is None:
        raise ValueError(f"{run_dir}: metrics.csv has no step column {STEP_COLUMNS}")
    steps = df[step_col].astype(float)
    speed_col = _first(df, SPEED_COLUMNS)
    if speed_col is None:
        hours = pd.Series(math.nan, index=df.index)
    else:
        seconds = steps.diff().fillna(steps.iloc[0]) / df[speed_col].astype(float)
        hours = seconds.replace([np.inf, -np.inf], np.nan).fillna(0.0).cumsum() / 3600
    # every SERIES entry the run logged, under the first of its column names that has values
    series: dict[str, list[float]] = {}
    for name, cols in SERIES.items():
        col = _first(df, cols)
        if col is not None:
            series[name] = df[col].astype(float).tolist()
    to_bin: dict[str, list[float]] = {"hours": hours.tolist()}  # hours first, then the series
    to_bin.update(series)
    binned_steps, binned = bin_series(steps.tolist(), to_bin, points)
    bots = []
    for bot in MONITOR_BOTS:
        bots.append(f"monitor/{bot}_win")
    monitor: dict[str, list[float | None]] = {"steps": [], "hours": [], "bot_score": []}
    # the monitor's rows, if the run logged all four bot columns
    has_monitor = True
    for column in bots:
        if column not in df.columns:
            has_monitor = False
            break
    if has_monitor:
        rows = df[bots].notna().all(axis=1)
        monitor = {"steps": _clean(steps[rows]), "hours": _clean(hours[rows]),
                   "bot_score": _clean(df.loc[rows, bots].astype(float).mean(axis=1))}
    hours_binned = binned.pop("hours")
    clean_series = {}
    for name, values in binned.items():
        clean_series[name] = _clean(values)
    return {"steps": _clean(binned_steps), "hours": _clean(hours_binned),
            "series": clean_series, "monitor": monitor}


def _round_fields(round_log: dict[str, Any]) -> dict[str, Any]:
    """The ROUND_FIELDS entries of one logged DAgger round, in ROUND_FIELDS order."""
    kept = {}
    for name in ROUND_FIELDS:
        if name in round_log:
            kept[name] = round_log[name]
    return kept


def collect(runs_root: Path, points: int = 120) -> dict[str, list[dict[str, Any]]]:
    """Every run under ``runs_root`` named like an experiment (``E<n>_...``): training runs
    with their curves, and imitation runs with their DAgger rounds."""
    runs: list[dict[str, Any]] = []
    imitation: list[dict[str, Any]] = []
    run_dirs = []  # the folders named like an experiment, sorted below
    for path in runs_root.iterdir():
        if path.is_dir() and re.match(r"E\d", path.name):
            run_dirs.append(path)
    for d in sorted(run_dirs):
        if (d / "metrics.csv").is_file():
            # a training run: what it was, then its curves
            entry = asdict(run_info(d))
            entry.update(load_curves(d, points))
            runs.append(entry)
        elif (d / "rounds.json").is_file():
            # an imitation run: what it was, then its DAgger rounds
            rounds = json.loads((d / "rounds.json").read_text()).get("rounds", [])
            kept = []
            for r in rounds:
                kept.append(_round_fields(r))
            entry = asdict(run_info(d))
            entry["rounds"] = kept
            imitation.append(entry)
    return {"runs": runs, "imitation": imitation}
