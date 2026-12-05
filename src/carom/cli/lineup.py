"""Arena v2 lineup measurement: points, win rate, K/D, stillness and pickups per tank.

``python -m carom.cli.lineup registry.json --arenas 48 --seconds 120 --items 1 --seed 7
--out results.json`` plays every registry entry together in one free-for-all per arena and
reports each tank's mean over arenas with percentile-bootstrap 95% intervals. An entry with
``"system0": "dodge"`` or ``"aim"`` plays behind System 0 (``env/system0.py``,
``env/aim.py``); the others play as they are. The table goes to the log; the summary and the
raw per-arena numbers go to ``--out`` as JSON.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from carom.env.aim import aim_actions
from carom.env.brawl import BrawlArena
from carom.env.brawl_maps import BRAWL_MAP_PATH
from carom.env.config import EnvConfig, arena2_config
from carom.env.maps import load_maps
from carom.env.system0 import DodgeShield
from carom.eval.controllers import Controller, make_controller
from carom.web.model_cache import load_registry

logger = logging.getLogger(__name__)

ActionHook = Callable[[BrawlArena, torch.Tensor], torch.Tensor]  # (arena, actions) -> actions
SYSTEM0_MODES = ("off", "dodge", "aim")
# LineupResult fields written per arena and tank to the JSON's "raw" block
RAW = ("points", "kills", "deaths", "self_kills", "shots", "pickups", "still_steps",
       "alive_steps", "mean_speed", "won")


@dataclass
class LineupResult:
    """Per-arena, per-tank measurements; every array is ``[arenas, tanks]``."""

    labels: list[str]
    points: torch.Tensor
    kills: torch.Tensor
    deaths: torch.Tensor
    self_kills: torch.Tensor
    shots: torch.Tensor
    pickups: torch.Tensor
    still_steps: torch.Tensor
    alive_steps: torch.Tensor
    mean_speed: torch.Tensor  # m/s while alive, respawn teleports excluded
    won: torch.Tensor  # bool: sole points leader of the arena


def bootstrap_ci(values: Sequence[float] | torch.Tensor, n: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of ``values``.

    Args:
        values: One measurement per arena.
        n: Number of bootstrap resamples.
        seed: Seed of the resampling.
        level: Coverage of the interval (0.95 for a 95% interval).

    Returns:
        (low, high) quantiles of the resampled means.
    """
    x = torch.as_tensor(values, dtype=torch.float64).flatten()
    gen = torch.Generator().manual_seed(seed)
    # 1. n resamples of the arenas, drawn with replacement: indices [n, len(x)]
    idx = torch.randint(len(x), (n, len(x)), generator=gen)
    # 2. the mean of each resample
    means = x[idx].mean(dim=1)
    # 3. the interval: the (1 - level) / 2 and 1 - (1 - level) / 2 quantiles of those means
    q = torch.tensor([(1 - level) / 2, 1 - (1 - level) / 2], dtype=torch.float64)
    lo, hi = torch.quantile(means, q).tolist()
    return lo, hi


def bootstrap_ratio_ci(num: Sequence[float] | torch.Tensor, den: Sequence[float] | torch.Tensor,
                       n: int = 2000, seed: int = 0, level: float = 0.95
                       ) -> tuple[float, float]:
    """Percentile bootstrap interval of the pooled ratio ``sum(num) / max(sum(den), 1)`` (e.g.
    K/D), resampling arenas; ``n``, ``seed`` and ``level`` as in ``bootstrap_ci``."""
    x = torch.as_tensor(num, dtype=torch.float64).flatten()
    y = torch.as_tensor(den, dtype=torch.float64).flatten()
    gen = torch.Generator().manual_seed(seed)
    # Resample arenas (the same rows of both arrays) and pool each resample's ratio.
    idx = torch.randint(len(x), (n, len(x)), generator=gen)
    ratios = x[idx].sum(1) / y[idx].sum(1).clamp(min=1.0)
    q = torch.tensor([(1 - level) / 2, 1 - (1 - level) / 2], dtype=torch.float64)
    lo, hi = torch.quantile(ratios, q).tolist()
    return lo, hi


def _slot_controllers(entries: Sequence[dict[str, Any] | Controller], cfg: EnvConfig,
                      arenas: int, device: str) -> tuple[list[Controller], list[str]]:
    """One controller and one label per tank slot: a ready controller plays as it is, a
    registry dict gets a controller built for ``arenas`` parallel matches on ``device``."""
    controllers: list[Controller] = []  # one per tank slot
    for e in entries:
        if isinstance(e, Controller):
            controllers.append(e)
        else:
            controllers.append(make_controller(e, cfg, arenas, device))
    labels: list[str] = []
    for e in entries:
        if isinstance(e, Controller):
            labels.append(e.name)
        else:
            labels.append(str(e.get("label", e["id"])))
    return controllers, labels


def run_lineup(entries: Sequence[dict[str, Any] | Controller], cfg: EnvConfig,
               maps: torch.Tensor, arenas: int, seconds: float, seed: int,
               hook: ActionHook | None = None, device: str = "cpu") -> LineupResult:
    """Play one match per arena with every entry and collect per-tank stats.

    Args:
        entries: One per tank slot: registry dicts or ready controllers.
        cfg: The match rules; the match length and the tank count are set here.
        maps: Brawl maps the arenas draw from.
        arenas: Number of matches played in parallel.
        seconds: Match length in game seconds.
        seed: Seed of the arenas.
        hook: Optional ``hook(arena, actions[N, K, 4])`` that returns the actions to step.
        device: Device for the controllers.

    Returns:
        Every tank's measurements in every arena.
    """
    control_hz = cfg.physics_hz / cfg.action_repeat  # control steps per game second
    steps = round(seconds * control_hz)
    cfg = replace(cfg, max_steps=steps, n_tanks=len(entries))
    arena = BrawlArena(cfg, maps, arenas, seed=seed)
    controllers, labels = _slot_controllers(entries, cfg, arenas, device)
    n_tanks = arena.n_tanks
    obs, priv = arena.reset()
    starts = torch.ones(arenas, n_tanks, dtype=torch.bool)  # True on a match's first step
    for ctrl in controllers:
        ctrl.reset(torch.ones(arenas, dtype=torch.bool))
    speed_sum, alive_count = torch.zeros(arenas, n_tanks), torch.zeros(arenas, n_tanks)
    episode = None
    for _ in range(steps):
        # 1. each controller picks the actions of its tank slot i in every arena: [N, K, 4]
        slot_actions = []
        for i, ctrl in enumerate(controllers):
            slot_actions.append(ctrl.act(arena, i, obs[:, i], priv[:, i], starts[:, i]))  # type: ignore[arg-type]
        actions = torch.stack(slot_actions, dim=1)
        # 2. System 0, for the slots that use it, may change those actions
        if hook is not None:
            actions = hook(arena, actions)
        # 3. step every arena, remembering where the tanks were
        pos_before, alive_before = arena.state.pos.clone(), arena.state.alive.clone()
        step = arena.step(actions)
        obs, priv = step.obs, step.priv
        starts = torch.zeros(arenas, n_tanks, dtype=torch.bool)
        # 4. speed = distance moved x control rate, for tanks alive before and after the step
        #    (a respawn teleport is not movement)
        alive_both = (alive_before & arena.state.alive).float()
        speed_sum += (arena.state.pos - pos_before).norm(dim=-1) * control_hz * alive_both
        alive_count += alive_both
        # 5. the clock ends every arena's match at the same step
        if bool(step.done.all()):
            episode = step.episode
            break
    if episode is None:
        raise RuntimeError("the match did not finish within max_steps")
    # A tank wins its arena as the sole points leader (the winner is -1 on a tie).
    won = torch.arange(n_tanks).expand(arenas, n_tanks) == episode.winner.unsqueeze(1)
    return LineupResult(labels, episode.points.float(), episode.kills, episode.deaths,
                        episode.self_kills, episode.shots, episode.pickups,
                        episode.still_steps, episode.alive_steps,
                        speed_sum / alive_count.clamp(min=1), won)


def summarize(res: LineupResult, seconds: float) -> list[dict[str, Any]]:
    """One row per tank: means over arenas with bootstrap intervals, rates per minute.

    Args:
        res: The per-arena measurements of ``run_lineup``.
        seconds: Match length, to turn counts into per-minute rates.

    Returns:
        One dict per tank slot, as written to the JSON's "summary".
    """
    minutes = seconds / 60
    rows = []
    for tank, label in enumerate(res.labels):
        kills, deaths = res.kills[:, tank].double(), res.deaths[:, tank].double()
        alive = float(res.alive_steps[:, tank].sum())
        kills_lo, kills_hi = bootstrap_ci(kills)
        rows.append({
            "label": label,
            "points": float(res.points[:, tank].mean()),
            "points_ci": bootstrap_ci(res.points[:, tank]),
            "win_rate": float(res.won[:, tank].double().mean()),
            "win_rate_ci": bootstrap_ci(res.won[:, tank].double()),
            "kills": float(kills.mean()), "deaths": float(deaths.mean()),
            # pooled K/D over all arenas (at least one death in the denominator)
            "kd": float(kills.sum() / deaths.sum().clamp(min=1)),
            "kd_ci": bootstrap_ratio_ci(kills, deaths),
            "kills_per_min": float(kills.mean()) / minutes,
            "kills_per_min_ci": (kills_lo / minutes, kills_hi / minutes),
            "deaths_per_min": float(deaths.mean()) / minutes,
            # share of the alive steps the tank stood (nearly) still
            "still_pct": 100 * float(res.still_steps[:, tank].sum()) / max(alive, 1.0),
            "pickups_per_min": float(res.pickups[:, tank].double().mean()) / minutes,
            "self_kills": float(res.self_kills[:, tank].double().mean()),
            "mean_speed": float(res.mean_speed[:, tank].mean()),
        })
    return rows


def render_table(rows: list[dict[str, Any]]) -> str:
    """Aligned text table, label column first."""
    head = (f"{'tank':14s} {'points/arena [95% CI]':>24s} {'win% [95% CI]':>20s} {'K':>5s} "
            f"{'D':>5s} {'K/D':>5s} {'K/min':>6s} {'D/min':>6s} {'still%':>7s} {'pick/min':>8s} "
            f"{'self':>5s}")
    lines = [head]
    for row in rows:
        points_lo, points_hi = row["points_ci"]
        win_lo, win_hi = row["win_rate_ci"]
        lines.append(f"{row['label']:14.14s} {row['points']:7.2f} "
                     f"[{points_lo:6.2f},{points_hi:6.2f}]   "
                     f"{100 * row['win_rate']:5.1f} [{100 * win_lo:4.0f},{100 * win_hi:4.0f}] "
                     f"{row['kills']:5.2f} {row['deaths']:5.2f} {row['kd']:5.2f} "
                     f"{row['kills_per_min']:6.2f} {row['deaths_per_min']:6.2f} "
                     f"{row['still_pct']:7.1f} {row['pickups_per_min']:8.2f} "
                     f"{row['self_kills']:5.2f}")
    return "\n".join(lines)


def system0_hook(modes: Sequence[str], cfg: EnvConfig) -> ActionHook | None:
    """System 0 for the tank slots whose mode is ``"dodge"`` (the shield) or ``"aim"`` (the
    shield, then the lead-aiming turret and trigger gate); None when no slot asks for it.

    Args:
        modes: One of SYSTEM0_MODES per tank slot.
        cfg: The match rules.

    Returns:
        ``hook(arena, actions)`` for ``run_lineup``, or None.
    """
    bad = []
    for mode in modes:
        if mode not in SYSTEM0_MODES:
            bad.append(mode)
    if bad:
        raise ValueError(f"system0 modes must be among {SYSTEM0_MODES}, not {bad}")
    shielded = []
    aiming = []
    for mode in modes:
        shielded.append(mode != "off")
        aiming.append(mode == "aim")
    dodge = torch.tensor(shielded)  # [K]: slots behind the shield
    aim = torch.tensor(aiming)  # [K]: slots that also aim
    if not bool(dodge.any()):
        return None
    shield = DodgeShield(cfg)

    def hook(arena: BrawlArena, actions: torch.Tensor) -> torch.Tensor:
        # 1. the shield may replace the drive and turn keys of the shielded slots (a dodge)
        only = dodge.to(actions.device).expand(actions.shape[0], -1)
        out, _ = shield(arena.state, actions, arena.items if cfg.items else None, only=only)
        # 2. the "aim" slots then take the aim layer's turret key and trigger
        if bool(aim.any()):
            aimed, _ = aim_actions(arena.state, cfg, out,
                                   held=arena.items.held if cfg.items else None)
            out = torch.where(aim.to(actions.device).view(1, -1, 1), aimed, out)
        return out

    return hook


def main(argv: list[str] | None = None) -> None:
    """Run the lineup, log the table, and write the summary plus raw arrays as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--arenas", type=int, default=48)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--items", type=int, choices=[0, 1], default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--split", default="val", help="brawl map split")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(args.threads)
    # 1. Arena v2 rules with exact physics (no domain randomisation), as in the web app
    cfg = replace(arena2_config(), dr_enabled=False, items=bool(args.items))
    maps = load_maps(args.split, path=BRAWL_MAP_PATH)
    # 2. the tanks, and which of them play behind System 0
    entries = load_registry(args.registry)
    modes = []
    for e in entries:
        modes.append(str(e.get("system0", "off")))
    # 3. play the matches and summarize them per tank
    measurements = run_lineup(entries, cfg, maps, args.arenas, args.seconds, args.seed,
                              hook=system0_hook(modes, cfg))
    rows = summarize(measurements, args.seconds)
    logger.info("lineup %s, %d arenas x %.0f s, items %s\n%s", args.registry, args.arenas,
                args.seconds, "on" if args.items else "off", render_table(rows))
    # 4. JSON: the settings, the summary rows and the raw per-arena arrays
    settings = {"arenas": args.arenas, "seconds": args.seconds, "items": bool(args.items),
                "seed": args.seed, "split": args.split, "system0": modes}
    raw = {}
    for key in RAW:
        raw[key] = getattr(measurements, key).tolist()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"registry": str(args.registry), "settings": settings,
                                    "labels": measurements.labels, "summary": rows, "raw": raw},
                                   indent=2) + "\n")


if __name__ == "__main__":
    main()
