"""Analysis CLI: ``carom-analyze <collect|probes|sae|counterfactual|errors> ...``.

``collect`` records a network's recurrent features in games against the bots; ``probes`` fits
linear probes and ``sae`` a sparse autoencoder to them; ``counterfactual`` hides the enemy,
wipes the memory or mirrors the view and measures the effect; ``errors`` sorts each agent's
losses by cause and maps where it dies.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from carom.analysis.collect import collect_rollouts
from carom.analysis.counterfactual import counterfactual_suite
from carom.analysis.errors import classify_losses, death_heatmap
from carom.analysis.probes import fit_probes
from carom.analysis.sae import label_features, train_sae
from carom.env.config import EnvConfig
from carom.env.maps import load_maps
from carom.eval.tournament import ControllerFactory

logger = logging.getLogger(__name__)


def _device(name: str | None) -> str:
    """The requested device, else CUDA when available, else the CPU."""
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _write(path: Path, obj: object) -> None:
    """Write ``obj`` as indented JSON (NumPy numbers as floats), creating the parent folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")
    logger.info("wrote %s", path)


def _strongest_first(label: dict[str, Any]) -> float:
    """Sort key: minus the size of a feature's correlation with its game variable."""
    return -abs(label["r"])


def cmd_collect(args: argparse.Namespace) -> None:
    """Record ``--rows`` steps of features and game variables to a ``.npz`` file."""
    rollouts = collect_rollouts(args.agent, args.opponents, load_maps(args.split), args.rows,
                                EnvConfig(), _device(args.device), seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **rollouts)  # type: ignore[arg-type]
    logger.info("saved %d rows to %s", len(rollouts["features"]), args.out)


def cmd_probes(args: argparse.Namespace) -> None:
    """Linear probes: which game variables can be read out of the features."""
    with np.load(args.data) as d:
        rollouts = {}  # array name -> array
        for k in d.files:
            rollouts[k] = d[k]
        _write(Path(args.out), fit_probes(rollouts, seed=args.seed))


def cmd_sae(args: argparse.Namespace) -> None:
    """Train a sparse autoencoder on the features and label its features by game variable."""
    with np.load(args.data) as d:
        rollouts = {}  # array name -> array
        for k in d.files:
            rollouts[k] = d[k]
    model, stats = train_sae(rollouts["features"].astype(np.float32), steps=args.steps,
                             device=_device(args.device))
    codes = model.encode(rollouts["features"].astype(np.float32))
    # the game variables each feature is compared against
    variables = {"enemy_visible": rollouts["visible"], "since_seen": rollouts["since_seen"],
                 "enemy_dx": rollouts["enemy_rel"][:, 0],
                 "enemy_dy": rollouts["enemy_rel"][:, 1],
                 "enemy_dist": np.linalg.norm(rollouts["enemy_rel"], axis=1),
                 "shell_incoming": rollouts["shell_incoming"],
                 "fire": rollouts["actions"][:, 3]}
    labels = label_features(codes, variables)
    # keep features active on more than 0.1% of the rows; report the 40 most correlated
    alive = []
    for lab in labels:
        if lab["freq"] > 0.001:
            alive.append(lab)
    top = sorted(alive, key=_strongest_first)[:40]
    torch.save(model.state_dict(), Path(args.out).with_suffix(".pt"))
    best_vars = []  # the game variable each kept feature tracks best
    for lab in alive:
        best_vars.append(lab["best_var"])
    _write(Path(args.out), {"stats": stats, "top_features": top,
                            "label_counts": Counter(best_vars)})


def cmd_counterfactual(args: argparse.Namespace) -> None:
    """Win-rate effects of hiding the enemy or wiping the memory, and mirror consistency."""
    _write(Path(args.out), counterfactual_suite(args.agent, args.opponent, load_maps(args.split),
                                                EnvConfig(), args.games, _device(args.device)))


def cmd_errors(args: argparse.Namespace) -> None:
    """Loss causes and a death heatmap per agent, over games against each opponent bot."""
    from carom.eval.match import play_matches

    entries = json.loads(Path(args.entries).read_text())
    factory = ControllerFactory(EnvConfig(), _device(args.device))
    maps, out = load_maps(args.split), {}
    for agent in entries:
        causes: Counter = Counter()
        heat = np.zeros((16, 16), dtype=int)  # deaths per cell of the 16 x 16 map
        for opp in args.opponents:
            bot = {"id": opp, "kind": "scripted", "bot": opp, "seed": 1}
            r = play_matches(factory(agent, args.games // 2), factory(bot, args.games // 2),
                             maps, args.games, EnvConfig(), _device(args.device), seed=0,
                             record_events=True)
            causes.update(classify_losses(r.events, r.episodes))
            heat += death_heatmap(r.events, "a")
        out[agent["id"]] = {"loss_causes": dict(causes), "death_heatmap": heat.tolist()}
    _write(Path(args.out), out)


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the chosen analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    c = subparsers.add_parser("collect")
    c.add_argument("--agent", required=True)
    c.add_argument("--opponents", nargs="+", default=["chaser", "kiter", "sniper"])
    c.add_argument("--rows", type=int, default=200_000)
    c.add_argument("--split", default="test_id")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default=None)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_collect)
    for name, func in (("probes", cmd_probes), ("sae", cmd_sae)):
        s = subparsers.add_parser(name)
        s.add_argument("--data", required=True)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--steps", type=int, default=20_000)
        s.add_argument("--device", default=None)
        s.add_argument("--out", required=True)
        s.set_defaults(func=func)
    cf = subparsers.add_parser("counterfactual")
    cf.add_argument("--agent", required=True)
    cf.add_argument("--opponent", default="chaser")
    cf.add_argument("--games", type=int, default=1024)
    cf.add_argument("--split", default="test_id")
    cf.add_argument("--device", default=None)
    cf.add_argument("--out", required=True)
    cf.set_defaults(func=cmd_counterfactual)
    e = subparsers.add_parser("errors")
    e.add_argument("--entries", required=True)
    e.add_argument("--opponents", nargs="+", default=["chaser", "kiter", "sniper"])
    e.add_argument("--games", type=int, default=256)
    e.add_argument("--split", default="test_id")
    e.add_argument("--device", default=None)
    e.add_argument("--out", default="data/results/errors.json")
    e.set_defaults(func=cmd_errors)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
