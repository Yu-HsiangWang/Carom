"""Pick PPO hyperparameters: a round robin of the hyperparameter sweep's runs on validation maps.

``carom-select-hparams --runs runs/E6_* --games 512
--out data/results/hyperparameter_selection.json``
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from carom.env.config import EnvConfig
from carom.env.maps import load_maps
from carom.eval.controllers import make_controller
from carom.eval.match import play_matches

logger = logging.getLogger(__name__)


def rank_configs(scores: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Order configs by mean score against the others (diagonal ignored)."""
    means = np.nanmean(scores, axis=1)
    order = []  # config indices, best mean score first
    for i in np.argsort(-means):
        order.append(int(i))
    return order, means


def main(argv: list[str] | None = None) -> None:
    """Round robin between the final agents of the given runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--games", type=int, default=512)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path,
                        default=Path("data/results/hyperparameter_selection.json"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    runs = []  # the runs that finished
    for run in args.runs:
        if (run / "final.pt").exists():
            runs.append(run)
    cfg, maps = EnvConfig(), load_maps(args.split)
    n_runs = len(runs)
    # scores[i, j]: run i's score against run j (wins + half the draws, per game)
    scores = np.full((n_runs, n_runs), np.nan)
    for i in range(n_runs):
        for j in range(i + 1, n_runs):  # every pair once, i < j
            a = make_controller({"id": f"r{i}", "kind": "net",
                                 "path": str(runs[i] / "final.pt")},
                                cfg, args.games // 2, args.device)
            b = make_controller({"id": f"r{j}", "kind": "net",
                                 "path": str(runs[j] / "final.pt")},
                                cfg, args.games // 2, args.device)
            outcome = play_matches(a, b, maps, args.games, cfg, args.device, seed=0)
            scores[i, j] = (outcome.wins_a + 0.5 * outcome.draws) / outcome.games
            scores[j, i] = 1.0 - scores[i, j]
    # rank the configs by mean score and record each run's PPO settings
    order, means = rank_configs(scores)
    rows = []
    for i, run in enumerate(runs):
        ppo = OmegaConf.load(run / "config.yaml").ppo
        rows.append({"run": run.name, "lr": float(ppo.lr), "ent_coef": float(ppo.ent_coef),
                     "mean_score": float(means[i])})
    selection = {"split": args.split, "games_per_pair": args.games, "configs": rows,
                 "best": rows[order[0]], "scores": scores.tolist()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selection, indent=2) + "\n")
    logger.info("best: %s", rows[order[0]])


if __name__ == "__main__":
    main()
