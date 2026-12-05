"""Collect every run's training curves into one JSON for the notebooks.

``carom-curves --runs runs --out data/results/training_curves.json`` reads each
``runs/<run>/metrics.csv`` (and the imitation runs' ``rounds.json``) through
``analysis/curves.py``. Copy the run folders from the GPU box into ``runs/`` first.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
from pathlib import Path

from carom.analysis.curves import collect

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Write the curves of every run under ``--runs`` to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("data/results/training_curves.json"))
    parser.add_argument("--points", type=int, default=120, help="bins per run and series")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    curves = collect(args.runs, args.points)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(curves, allow_nan=False) + "\n")
    logger.info("%d training runs and %d imitation runs -> %s", len(curves["runs"]),
                len(curves["imitation"]), args.out)


if __name__ == "__main__":
    main()
