"""Generate the map banks.

``carom-make-maps --seed 0 --out data/maps/maps_v1.npz`` builds the duel bank (16 m maps);
``carom-make-maps --brawl`` rebuilds the Arena v2 brawl bank (``data/maps/brawl_v1.npz``,
33 m mazes). With their default seeds both reproduce the shipped files exactly.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import logging
from pathlib import Path

import numpy as np

from carom.env.brawl_maps import BRAWL_MAP_PATH, BRAWL_SEED, build_brawl_bank, save_brawl_bank
from carom.env.maps import (
    SPLITS,
    build_extra_mazes,
    build_map_bank,
    save_map_bank,
    write_checksums,
)

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Build, save, and checksum the duel map bank, or the brawl bank with ``--brawl``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None,
                        help=f"default: 0 for the duel bank, {BRAWL_SEED} with --brawl")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: data/maps/maps_v1.npz (brawl_v1.npz with --brawl)")
    parser.add_argument("--brawl", action="store_true", help="build the Arena v2 brawl bank")
    parser.add_argument("--n-id", type=int, default=25_000)
    parser.add_argument("--n-ood", type=int, default=2_500)
    parser.add_argument("--extra-mazes", type=int, default=0,
                        help="also write N maze-training maps (showcase champions) next to --out")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if args.brawl:
        seed = BRAWL_SEED if args.seed is None else args.seed
        sha = save_brawl_bank(build_brawl_bank(seed=seed), args.out or BRAWL_MAP_PATH)
        logger.info("brawl bank (seed %d): training maps sha256 %s", seed, sha[:12])
        return
    seed = 0 if args.seed is None else args.seed
    out = args.out or Path("data/maps/maps_v1.npz")
    bank = build_map_bank(seed=seed, n_id=args.n_id, n_ood=args.n_ood)
    checksums = save_map_bank(bank, out)
    write_checksums(checksums, out.with_name("checksums.json"))
    for split in SPLITS:
        logger.info("%s: %d maps, sha256 %s", split, len(bank[split]), checksums[split][:12])
    if not args.extra_mazes:
        return
    # maze maps for training that appear in none of the bank's splits
    exclude = set()
    for s in SPLITS:
        for m in bank[s]:
            exclude.add(m.tobytes())
    mazes = build_extra_mazes(seed + 1, args.extra_mazes, exclude)
    maze_out = out.with_name("maze_train.npz")
    np.savez_compressed(maze_out, train=mazes)
    logger.info("maze_train: %d maps -> %s", len(mazes), maze_out)


if __name__ == "__main__":
    main()
