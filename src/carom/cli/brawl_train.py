"""Arena v2 self-play: seven-tank deathmatches where kills are points.

``carom-brawl-train --name dense --reward dense --warm-start runs/E10_dense_.../final.pt``
trains one PPO run of ``BrawlTrainer`` (``rl/brawl_trainer.py``) and writes it to
``runs/E12_<name>_<timestamp>/`` (or ``--run-dir``). ``--reward`` picks one of the presets below.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import logging
import time
from pathlib import Path

from carom.env.brawl import BrawlReward
from carom.rl.brawl_trainer import SYSTEM0_MODES, BrawlTrainConfig, BrawlTrainer
from carom.rl.ppo import PPOConfig

logger = logging.getLogger(__name__)

# Reward presets (BrawlReward in env/brawl.py). Every preset pays +1 per kill and charges deaths
# (-0.3 unless set) and self-kills (-1), so the tanks stay hungry; they differ like the Arena
# v1 rewards.
REWARDS = {
    "binary": BrawlReward(hit=0.0, win=1.0),  # + a match-win bonus only
    "sparse": BrawlReward(),  # + hit events (annealed during training)
    "dense": BrawlReward(dense_aim=0.05),  # + shaping that aims at the nearest enemy
    # kda (Arena v2 stage 2) plays for the most kills and the best K/D: a death costs what a kill
    # pays, the match leader gets a bonus, and power-ups pay while the shaping lasts.
    "kda": BrawlReward(death=-1.0, win=1.0, pickup=0.2),
    # hunt (System 0 training) is kda with half the death cost: with System 0 dodging, the
    # tanks should push for kills again.
    "hunt": BrawlReward(death=-0.5, win=1.0, pickup=0.2),
}


def build_config(argv: list[str] | None = None) -> BrawlTrainConfig:
    """Parse the command line into the configuration of one training run.

    Args:
        argv: Command-line arguments; None reads them from ``sys.argv``.

    Returns:
        The run's BrawlTrainConfig.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="run name, e.g. dense or omni")
    parser.add_argument("--reward", choices=sorted(REWARDS), required=True)
    parser.add_argument("--warm-start", default=None,
                        help="an Arena v1 final.pt or an Arena v2 checkpoint")
    parser.add_argument("--steps", type=int, default=300_000_000, help="agent-steps")
    parser.add_argument("--envs", type=int, default=1024, help="arenas (7 tanks each)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--items", action="store_true", help="power-ups on the field")
    parser.add_argument("--drill-every", type=float, default=0.0,
                        help="seconds between dodge drills per tank (0 = off; Arena v2 stage 3)")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-dir", type=Path, default=None, help="explicit run directory")
    parser.add_argument("--league", nargs="+", default=[],
                        help="checkpoints that join the opponents' draw (System 0 training: "
                             "the final Arena v2 nets)")
    parser.add_argument("--league-prob", type=float, default=0.5,
                        help="chance an opponent group plays a league net instead of a snapshot")
    parser.add_argument("--opponent-frac", type=float, default=0.25,
                        help="share of arenas where some tanks are opponents")
    parser.add_argument("--opponent-groups", type=int, default=1,
                        help="opponent arenas are split into groups that draw opponents "
                             "separately")
    parser.add_argument("--exact", action="store_true",
                        help="exact physics, no domain randomisation (as in the web app; System 0 "
                             "training)")
    parser.add_argument("--system0", choices=SYSTEM0_MODES, default="off",
                        help="System 0 in training (dodge, or dodge + aim) for every tank")
    args = parser.parse_args(argv)
    run_dir = args.run_dir or args.runs_root / f"E12_{args.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    return BrawlTrainConfig(
        run_dir=run_dir, total_steps=args.steps, num_envs=args.envs, seed=args.seed,
        device=args.device, warm_start=args.warm_start, reward=REWARDS[args.reward],
        items=args.items, drill_every=args.drill_every,
        # opponents: in opponent_frac of the arenas some tanks play a frozen snapshot of the
        # learner, or (with --league) one of the league checkpoints
        opponent_frac=args.opponent_frac, opponent_groups=args.opponent_groups,
        league=tuple(args.league), league_prob=args.league_prob,
        env_overrides={"dr_enabled": False} if args.exact else {},  # --exact: no randomisation
        system0=args.system0,
        ppo=PPOConfig(num_minibatches=16))


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and run one training job."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    # 1. configuration from the command line
    train_cfg = build_config(argv)
    # 2. build the arenas, the policy and the PPO learner (warm-started if asked)
    trainer = BrawlTrainer(train_cfg)
    logger.info("%s: %d iterations, %d arenas x %d tanks", train_cfg.run_dir.name,
                trainer.total_iters, train_cfg.num_envs, trainer.arena.n_tanks)
    # 3. self-play PPO up to the step budget; train() returns the final checkpoint
    logger.info("done: %s", trainer.train())


if __name__ == "__main__":
    main()
