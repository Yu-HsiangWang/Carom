"""Train one self-play run: ``carom-train selfplay=pfsp seed=0 tag=E1_pfsp_s0`` (Hydra overrides).

The config is ``configs/train.yaml`` plus the overrides. ``algo=ppo`` (the default) trains with
PPO (``SelfPlayTrainer``), ``algo=dqn`` with the off-policy ``DQNTrainer`` (the learner and
start-state study). The run writes its config, metrics and checkpoints, ending with
``final.pt``, to ``runs/<tag>_<timestamp>/``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
import sys
import time
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from carom.rl.dqn_trainer import DQNTrainer
from carom.rl.trainer import SelfPlayTrainer
from carom.utils.run_dir import create_run_dir

logger = logging.getLogger(__name__)
CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"  # <repo>/configs


def load_config(overrides: list[str], config_name: str = "train") -> DictConfig:
    """Compose a config from ``configs/`` the way the command line does.

    Args:
        overrides: Hydra overrides, e.g. ``["selfplay=pfsp", "seed=1"]``.
        config_name: Base config file in ``configs/``, without ``.yaml``.

    Returns:
        The composed config.
    """
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name=config_name, overrides=list(overrides))


def run_name(cfg: DictConfig) -> str:
    """Run directory name: ``<tag>_<timestamp>`` for a tagged run, else a name built from the
    experiment, self-play scheme, model, reward, maps and seed."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if cfg.tag:
        return f"{cfg.tag}_{stamp}"
    return (f"{cfg.exp}_{cfg.selfplay.name}_{cfg.model.name}_{cfg.reward.name}_"
            f"{cfg.maps.name}_s{cfg.seed}_{stamp}")


def find_resumable(cfg: DictConfig) -> Path | None:
    """The latest run of this tag that saved a trainer state but has no ``final.pt`` (it
    crashed or was stopped), or None.

    Only ``<tag>_<timestamp>`` directories count, so ``E10_omni`` never resumes a run of
    ``E10_omni_fan``.
    """
    if not cfg.tag:
        return None
    # Newest first: the timestamp in the name sorts in time order.
    for run_dir in sorted(Path(cfg.runs_root).glob(f"{cfg.tag}_[0-9]*"), reverse=True):
        if (run_dir / "trainer_state.pt").exists() and not (run_dir / "final.pt").exists():
            return run_dir
    return None


def main(argv: list[str] | None = None) -> None:
    """Compose the config, create or resume the run directory, and train."""
    # 1. config: configs/train.yaml plus the overrides
    overrides = sys.argv[1:] if argv is None else argv
    cfg = load_config(overrides)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    # 2. continue an unfinished run with the same tag, or start a new run directory
    run_dir = find_resumable(cfg) or create_run_dir(Path(cfg.runs_root), run_name(cfg), cfg)
    logger.info("run dir %s", run_dir)
    # 3. train with PPO (default) or DQN; train() returns the path of the final policy
    trainer_cls = DQNTrainer if cfg.algo == "dqn" else SelfPlayTrainer
    final_policy = trainer_cls(cfg, run_dir).train()
    logger.info("final policy %s", final_policy)


if __name__ == "__main__":
    main()
