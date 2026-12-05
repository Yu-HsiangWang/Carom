"""SelfPlayTrainer: one self-play PPO training run (``carom-train``).

It builds the arena, the learners and their opponents from a Hydra config, then repeats
collect -> PPO update -> snapshot -> opponent rotation -> logging until the step budget is
spent. ``DQNTrainer`` (dqn_trainer.py) reuses all of it except the learning rule.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import glob
import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from carom.env.arena import StepResult, TankArena
from carom.env.config import EnvConfig
from carom.env.csrl import CSRLConfig, CSRLResetter, csrl_alpha
from carom.env.maps import load_maps
from carom.env.omnireset import OmniConfig, OmniResetter
from carom.models import ModelConfig, PolicyNet, build_model
from carom.rl.checkpoint import (
    load_policy,
    load_trainer_state,
    save_policy,
    save_trainer_state,
)
from carom.rl.extend import ExtendConfig, monitor_history, still_climbing
from carom.rl.monitor import monitor_vs_bots
from carom.rl.opponents import OpponentManager
from carom.rl.pool import SnapshotPool
from carom.rl.ppo import PPOConfig, PPOUpdater
from carom.rl.rollout import Carry, LearnerContext, collect_rollout
from carom.rl.samplers import (
    ADVERSARY,
    FixedSampler,
    FSPSampler,
    HardenSampler,
    OpponentSampler,
    build_sampler,
)
from carom.rl.schedule import linear_anneal
from carom.utils.metrics_log import MetricsLogger
from carom.utils.seed import set_seed

logger = logging.getLogger(__name__)


def as_dict(node: Any) -> dict[str, Any]:
    """OmegaConf node -> plain ``dict[str, Any]`` (empty for None)."""
    if node is None:
        return {}
    d = OmegaConf.to_container(node, resolve=True)
    if not isinstance(d, dict):
        raise TypeError(f"expected a mapping config node, got {type(d).__name__}")
    plain = {}
    for key, value in d.items():
        plain[str(key)] = value
    return plain


def _pick_device(name: str) -> torch.device:
    """The device named ``name``, except that CUDA falls back to the CPU when no GPU is present."""
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        return torch.device("cpu")
    return torch.device(name)


def _env_config(cfg: DictConfig) -> EnvConfig:
    """The arena settings (``cfg.env``) with the reward settings (``cfg.reward``) merged in."""
    reward = as_dict(cfg.reward)
    env_settings = as_dict(cfg.env)
    env_settings["hit_reward"] = float(reward["hit_reward"])
    env_settings["dense_aim"] = float(reward.get("dense_aim", 0.0))
    env_settings["dense_zone"] = float(reward.get("dense_zone", 0.0))
    return EnvConfig(**env_settings)


def _reset_schemes(
    csrl_cfg: CSRLConfig, omni_cfg: OmniConfig, arena: TankArena,
) -> tuple[CSRLResetter | None, OmniResetter | None]:
    """Build the enabled start-state scheme (at most one) as the arena's reset hook.

    Returns:
        ``(csrl, omni)``, with None for a scheme that is off.
    """
    csrl: CSRLResetter | None = None
    if csrl_cfg.enabled:
        csrl = CSRLResetter(csrl_cfg)
        arena.reset_fn = csrl
    omni: OmniResetter | None = None
    if omni_cfg.enabled:
        if csrl is not None:
            raise ValueError("choose one reset scheme: csrl or omni")
        omni = OmniResetter(omni_cfg, csrl_cfg, arena.maps)
        arena.reset_fn = omni
    return csrl, omni


def _learner_metrics(name: str, tallies: dict[str, float]) -> dict[str, float]:
    """One learner's episode statistics and its score against each kind of opponent.

    Args:
        name: The learner's name, the prefix of its keys in ``tallies``.
        tallies: The episode tallies of the last rollout.

    Returns:
        Metrics keyed ``<name>/<metric>``; a statistic with nothing to average is left out.
    """
    out: dict[str, float] = {}
    episodes = tallies.get(f"{name}/episodes", 0.0)
    if episodes > 0:
        decided = episodes - tallies.get(f"{name}/draws", 0.0)
        out[f"{name}/ep_len"] = tallies[f"{name}/len_sum"] / episodes
        out[f"{name}/draw_rate"] = tallies.get(f"{name}/draws", 0.0) / episodes
        out[f"{name}/accuracy"] = tallies[f"{name}/dealt"] / max(1.0, tallies[f"{name}/shots"])
        out[f"{name}/ricochet_kill_rate"] = tallies[f"{name}/ricochet_kills"] / max(1.0, decided)
    # score = (wins + 0.5 * draws) / games against each kind of opponent
    for kind in ("self", "snapshot", "live", "scripted"):
        games = tallies.get(f"{name}/{kind}_games", 0.0)
        if games > 0:
            out[f"{name}/{kind}_score"] = tallies[f"{name}/{kind}_score"] / games
    return out


class SelfPlayTrainer:
    """One training run (any self-play scheme, including the league)."""

    def __init__(self, cfg: DictConfig, run_dir: Path) -> None:
        """Build everything for the run in ``run_dir``, resuming if it holds a trainer state.

        Args:
            cfg: The composed Hydra config (``configs/train.yaml`` plus overrides).
            run_dir: Output directory: config, metrics, events, checkpoints, snapshot pool.
        """
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if not (self.run_dir / "config.yaml").exists():
            OmegaConf.save(cfg, self.run_dir / "config.yaml")
        (self.run_dir / "events.jsonl").touch()
        self.device = _pick_device(cfg.device)
        set_seed(int(cfg.seed))
        # Arena: the reward settings live in the env config
        self.env_cfg = _env_config(cfg)
        self.arena = TankArena(self.env_cfg, load_maps("train", list(cfg.maps.families)),
                               int(cfg.num_envs), self.device, seed=int(cfg.seed))
        # Optional start-state schemes (at most one): the CSRL curriculum or OmniReset
        self.csrl_cfg = CSRLConfig(**as_dict(cfg.get("csrl")))
        self.omni_cfg = OmniConfig(**as_dict(cfg.get("omni")))
        self.csrl, self.omni = _reset_schemes(self.csrl_cfg, self.omni_cfg, self.arena)
        self.val_maps = load_maps("val")
        self.layout = self.arena.layout
        self.ppo_cfg = PPOConfig(**as_dict(cfg.ppo))
        self.model_cfg = ModelConfig(**as_dict(cfg.model))
        # Budget: one iteration = one rollout of both tanks in every arena
        steps_per_iter = 2 * int(cfg.num_envs) * self._iter_len()
        self.total_iters = max(1, math.ceil(int(cfg.budget_steps) / steps_per_iter))
        self.base_iters = self.total_iters  # the planned budget; extensions only add to it
        self.extend_cfg = ExtendConfig(**as_dict(cfg.get("extend")))
        self.steps_per_iter = steps_per_iter
        self.rng = np.random.default_rng(int(cfg.seed))
        self.amp = self.device.type == "cuda" and self.ppo_cfg.bf16
        resume = load_trainer_state(self.run_dir / "trainer_state.pt")
        # a warm start (fine-tune) happens once; a resumed fine-tune continues its own state
        warm = self._warm_start_run() if resume is None else None
        self.pool = self._initial_pool(resume is not None, warm)
        # Learners: three for the league, otherwise one playing in every arena
        self.league: Any = None
        if cfg.selfplay.name == "league":
            from carom.rl.league import build_league

            self.contexts, self.league = build_league(self)
        else:
            all_envs = torch.arange(int(cfg.num_envs))
            self.contexts = [self.make_context("main", all_envs, self._sampler())]
        self.it = 0
        self.episodes_total = 0.0
        if resume is not None:
            self._load_state(resume)
        elif warm is not None:
            self._warm_start(warm)
        self.metrics = MetricsLogger(self.run_dir)
        self._update_curriculum()
        # First observations; every tank starts an episode
        obs, priv = self.arena.reset()
        self.carry = Carry(obs, priv, torch.ones(2 * self.arena.num_envs, dtype=torch.bool,
                                                 device=self.device))

    # ------------------------------------------------------------------ construction
    def _warm_start_run(self) -> Path | None:
        """The run named by ``init.run`` (a glob; latest match with a final.pt), if any."""
        pattern = (self.cfg.get("init") or {}).get("run")
        if not pattern:
            return None
        runs = []  # matching runs that finished (have a final.pt), in sorted order
        for path in sorted(glob.glob(str(pattern))):
            if (Path(path) / "final.pt").exists():
                runs.append(Path(path))
        if not runs:
            raise FileNotFoundError(f"no finished run matches init.run={pattern!r}")
        return runs[-1]

    def _initial_pool(self, resuming: bool, warm: Path | None) -> SnapshotPool:
        """Snapshot pool: this run's own (resume), the warm-start run's, or a new one."""
        pool_dir = self.run_dir / "pool"
        if resuming and pool_dir.exists():
            return SnapshotPool.load(pool_dir, self.layout, self.device,
                                     int(self.cfg.pool.cache_size))
        if warm is not None and (warm / "pool").exists():  # the source run's opponents
            return SnapshotPool.load(warm / "pool", self.layout, self.device,
                                     int(self.cfg.pool.cache_size))
        return SnapshotPool(self.layout, self.device, int(self.cfg.pool.cache_size))

    def _warm_start(self, run: Path) -> None:
        """Start every learner from ``run``'s final policy (fresh optimizer and schedule)."""
        model, meta = load_policy(run / "final.pt", self.device)
        for ctx in self.contexts:
            ctx.model.load_state_dict(model.state_dict())
        self._write_events([{"event": "warm_start", "from": str(run),
                             "env_steps": meta.get("env_steps"), "pool": len(self.pool)}])
        logger.info("warm start from %s (%d pool snapshots)", run, len(self.pool))

    def new_model(self) -> PolicyNet:
        """Fresh policy on the training device."""
        return build_model(self.model_cfg, self.layout).to(self.device)

    def make_context(
        self, name: str, env_ids: torch.Tensor, sampler: OpponentSampler,
        live_models: dict[str, PolicyNet] | None = None,
    ) -> LearnerContext:
        """Learner with its own optimizer and opponent manager over ``env_ids``."""
        model = self.new_model()
        updater = PPOUpdater(model, self.ppo_cfg, self.total_iters, seed=int(self.cfg.seed))
        return self._context(name, model, updater, env_ids, sampler, live_models)

    def _context(
        self, name: str, model: PolicyNet, updater: Any, env_ids: torch.Tensor,
        sampler: OpponentSampler, live_models: dict[str, PolicyNet] | None = None,
    ) -> LearnerContext:
        """Wrap a model and its updater with an opponent manager over ``env_ids``."""
        manager = OpponentManager(env_ids, int(self.cfg.opponents.n_groups), self.pool, sampler,
                                  self.rng, self.device, int(self.cfg.num_envs), live_models,
                                  env_cfg=self.env_cfg)
        state = torch.zeros(2 * int(self.cfg.num_envs), model.state_dim, device=self.device)
        return LearnerContext(name, model, self.model_cfg, updater, manager,
                              env_ids.to(self.device), state)

    def _iter_len(self) -> int:
        """Arena steps per training iteration (the PPO rollout length)."""
        return self.ppo_cfg.rollout_len

    def _sampler(self) -> OpponentSampler:
        """The opponent sampler of the configured self-play scheme (``selfplay.name``)."""
        sp = self.cfg.selfplay
        if sp.name == "pool":
            return self._fixed_pool()
        if sp.name == "harden":
            return self._harden()
        if sp.name == "fixed":
            target, meta = load_policy(Path(sp.target_ckpt), self.device)
            sid = self.pool.add(target, ModelConfig(**meta["model_cfg"]),
                                {"role": "target", "path": str(sp.target_ckpt)})
            return FixedSampler(sid)
        kwargs = {}  # every setting of the scheme except its name
        for key, value in as_dict(sp).items():
            if key != "name":
                kwargs[key] = value
        return build_sampler(str(sp.name), **kwargs)

    def _fixed_pool(self) -> OpponentSampler:
        """Frozen policies (glob patterns, latest match) plus scripted bots; never self-play."""
        sp = self.cfg.selfplay
        present = set()  # checkpoint paths already in the pool
        for sid in self.pool.ids(role="fixed"):
            present.add(self.pool.meta(sid).get("path"))
        for pattern in sp.ckpts:
            matches = sorted(glob.glob(str(pattern)))
            if not matches:
                raise FileNotFoundError(f"no checkpoint matches {pattern!r}")
            if matches[-1] in present:  # already restored from the saved pool on resume
                continue
            model, meta = load_policy(Path(matches[-1]), self.device)
            self.pool.add(model, ModelConfig(**meta["model_cfg"]),
                          {"role": "fixed", "path": matches[-1]})
        return FSPSampler(self_frac=0.0, roles=["fixed"], bot_frac=float(sp.bot_frac),
                          bots=list(sp.bots))

    # AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang.
    def _harden(self) -> OpponentSampler:
        """The stress test's adversarial fine-tune: add the frozen exploiters
        (``selfplay.adversaries``, glob patterns, latest match) to the warm-started pool under
        role ``adversary``."""
        sp = self.cfg.selfplay
        present = set()  # checkpoint paths already in the pool
        for sid in self.pool.ids(role=ADVERSARY):
            present.add(self.pool.meta(sid).get("path"))
        for pattern in sp.adversaries:
            matches = sorted(glob.glob(str(pattern)))
            if not matches:
                raise FileNotFoundError(f"no exploiter checkpoint matches {pattern!r}")
            if matches[-1] in present:  # already restored from the saved pool on resume
                continue
            model, meta = load_policy(Path(matches[-1]), self.device)
            self.pool.add(model, ModelConfig(**meta["model_cfg"]),
                          {"role": ADVERSARY, "path": matches[-1]})
            present.add(matches[-1])
        return HardenSampler(adv_frac=float(sp.adv_frac), self_frac=float(sp.self_frac),
                             power=float(sp.power), bot_frac=float(sp.bot_frac),
                             bots=list(sp.bots))

    def _extend(self) -> bool:
        """At the end of the plan: add budget if the learning curve is still climbing."""
        ext = self.extend_cfg
        cap = int(ext.max_factor * self.base_iters)
        if not ext.enabled or self.total_iters >= cap:
            return False
        if not still_climbing(monitor_history(self.run_dir / "metrics.csv"), self.total_iters,
                              ext):
            return False
        new_total = min(cap, self.total_iters + max(1, round(ext.step * self.base_iters)))
        logger.info("learning curve still climbing: %d -> %d iterations", self.total_iters,
                    new_total)
        self._write_events([{"event": "extend", "from": self.total_iters, "to": new_total}])
        self.total_iters = new_total
        for ctx in self.contexts:
            ctx.updater.total_iters = new_total  # the lr and entropy schedules stretch with it
        return True

    def _omni_feedback(self, res: StepResult) -> None:
        """Success-guided sampling: credit each finished episode to its start region."""
        assert self.omni is not None
        done = res.done & (res.episode.start_config >= 0)
        if bool(done.any()):
            winner = res.episode.winner[done]
            outcome = (winner == 0).float() + 0.5 * (winner == -1).float()  # win 1, draw 0.5
            self.omni.sgs.update(res.episode.start_config[done], outcome)

    def _update_curriculum(self) -> None:
        """Advance the CSRL reset curriculum; after ``until_frac`` of the budget the arena
        goes back to the fair spawns (the deployment distribution)."""
        if self.csrl is None:
            return
        step, budget = self.it * self.steps_per_iter, int(self.cfg.budget_steps)
        self.csrl.alpha = csrl_alpha(step, budget, self.csrl_cfg)
        on = step < self.csrl_cfg.until_frac * budget
        self.arena.reset_fn = self.csrl if on else None

    # ------------------------------------------------------------------ main loop
    def collect(self, on_step: Callable[[StepResult], None] | None = None) -> dict[str, float]:
        """One rollout for every learner (exposed for tests)."""
        self.carry, tallies = collect_rollout(self.arena, self.contexts, self.carry, self.ppo_cfg,
                                              self.amp, on_step)
        return tallies

    def train(self, stop_after: int | None = None) -> Path:
        """Train until the budget is spent (or for ``stop_after`` iterations in this call).

        Returns:
            Path of ``final.pt`` (written only when the budget is spent).
        """
        cfg = self.cfg
        done_here = 0
        # At the planned budget, _extend may add iterations while the curve is still climbing.
        while self.it < self.total_iters or self._extend():
            t0 = time.perf_counter()
            # 1. advance the reset curriculum (CSRL only)
            self._update_curriculum()
            # 2. collect one rollout for every learner
            tallies = self.collect(self._omni_feedback if self.omni is not None else None)
            t_collect = time.perf_counter() - t0
            # 3. PPO update of every learner on its rollout
            upd = self._learn()
            # 4. fade the hit-reward shaping linearly to zero over reward.anneal_frac of the run
            self.arena.shaping_weight = linear_anneal(self.it + 1, self.total_iters, 1.0, 0.0,
                                                      frac=float(cfg.reward.anneal_frac))
            # 5. snapshot into the opponent pool (league rules if any), then re-draw some groups
            events = self._snapshot_and_league(tallies)
            self._rotate()
            # 6. log metrics, with the periodic monitor games against the scripted bots
            metrics = self._metrics(tallies, upd, time.perf_counter() - t0, t_collect)
            if self._monitor_due():
                metrics.update(monitor_vs_bots(self.contexts[0].model, self.env_cfg,
                                               self.val_maps, list(cfg.monitor.bots),
                                               int(cfg.monitor.games), self.device,
                                               int(cfg.seed)))
            self.metrics.log(self.it, metrics)
            self._write_events(events)
            self.it += 1
            done_here += 1
            # 7. checkpoints: the policy at fixed budget fractions, the full state for resume
            self._fraction_checkpoint()
            if self.it % int(cfg.save_every) == 0 or (stop_after and done_here >= stop_after):
                self._save_state()
            if stop_after is not None and done_here >= stop_after and self.it < self.total_iters:
                self.metrics.close()
                return self.run_dir / "final.pt"
        final = self.run_dir / "final.pt"
        self._save_policy(final)
        self.pool.save(self.run_dir / "pool")
        self.metrics.close()
        return final

    def _learn(self) -> dict[str, float]:
        """PPO update of every learner on its fresh rollout; returns prefixed statistics."""
        upd: dict[str, float] = {}
        for ctx in self.contexts:
            assert ctx.buffer is not None
            stats = ctx.updater.update(ctx.buffer, self.it)
            for key, value in stats.items():
                upd[f"{ctx.name}/{key}"] = value
        return upd

    def _snapshot_and_league(self, tallies: dict[str, float]) -> list[dict[str, Any]]:
        """Add the main policy to the pool every ``pool.snapshot_every`` iterations (the
        league applies its own rules); returns the events to log."""
        if self.league is not None:
            return list(self.league.after_update(self.it, tallies))
        if self.cfg.selfplay.name in ("fixed", "pool"):  # fixed opponents: no snapshots
            return []
        if (self.it + 1) % int(self.cfg.pool.snapshot_every) != 0:
            return []
        main = self.contexts[0]
        sid = self.pool.add(main.model, self.model_cfg, {"role": "main", "iteration": self.it})
        return [{"event": "snapshot", "role": "main", "id": sid}]

    def _rotate(self) -> None:
        """Re-draw some opponent groups; arenas whose opponent changed restart their match."""
        mask = torch.zeros(self.arena.num_envs, dtype=torch.bool, device=self.device)
        for ctx in self.contexts:
            mask |= ctx.manager.rotate(int(self.cfg.opponents.rotate_per_iter))
        if bool(mask.any()):
            obs, priv = self.arena.force_reset(mask)
            self.carry = Carry(obs, priv, self.carry.starts | mask.repeat_interleave(2))

    def _monitor_due(self) -> bool:
        """Monitor every ``monitor.every`` iterations and at the last one (0 = never)."""
        every = int(self.cfg.monitor.every)
        return every > 0 and ((self.it + 1) % every == 0 or self.it + 1 == self.total_iters)

    def _metrics(self, tallies: dict[str, float], upd: dict[str, float], dt: float,
                 t_collect: float) -> dict[str, float]:
        """One row of metrics.csv: speed, reset-scheme state, per-learner episode statistics
        and scores by opponent kind, then the update statistics ``upd``."""
        out: dict[str, float] = {
            "env_steps": float((self.it + 1) * self.steps_per_iter),
            "sps": self.steps_per_iter / dt,
            "collect_frac": t_collect / dt,
            "shaping_weight": self.arena.shaping_weight,
            "pool_size": float(len(self.pool)),
        }
        if self.omni is not None:
            probs = self.omni.probabilities()
            for i, region in enumerate(self.omni.regions):
                out[f"omni/p_{region}"] = float(self.omni.sgs.p[i])
                out[f"omni/w_{region}"] = float(probs[i])
        if self.csrl is not None:
            out["csrl_alpha"] = self.csrl.alpha
            out["csrl_on"] = float(self.arena.reset_fn is not None)
        if self.device.type == "cuda":
            out["gpu_mem_gb"] = torch.cuda.max_memory_reserved(self.device) / 1e9
        for ctx in self.contexts:
            self.episodes_total += tallies.get(f"{ctx.name}/episodes", 0.0)
            out.update(_learner_metrics(ctx.name, tallies))
            out[f"{ctx.name}/learner_samples"] = float(ctx.env_steps)
        out["episodes_total"] = self.episodes_total
        out.update(upd)
        return out

    # ------------------------------------------------------------------ persistence
    def _meta(self, ctx: LearnerContext) -> dict[str, Any]:
        """Run description stored in every policy checkpoint."""
        cfg = self.cfg
        return {"scheme": str(cfg.selfplay.name), "role": ctx.name, "seed": int(cfg.seed),
                "run": self.run_dir.name, "exp": str(cfg.exp), "tag": cfg.tag,
                "model": self.model_cfg.name, "reward": str(cfg.reward.name),
                "maps": str(cfg.maps.name), "iteration": self.it,
                "env_steps": self.it * self.steps_per_iter, "algo": "ppo",
                "csrl": self.csrl is not None}

    def _save_policy(self, path: Path) -> None:
        """Save the main learner's policy (the run's result) to ``path``."""
        main = self.contexts[0]
        save_policy(path, main.model, self.model_cfg, self._meta(main), env_cfg=self.env_cfg)

    def _fraction_checkpoint(self) -> None:
        """Save the policy when the run passes one of ``checkpoint_fracs``."""
        for frac in self.cfg.checkpoint_fracs:  # fractions of the planned budget
            if self.it == max(1, round(float(frac) * self.base_iters)):
                self._save_policy(self.run_dir / "ckpt" / f"iter_{self.it:05d}.pt")

    def _write_events(self, events: list[dict[str, Any]]) -> None:
        """Append ``events`` to events.jsonl, stamped with the iteration."""
        if not events:
            return
        with (self.run_dir / "events.jsonl").open("a") as f:
            for e in events:
                record: dict[str, Any] = {"it": self.it}  # the iteration first, then the event
                record.update(e)
                f.write(json.dumps(record) + "\n")

    def _save_state(self) -> None:
        """Write the pool and everything needed to resume (weights, optimizers, RNG states)."""
        self.pool.save(self.run_dir / "pool")
        learners = {}  # per learner: weights, optimizer state, agent-steps so far
        for c in self.contexts:
            learners[c.name] = {"model": c.model.state_dict(), "updater": c.updater.state_dict(),
                                "env_steps": c.env_steps}
        payload: dict[str, Any] = {
            "it": self.it,
            "episodes_total": self.episodes_total,
            "shaping_weight": self.arena.shaping_weight,
            "contexts": learners,
            "rng": self.rng.bit_generator.state,
            "league": self.league.state_dict() if self.league is not None else None,
            "omni_p": self.omni.sgs.p.clone() if self.omni is not None else None,
            "total_iters": self.total_iters,
        }
        save_trainer_state(self.run_dir / "trainer_state.pt", payload)

    def _load_state(self, state: dict[str, Any]) -> None:
        """Restore a state written by ``_save_state``."""
        self.it = int(state["it"])
        self.total_iters = max(self.total_iters, int(state.get("total_iters", 0)))
        for ctx in self.contexts:
            ctx.updater.total_iters = self.total_iters
        self.episodes_total = float(state["episodes_total"])
        self.arena.shaping_weight = float(state["shaping_weight"])
        for ctx in self.contexts:
            saved = state["contexts"][ctx.name]
            ctx.model.load_state_dict(saved["model"])
            ctx.updater.load_state_dict(saved["updater"])
            ctx.env_steps = int(saved["env_steps"])
        self.rng.bit_generator.state = state["rng"]
        if self.league is not None and state.get("league") is not None:
            self.league.load_state_dict(state["league"])
        if self.omni is not None and state.get("omni_p") is not None:
            self.omni.sgs.p = state["omni_p"].clone()
        logger.info("resumed at iteration %d", self.it)
