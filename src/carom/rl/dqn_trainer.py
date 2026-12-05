"""DQNTrainer: the off-policy learner of the learner and start-state study.

It shares everything except the learning rule with ``SelfPlayTrainer``: the arena, the
fixed opponent pool, the CSRL reset hook, monitoring, metrics, checkpoints and resume.
Experience goes into a replay ring, and the Q-network learns *during* collection
(``grad_steps`` minibatch updates per arena step), with epsilon-greedy exploration.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import DictConfig

from carom.env.arena import StepResult
from carom.models import PolicyNet
from carom.models.q_stack import N_JOINT, QStack, decode_joint
from carom.rl.dqn import DQNConfig, DQNLearner, epsilon_ladder
from carom.rl.replay import FrameReplay
from carom.rl.rollout import Carry, LearnerContext, tally_episodes
from carom.rl.samplers import OpponentSampler
from carom.rl.trainer import SelfPlayTrainer, as_dict


class DQNTrainer(SelfPlayTrainer):
    """One off-policy run of the learner study (``carom-train algo=dqn model=q_stack
    selfplay=pool``)."""

    def __init__(self, cfg: DictConfig, run_dir: Path) -> None:
        if cfg.selfplay.name not in ("pool", "fixed"):
            raise ValueError("DQN trains against fixed opponents (selfplay=pool or fixed)")
        self.dqn_cfg = DQNConfig(**as_dict(cfg.dqn))
        super().__init__(cfg, run_dir)
        main = self.contexts[0]
        self.envs = main.manager.learner_rows() // 2  # the learner always drives side 0
        self.replay = FrameReplay(self.dqn_cfg.replay_steps, len(self.envs), self.layout.dim,
                                  cast(QStack, main.model).k, self.dqn_cfg.n_step,
                                  self.dqn_cfg.gamma, self.device)
        self.eps = epsilon_ladder(len(self.envs), self.dqn_cfg.eps_base,
                                  self.dqn_cfg.eps_alpha, self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(int(cfg.seed) + 7)

    def _iter_len(self) -> int:
        """Arena steps per logging iteration."""
        return self.dqn_cfg.iter_steps

    def make_context(
        self, name: str, env_ids: torch.Tensor, sampler: OpponentSampler,
        live_models: dict[str, PolicyNet] | None = None,
    ) -> LearnerContext:
        """Like ``SelfPlayTrainer.make_context``, with a ``DQNLearner`` instead of PPO."""
        model = self.new_model()
        if not isinstance(model, QStack):
            raise ValueError("algo=dqn needs model=q_stack")
        amp = self.amp and self.dqn_cfg.bf16
        return self._context(name, model, DQNLearner(model, self.dqn_cfg, amp), env_ids, sampler,
                             live_models)

    def _explore(self, greedy: torch.Tensor, warm: bool) -> torch.Tensor:
        """Epsilon-greedy: each arena replaces its greedy joint action with a uniform random
        one with its own epsilon (always during the warm-up)."""
        eps = torch.ones_like(self.eps) if warm else self.eps
        coin = torch.rand(len(greedy), generator=self.gen, device=self.device) < eps
        rand = torch.randint(0, N_JOINT, (len(greedy),), generator=self.gen, device=self.device)
        return torch.where(coin, rand, greedy)

    def collect(self, on_step: Callable[[StepResult], None] | None = None) -> dict[str, float]:
        """``iter_steps`` arena steps of epsilon-greedy play, learning after every step."""
        ctx, cfg, dev = self.contexts[0], self.dqn_cfg, self.device
        model, learner = cast(QStack, ctx.model), cast(DQNLearner, ctx.updater)
        n, dim = self.arena.num_envs, self.layout.dim
        rows, opp = ctx.manager.learner_rows(), ctx.manager.opponent_rows()
        obs = self.carry.obs.reshape(2 * n, dim)
        priv = self.carry.priv.reshape(2 * n, self.layout.priv_dim)
        starts = self.carry.starts
        tallies: dict[str, float] = defaultdict(float)
        autocast = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp)
        step: StepResult | None = None
        for _ in range(cfg.iter_steps):
            # 1. Q-values of the learner's rows, then epsilon-greedy joint actions
            o, st = obs[rows], starts[rows]
            with torch.no_grad(), autocast:
                q, new_state = model.q_values(o.unsqueeze(0), ctx.state[rows], st.unsqueeze(0))
            ctx.state[rows] = new_state.float()
            warm = not self.replay.ready(cfg.learning_starts)
            joint = self._explore(q[0].float().argmax(dim=-1), warm)
            actions = torch.zeros(2 * n, 4, dtype=torch.long, device=dev)
            actions[rows] = decode_joint(joint)
            # 2. the fixed opponents act, and every arena steps
            if len(opp):
                with autocast:
                    actions[opp] = ctx.manager.opponent_actions(obs[opp], priv[opp], starts[opp],
                                                                arena=self.arena)
            step = self.arena.step(actions.view(n, 2, 4))
            if on_step is not None:
                on_step(step)
            # 3. store the transition and tally finished episodes
            self.replay.add(o, st, joint, step.reward[self.envs, 0], step.done[self.envs])
            if bool(step.done.any()):
                tally_episodes(tallies, ctx, step)
            obs = step.obs.reshape(2 * n, dim)
            priv = step.priv.reshape(2 * n, self.layout.priv_dim)
            starts = step.done.repeat_interleave(2)
            # 4. learn during collection: grad_steps replay minibatches per arena step
            if not warm:
                for _ in range(cfg.grad_steps):
                    learner.learn(self.replay.sample(cfg.batch_size, self.gen))
        assert step is not None
        ctx.env_steps += cfg.iter_steps * len(rows)
        self.carry = Carry(step.obs, step.priv, starts)
        return dict(tallies)

    def _learn(self) -> dict[str, float]:
        """Learning already happened during collection; report its statistics."""
        ctx = self.contexts[0]
        learner = cast(DQNLearner, ctx.updater)
        stats = learner.drain_stats()
        stats.setdefault("grad_steps", float(learner.grad_steps))
        out = {}
        for key, value in stats.items():
            out[f"{ctx.name}/{key}"] = value
        return out

    def _rotate(self) -> None:
        """Re-draw some opponent groups; arenas whose opponent changed restart, which also
        ends their episode in the replay ring."""
        mask = self.contexts[0].manager.rotate(int(self.cfg.opponents.rotate_per_iter))
        if bool(mask.any()):
            self.replay.mark_done(mask[self.envs])  # no n-step return across the cut
            obs, priv = self.arena.force_reset(mask)
            self.carry = Carry(obs, priv, self.carry.starts | mask.repeat_interleave(2))

    def _meta(self, ctx: LearnerContext) -> dict[str, Any]:
        """Checkpoint metadata, marked ``algo: dqn``."""
        meta = super()._meta(ctx)
        meta["algo"] = "dqn"  # replaces "ppo"
        return meta
