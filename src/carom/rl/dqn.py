"""Deep Q-learning, written from scratch: Double DQN (van Hasselt et al. 2016) with a
dueling head, n-step returns, a Huber loss, a hard-copied target network (Mnih et al.
2015), and the Ape-X per-actor epsilon ladder (Horgan et al. 2018). The training loop that
feeds it is ``DQNTrainer`` (dqn_trainer.py); the Q-network is ``models/q_stack.py``."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import copy
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from carom.models.q_stack import QStack


@dataclass(frozen=True)
class DQNConfig:
    """Learner and exploration settings (the defaults of the learner and start-state study live
    in ``configs/train.yaml``)."""

    lr: float = 3.0e-4  # Adam learning rate
    gamma: float = 0.995  # discount factor
    n_step: int = 5  # steps summed into each return before bootstrapping
    batch_size: int = 4096  # transitions per gradient step
    grad_steps: int = 8  # gradient steps per arena step (replay ratio = steps*batch/arenas)
    replay_steps: int = 256  # ring length in arena steps (capacity = replay_steps * arenas)
    learning_starts: int = 32  # arena steps of uniform-random play before learning
    target_period: int = 2000  # gradient steps between target-network copies
    eps_base: float = 0.4  # epsilon ladder: eps_i = eps_base ** (1 + eps_alpha * i / (n - 1))
    eps_alpha: float = 7.0
    huber_delta: float = 1.0  # Huber loss: quadratic below this TD error, linear above
    max_grad_norm: float = 10.0  # clip the global gradient norm to this value
    iter_steps: int = 64  # arena steps per logging iteration
    bf16: bool = True  # bfloat16 autocast (CUDA only)


def epsilon_ladder(n: int, base: float, alpha: float,
                   device: str | torch.device) -> torch.Tensor:
    """Ape-X exploration rates per arena: ``eps_i = base ** (1 + alpha * i / (n - 1))``.

    Arena 0 explores the most (``base``), arena n - 1 the least (``base ** (1 + alpha)``).
    """
    i = torch.arange(n, device=device, dtype=torch.float32)
    return base ** (1.0 + alpha * i / max(1, n - 1))


class DQNLearner:
    """Online and target Q-networks with their optimizer."""

    def __init__(self, model: QStack, cfg: DQNConfig, amp: bool) -> None:
        self.online = model
        self.cfg = cfg
        self.amp = amp
        # The target network is a frozen copy, refreshed every target_period gradient steps.
        self.target = copy.deepcopy(model).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        self.grad_steps = 0
        self._sums: dict[str, float] = defaultdict(float)  # statistics since drain_stats
        self._count = 0

    def learn(self, batch: tuple[torch.Tensor, ...]) -> dict[str, float]:
        """One gradient step on a replay minibatch.

        Args:
            batch: ``(x, a, ret, disc, x_next)`` from ``FrameReplay.sample``: frame stacks at
                time t, joint actions, n-step returns, bootstrap discounts (gamma^n, or 0 when
                the episode ended within n steps), and frame stacks at time t + n.

        Returns:
            Statistics of this step: loss, q_mean, td_abs, grad_norm.
        """
        x, a, ret, disc, x_next = batch
        # 1. Q-values [B, 54]: online net at s_t; online and target nets at s_{t+n} (no grad)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.amp):
            q_all = self.online.q_from_frames(x.float())[0]
            with torch.no_grad():
                q_next = self.online.q_from_frames(x_next.float())[0]
                q_targ = self.target.q_from_frames(x_next.float())[0]
        q = q_all.float().gather(1, a.unsqueeze(1)).squeeze(1)  # Q(s_t, a_t)
        # 2. Double DQN target y = ret + disc * Q_target(s', argmax_a Q_online(s', a)):
        #    the online net picks the next action and the target net evaluates it
        best = q_next.float().argmax(dim=-1, keepdim=True)
        y = ret + disc * q_targ.float().gather(1, best).squeeze(1)
        # 3. Huber loss on the TD error, then one clipped Adam step
        loss = F.smooth_l1_loss(q, y, beta=self.cfg.huber_delta)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.max_grad_norm)
        self.opt.step()
        self.grad_steps += 1
        # 4. hard copy of the online weights into the target net
        if self.grad_steps % self.cfg.target_period == 0:
            self.target.load_state_dict(self.online.state_dict())
        q = q.detach()
        stats = {"loss": float(loss.detach()), "q_mean": float(q.mean()),
                 "td_abs": float((q - y).abs().mean()), "grad_norm": float(norm)}
        for key, val in stats.items():
            self._sums[key] += val
        self._count += 1
        return stats

    def drain_stats(self) -> dict[str, float]:
        """Mean statistics since the last call (empty if no step happened)."""
        if not self._count:
            return {}
        out = {}
        for key, total in self._sums.items():
            out[key] = total / self._count
        out["grad_steps"] = float(self.grad_steps)
        self._sums.clear()
        self._count = 0
        return out

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to resume learning."""
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "opt": self.opt.state_dict(), "grad_steps": self.grad_steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore from ``state_dict``."""
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.opt.load_state_dict(state["opt"])
        self.grad_steps = int(state["grad_steps"])
