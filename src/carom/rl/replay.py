"""GPU replay ring for DQN.

One slot per (time step, arena) holds the single frame ``o_t``, the episode-start flag,
the joint action, the reward and the done flag. Frame stacks and n-step returns are
rebuilt at sample time, which needs ``frame_stack``-times less memory than storing stacks.
Time indices passed to ``stack_at``/``nstep`` are absolute step counts (0 = first ``add``).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch


class FrameReplay:
    """Ring of ``steps`` time slots for ``n_envs`` arenas (capacity ``steps * n_envs``)."""

    def __init__(self, steps: int, n_envs: int, obs_dim: int, k: int, n_step: int,
                 gamma: float, device: str | torch.device) -> None:
        self.size, self.n, self.dim, self.k = steps, n_envs, obs_dim, k
        self.n_step, self.gamma = n_step, gamma
        self.device = torch.device(device)
        dev = self.device
        self.obs = torch.zeros(steps, n_envs, obs_dim, dtype=torch.float16, device=dev)
        self.starts = torch.zeros(steps, n_envs, dtype=torch.bool, device=dev)
        self.action = torch.zeros(steps, n_envs, dtype=torch.long, device=dev)
        self.reward = torch.zeros(steps, n_envs, device=dev)
        self.done = torch.zeros(steps, n_envs, dtype=torch.bool, device=dev)
        self.total = 0  # steps ever added
        self.count = 0  # steps currently held

    def add(self, obs: torch.Tensor, starts: torch.Tensor, action: torch.Tensor,
            reward: torch.Tensor, done: torch.Tensor) -> None:
        """Store step ``t``: the frame acted on, whether it opened an episode, the joint
        action, and the reward and done flag that followed."""
        s = self.total % self.size
        self.obs[s] = obs.to(torch.float16)
        self.starts[s] = starts
        self.action[s] = action
        self.reward[s] = reward.float()
        self.done[s] = done
        self.total += 1
        self.count = min(self.size, self.count + 1)

    def mark_done(self, mask: torch.Tensor) -> None:
        """End episodes cut short by a forced reset after the latest stored step."""
        if self.total:
            self.done[(self.total - 1) % self.size] |= mask

    def ready(self, min_steps: int) -> bool:
        """At least ``min_steps`` stored and one full (stack, n-step) window available."""
        return self.count >= max(min_steps, self.k + self.n_step)

    def stack_at(self, t: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        """Frame stacks ``[B, k*D]`` exactly as the Q-network saw them at time ``t``."""
        frames, valid = [], torch.ones_like(t, dtype=torch.bool)
        for j in range(self.k):
            # frame t - j counts only if no episode started after it; older frames are zeros
            if j:
                valid = valid & ~self.starts[(t - j + 1) % self.size, env]
            f = self.obs[(t - j) % self.size, env].float()
            frames.append(torch.where(valid.unsqueeze(-1), f, torch.zeros_like(f)))
        return torch.cat(frames, dim=-1)

    def nstep(self, t: torch.Tensor, env: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Truncated n-step return and bootstrap discount (0 if the episode ended)."""
        ret = torch.zeros(len(t), device=self.device)
        alive = torch.ones(len(t), device=self.device)
        # R = sum_i gamma^i * r_{t+i}, summed until the first episode end
        for i in range(self.n_step):
            s = (t + i) % self.size
            ret = ret + alive * (self.gamma ** i) * self.reward[s, env]
            alive = alive * (~self.done[s, env]).float()
        return ret, alive * self.gamma ** self.n_step

    def sample(self, batch: int, gen: torch.Generator | None) -> tuple[torch.Tensor, ...]:
        """Uniform minibatch ``(x, a, ret, disc, x_next)`` over complete windows."""
        # t needs k - 1 older frames and n_step later steps inside the ring
        lo = self.total - self.count + self.k - 1
        hi = self.total - 1 - self.n_step
        t = torch.randint(lo, hi + 1, (batch,), generator=gen, device=self.device)
        env = torch.randint(0, self.n, (batch,), generator=gen, device=self.device)
        ret, disc = self.nstep(t, env)
        return (self.stack_at(t, env), self.action[t % self.size, env], ret, disc,
                self.stack_at(t + self.n_step, env))
