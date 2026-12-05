"""Rollout storage for recurrent PPO.

The buffer holds ``T`` steps for ``B`` agent rows and keeps the recurrent state at the start
of every ``chunk_len``-step chunk. Minibatches are shuffled whole chunks, so the update can
re-run the recurrent network from a known state (truncated backpropagation through time).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Iterator
from dataclasses import dataclass

import torch


@dataclass
class Batch:
    """A minibatch of ``M`` sequences of length ``L`` (time-major).

    D and Q are the observation and privileged-critic feature sizes, S the recurrent state size.
    """

    obs: torch.Tensor  # [L, M, D]
    priv: torch.Tensor  # [L, M, Q]
    actions: torch.Tensor  # [L, M, 4]
    logp: torch.Tensor  # [L, M] log-probability of the action under the rollout policy
    values: torch.Tensor  # [L, M]
    advantages: torch.Tensor  # [L, M]
    returns: torch.Tensor  # [L, M]
    starts: torch.Tensor  # [L, M] True where a step opens an episode
    init_state: torch.Tensor  # [M, S] state before the chunk's first step
    seq_ids: torch.Tensor  # [M] chunk * B + row


class RolloutBuffer:
    """Fixed-size ``[T, B]`` buffer; the recurrent state is stored at chunk starts."""

    def __init__(
        self,
        T: int,
        B: int,
        obs_dim: int,
        priv_dim: int,
        state_dim: int,
        chunk_len: int,
        device: torch.device | str,
    ) -> None:
        """Allocate zeroed storage for ``T`` steps of ``B`` agent rows.

        Args:
            T: Rollout length in steps (a multiple of ``chunk_len``).
            B: Number of agent rows (tanks the learner drives).
            obs_dim, priv_dim, state_dim: Observation, privileged-critic feature and recurrent
                state sizes.
            chunk_len: Length of the training sequences.
            device: Device of every tensor.
        """
        if T % chunk_len:
            raise ValueError(f"rollout length {T} must be a multiple of chunk_len {chunk_len}")
        self.T, self.B, self.chunk = T, B, chunk_len
        dev = torch.device(device)
        self.obs = torch.zeros(T, B, obs_dim, device=dev)
        self.priv = torch.zeros(T, B, priv_dim, device=dev)
        self.actions = torch.zeros(T, B, 4, dtype=torch.long, device=dev)
        self.logp = torch.zeros(T, B, device=dev)
        self.values = torch.zeros(T, B, device=dev)
        self.rewards = torch.zeros(T, B, device=dev)
        self.dones = torch.zeros(T, B, device=dev)
        self.starts = torch.zeros(T, B, dtype=torch.bool, device=dev)
        self.chunk_states = torch.zeros(T // chunk_len, B, state_dim, device=dev)
        self.advantages = torch.zeros(T, B, device=dev)
        self.returns = torch.zeros(T, B, device=dev)

    def store(
        self,
        t: int,
        obs: torch.Tensor,
        priv: torch.Tensor,
        actions: torch.Tensor,
        logp: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        starts: torch.Tensor,
        state_before: torch.Tensor | None,
    ) -> None:
        """Write step ``t`` for every row.

        ``starts`` marks rows whose step opens an episode (the network resets its memory).
        ``state_before`` is the recurrent state before the step; it is required when ``t``
        starts a chunk and ignored otherwise.
        """
        if t % self.chunk == 0:
            if state_before is None:
                raise ValueError(f"state_before required at chunk start t={t}")
            self.chunk_states[t // self.chunk] = state_before
        self.obs[t], self.priv[t], self.actions[t] = obs, priv, actions
        self.logp[t], self.values[t], self.rewards[t] = logp, values, rewards
        self.dones[t], self.starts[t] = dones.float(), starts

    def _seq(self, x: torch.Tensor) -> torch.Tensor:
        """``[T, B, ...]`` -> ``[num_chunks * B, chunk_len, ...]``; sequence = chunk * B + row."""
        num_chunks = self.T // self.chunk
        return x.view(num_chunks, self.chunk, self.B, *x.shape[2:]).transpose(1, 2).reshape(
            num_chunks * self.B, self.chunk, *x.shape[2:]
        )

    def minibatches(self, num_minibatches: int, gen: torch.Generator) -> Iterator[Batch]:
        """Shuffle all (chunk, row) sequences and yield them as ``num_minibatches`` batches.

        Args:
            num_minibatches: Number of (nearly) equal minibatches per pass.
            gen: Generator for the shuffle (one ``randperm`` per call).

        Yields:
            Batch with time-major fields ``[chunk_len, M, ...]``.
        """
        num_seqs = (self.T // self.chunk) * self.B
        # 1. one random order over all sequences
        perm = torch.randperm(num_seqs, generator=gen).to(self.obs.device)
        # 2. every field as sequences [num_seqs, chunk_len, ...]
        fields = {}
        for name in ("obs", "priv", "actions", "logp", "values", "advantages", "returns",
                     "starts"):
            fields[name] = self._seq(getattr(self, name))
        states = self.chunk_states.reshape(num_seqs, -1)
        # 3. consecutive slices of the shuffled order, transposed back to time-major
        for ids in perm.chunk(num_minibatches):
            picked = {}
            for name, seqs in fields.items():
                picked[name] = seqs[ids].transpose(0, 1)
            yield Batch(**picked, init_state=states[ids], seq_ids=ids)
