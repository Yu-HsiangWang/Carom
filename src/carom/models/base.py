"""Policy network interface shared by every architecture in ``carom.models``.

A policy is an actor-critic: the actor head gives logits for the 4 action heads and the critic
head estimates the value V(s). ``RecurrentPolicy`` adds a GRU memory on top of a per-step
encoder that each architecture defines.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn

from carom.env.obs import ObsLayout
from carom.models.distributions import FactorizedCategorical


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters (built through the registry)."""

    name: str = "entity_gru"  # registry name of the architecture
    hidden: int = 256  # H: GRU / MLP hidden size
    d_token: int = 128  # d: EntityGRU token width
    n_layers: int = 1  # self-attention layers
    n_heads: int = 4  # attention heads
    ff_mult: int = 2  # attention feed-forward width = ff_mult * d
    asymmetric_critic: bool = True  # the critic also sees privileged state
    frame_stack: int = 4  # k: observations stacked by mlp_stack and q_stack


@dataclass
class PolicyOutput:
    """What a policy returns for a sequence of T steps in B parallel games."""

    logits: torch.Tensor  # action logits of all heads, [T, B, 11] under classic rules
    value: torch.Tensor  # critic value V(s), [T, B]
    state: torch.Tensor  # state after the last step, [B, S]
    features: torch.Tensor  # core output [T, B, H], also used for probes and the SAE


def init_linear(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    """Orthogonal weights scaled by ``gain``, zero bias."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(sizes: list[int], layer_norm: bool = True) -> nn.Sequential:
    """Linear (+LayerNorm) + ReLU blocks; ``sizes=[D, H, H]`` gives two blocks D -> H -> H."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        in_dim = sizes[i]
        out_dim = sizes[i + 1]
        layers.append(init_linear(nn.Linear(in_dim, out_dim)))
        if layer_norm:
            layers.append(nn.LayerNorm(out_dim))
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class PolicyNet(nn.Module, ABC):
    """Actor-critic with a recurrent (or frame-stack) state.

    ``starts[t, b]`` marks the first step of an episode: the state is reset to the
    initial state *before* step ``t`` is processed.
    """

    state_dim: int  # S: size of the state carried between calls
    feature_dim: int  # H: size of the core output the heads read

    def __init__(self, cfg: ModelConfig, layout: ObsLayout) -> None:
        super().__init__()
        self.cfg = cfg
        self.layout = layout
        self.splits: tuple[int, ...] = layout.action_splits  # options per action head

    def _make_heads(self, feature_dim: int) -> None:
        """Build the actor and critic heads on top of ``feature_dim`` core features."""
        self.feature_dim = feature_dim
        # actor: features [H] -> logits of all action heads [sum(splits)]
        self.actor = init_linear(nn.Linear(feature_dim, sum(self.splits)), gain=0.01)
        # critic: features (+ privileged state P) -> hidden layer [H] -> V(s) [1]
        critic_in = feature_dim + (self.layout.priv_dim if self.cfg.asymmetric_critic else 0)
        self.critic = nn.Sequential(mlp([critic_in, self.cfg.hidden], layer_norm=False),
                                    init_linear(nn.Linear(self.cfg.hidden, 1), gain=1.0))

    def heads(self, features: torch.Tensor, priv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Policy logits ``[..., sum(splits)]`` and value ``[...]`` from core features.

        Args:
            features: Core output, shape [..., H].
            priv: Privileged state only the critic sees, shape [..., P].
        """
        critic_in = torch.cat([features, priv], -1) if self.cfg.asymmetric_critic else features
        return self.actor(features), self.critic(critic_in).squeeze(-1)

    def initial_state(self, batch: int, device: torch.device | str) -> torch.Tensor:
        """Zero state ``[batch, state_dim]``."""
        return torch.zeros(batch, self.state_dim, device=device)

    @abstractmethod
    def forward(
        self, obs: torch.Tensor, priv: torch.Tensor, state: torch.Tensor, starts: torch.Tensor
    ) -> PolicyOutput:
        """Process a sequence.

        Args:
            obs: Observations, shape [T, B, D].
            priv: Privileged critic inputs, shape [T, B, P].
            state: State carried over from the previous call, shape [B, S].
            starts: True where step t is the first step of an episode, shape [T, B].
        """

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        priv: torch.Tensor,
        state: torch.Tensor,
        starts: torch.Tensor,
        deterministic: bool = False,
        probs_out: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Choose actions for one step of B games (the inputs of ``forward`` without T).

        Args:
            deterministic: Take each head's most likely action instead of sampling.
            probs_out: A list that receives each head's probabilities ``[B, options]``.

        Returns:
            actions [B, 4], their log-probability logp [B], value [B], new state [B, S].
        """
        # Run the sequence model on a sequence of length T = 1.
        out = self.forward(obs.unsqueeze(0), priv.unsqueeze(0), state, starts.unsqueeze(0))
        dist = FactorizedCategorical(out.logits[0])
        if probs_out is not None:
            for head_logp in dist.logp:
                probs_out.append(head_logp.exp())
        actions = dist.mode() if deterministic else dist.sample()
        return actions, dist.log_prob(actions), out.value[0], out.state


class RecurrentPolicy(PolicyNet):
    """Per-step encoder followed by a GRU cell; subclasses implement ``encode``."""

    def _make_core(self, embed_dim: int) -> None:
        """Build the GRU memory (embedding [E] -> hidden state [H]) and the heads."""
        self.state_dim = self.cfg.hidden
        self.gru = nn.GRUCell(embed_dim, self.cfg.hidden)  # input [E] + memory [H] -> memory [H]
        # orthogonal weights, zero biases
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            else:
                nn.init.zeros_(param)
        self._make_heads(self.cfg.hidden)

    @abstractmethod
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Embed observations ``[..., D] -> [..., E]`` (no recurrence)."""

    def forward(
        self, obs: torch.Tensor, priv: torch.Tensor, state: torch.Tensor, starts: torch.Tensor
    ) -> PolicyOutput:
        """Encode every step, run the GRU through time, then apply the heads."""
        num_steps = obs.shape[0]
        embeddings = self.encode(obs)  # all steps at once: the encoder has no memory
        h = state
        hidden_states = []
        for t in range(num_steps):
            # 1. games whose episode starts at step t forget their memory
            h = torch.where(starts[t].unsqueeze(-1), torch.zeros_like(h), h)
            # 2. GRU update: h_t = GRU(embedding_t, h_{t-1})
            h = self.gru(embeddings[t], h)
            hidden_states.append(h)
        features = torch.stack(hidden_states)  # [T, B, H]
        logits, value = self.heads(features, priv)
        return PolicyOutput(logits, value, h, features)
