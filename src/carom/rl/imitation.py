"""Imitation of an LLM-written program ("Dodger"): behaviour cloning with DAgger.

The student is a recurrent policy network like the RL tanks; the teacher is a
``CodeController`` that labels every state the student sees. Round 0 lets the teacher drive
(plain behaviour cloning); in later rounds the student drives a growing share of the arenas and
the datasets are aggregated (DAgger, Ross, Gordon & Bagnell, AISTATS 2011), which fixes the
compounding errors of pure cloning. The loss is the Brier score (MSE between the student's
per-head action probabilities and the teacher's one-hot action) or cross-entropy.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from carom.agents.codegen.controller import CodeController
from carom.agents.scripted import make_bot
from carom.env.arena import TankArena
from carom.env.config import EnvConfig
from carom.eval.controllers import ScriptedController
from carom.models import PolicyNet
from carom.models.distributions import action_splits

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImitationConfig:
    """Data collection and training settings."""

    loss: str = "mse"  # "mse" (Brier score on action probabilities) or "ce"
    rounds: int = 4  # DAgger rounds; round 0 is plain behaviour cloning
    beta_decay: float = 0.5  # share of arenas the teacher drives in round i: decay ** i
    envs: int = 128  # parallel arenas
    steps: int = 512  # control steps per round (a multiple of ``chunk``)
    chunk: int = 32  # truncated-BPTT length
    epochs: int = 4  # passes over the aggregated data per round
    batch_chunks: int = 64  # sequences per minibatch
    lr: float = 1e-3  # Adam learning rate
    opponents: tuple[str, ...] = ("random", "chaser", "sniper", "kiter")  # side-1 scripted bots


@dataclass
class Demos:
    """Side-0 sequences ``[T, N, ...]`` labelled with the teacher's actions."""

    obs: torch.Tensor  # [T, N, D]
    starts: torch.Tensor  # [T, N] True where a step opens an episode
    labels: torch.Tensor  # [T, N, 4] the teacher's action
    teacher_share: float  # share of the recorded steps that the teacher drove

    def __add__(self, other: "Demos") -> "Demos":
        """DAgger aggregation: concatenate two datasets along the arena axis."""
        n, m = self.obs.shape[1], other.obs.shape[1]
        share = (self.teacher_share * n + other.teacher_share * m) / (n + m)
        return Demos(torch.cat([self.obs, other.obs], 1), torch.cat([self.starts, other.starts], 1),
                     torch.cat([self.labels, other.labels], 1), share)


def bc_loss(logits: torch.Tensor, labels: torch.Tensor, kind: str) -> torch.Tensor:
    """Behaviour-cloning loss, summed over the four action heads.

    Args:
        logits: Student logits ``[..., sum(splits)]`` (drive, turn, turret, fire heads).
        labels: Teacher actions ``[..., 4]``, one option index per head.
        kind: "ce" for cross-entropy, otherwise the Brier score.

    Returns:
        Scalar loss: the sum over heads of the per-head mean.
    """
    splits = action_splits(logits.shape[-1] - 9)  # three 3-way movement heads, then fire
    total = logits.new_zeros(())
    for i, part in enumerate(torch.split(logits.float(), list(splits), dim=-1)):
        head_size, target = splits[i], labels[..., i].reshape(-1)
        flat = part.reshape(-1, head_size)
        if kind == "ce":
            total = total + F.cross_entropy(flat, target)
        else:
            # Brier score: sum over options of (p(option) - onehot(option))^2
            onehot = F.one_hot(target, head_size).float()
            total = total + ((flat.softmax(-1) - onehot) ** 2).sum(-1).mean()
    return total


@torch.no_grad()
def collect(code: str, student: PolicyNet | None, beta: float, cfg: EnvConfig,
            maps: torch.Tensor, ic: ImitationConfig, seed: int) -> Demos:
    """Play ``ic.steps`` steps in ``ic.envs`` arenas and record side 0 with teacher labels.

    Args:
        code: Source of the teacher program.
        student: The student network, or None (the teacher drives everywhere).
        beta: Share of episodes in which the teacher drives side 0; the student drives the rest.
        cfg: Arena rules.
        maps: Map bank.
        ic: Collection settings (arenas, steps, the scripted bots on side 1).
        seed: Seed of the arenas and of the bot and driver draws.

    Returns:
        Demos with ``ic.steps`` steps of ``ic.envs`` arenas.
    """
    n, gen = ic.envs, torch.Generator().manual_seed(seed)
    arena = TankArena(cfg, maps, n, "cpu", seed=seed)
    obs, priv = arena.reset()
    teacher = CodeController(code, "teacher", n)
    bots = []
    for k, name in enumerate(ic.opponents):
        bots.append(ScriptedController(make_bot(name, cfg, n, "cpu", seed=k), name))
    state = student.initial_state(n, "cpu") if student is not None else torch.zeros(n, 0)
    starts = torch.ones(n, dtype=torch.bool)
    bot_id = torch.randint(len(bots), (n,), generator=gen)  # each episode meets one bot
    lead = torch.rand(n, generator=gen) < beta  # who drives side 0, fixed per episode
    rec_obs, rec_starts, rec_labels, teacher_steps = [], [], [], 0
    try:
        for _ in range(ic.steps):
            # 1. new episodes draw their bot and their driver (the teacher with probability beta)
            bot_id = torch.where(starts, torch.randint(len(bots), (n,), generator=gen), bot_id)
            lead = torch.where(starts, torch.rand(n, generator=gen) < beta, lead)
            # 2. the teacher labels every state, whoever drives
            label = teacher.act(arena, 0, obs[:, 0], priv[:, 0], starts).long()
            action = label
            # 3. the student drives the episodes the teacher does not lead
            if student is not None:
                a, _, _, state = student.act(obs[:, 0], priv[:, 0], state, starts)
                action = torch.where(lead.unsqueeze(1), label, a)
                teacher_steps += int(lead.sum())
            else:
                teacher_steps += n
            # 4. every bot acts on side 1; each arena takes its own bot's action
            bot_actions = []
            for b in bots:
                bot_actions.append(b.act(arena, 1, obs[:, 1], priv[:, 1], starts))
            other = torch.stack(bot_actions)
            res = arena.step(torch.stack([action, other[bot_id, torch.arange(n)]], dim=1))
            # 5. record side 0's step with the teacher's label
            rec_obs.append(obs[:, 0].clone())
            rec_starts.append(starts.clone())
            rec_labels.append(label)
            obs, priv, starts = res.obs, res.priv, res.done.clone()
            for b in bots:
                b.reset(starts)
    finally:
        teacher.close()
    return Demos(torch.stack(rec_obs), torch.stack(rec_starts), torch.stack(rec_labels),
                 teacher_steps / (n * ic.steps))


def _chunk_states(model: PolicyNet, data: Demos, chunk: int) -> torch.Tensor:
    """Recurrent state at every chunk start ``[C, N, S]`` under the current weights."""
    num_steps, n = data.starts.shape
    zeros = torch.zeros(chunk, n, model.layout.priv_dim)  # critic input, unused by cloning
    state = model.initial_state(n, "cpu")
    states = []
    with torch.no_grad():
        for c in range(num_steps // chunk):
            states.append(state)
            window = slice(c * chunk, (c + 1) * chunk)
            state = model(data.obs[window], zeros, state, data.starts[window]).state
    return torch.stack(states)


def train_student(model: PolicyNet, data: Demos, ic: ImitationConfig) -> dict[str, float]:
    """Truncated-BPTT behaviour cloning on all ``(chunk, arena)`` sequences.

    Returns:
        ``{"loss": the loss of the last minibatch}``.
    """
    opt = torch.optim.Adam(model.parameters(), lr=ic.lr)
    num_steps, n = data.starts.shape
    n_chunks = num_steps // ic.chunk
    last_loss = 0.0
    for _ in range(ic.epochs):
        # 1. the state at every chunk start, under the current weights
        states = _chunk_states(model, data, ic.chunk)
        # 2. shuffle all (chunk, arena) sequences
        order = torch.randperm(n_chunks * n)
        for i in range(0, len(order), ic.batch_chunks):
            # 3. a minibatch of sequences: time indices [L, B] and arena indices [B]
            pick = order[i:i + ic.batch_chunks]
            chunk_id, env_id = pick // n, pick % n
            rows = chunk_id.unsqueeze(0) * ic.chunk + torch.arange(ic.chunk).unsqueeze(1)
            obs, starts = data.obs[rows, env_id], data.starts[rows, env_id]
            # 4. replay each sequence from its stored start state; one clipped Adam step
            out = model(obs, torch.zeros(ic.chunk, len(pick), model.layout.priv_dim),
                        states[chunk_id, env_id], starts)
            loss = bc_loss(out.logits, data.labels[rows, env_id], ic.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.detach())
    return {"loss": last_loss}


@torch.no_grad()
def agreement(model: PolicyNet, data: Demos, chunk: int) -> float:
    """Share of steps where the student's most likely action equals the teacher's."""
    states = _chunk_states(model, data, chunk)
    num_steps, n = data.starts.shape
    hits = 0
    zeros = torch.zeros(chunk, n, model.layout.priv_dim)
    for c in range(num_steps // chunk):
        window = slice(c * chunk, (c + 1) * chunk)
        logits = model(data.obs[window], zeros, states[c], data.starts[window]).logits
        # all four heads' most likely options must match the label
        splits = action_splits(logits.shape[-1] - 9)
        head_modes = []
        for head in torch.split(logits, list(splits), -1):
            head_modes.append(head.argmax(-1))
        mode = torch.stack(head_modes, -1)
        hits += int((mode == data.labels[window]).all(-1).sum())
    return hits / (num_steps * n)
