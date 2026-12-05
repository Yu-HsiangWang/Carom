"""Proximal Policy Optimization (PPO, Schulman et al., 2017) for recurrent policies.

``ppo_loss`` is the clipped-surrogate objective; ``PPOUpdater`` owns the Adam optimizer and,
after every rollout, runs a few epochs of minibatch updates over the rollout buffer.
Hyperparameters: design doc section 8.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections import defaultdict
from dataclasses import dataclass, replace

import torch

from carom.models.base import PolicyNet, PolicyOutput
from carom.models.distributions import FactorizedCategorical
from carom.rl.buffer import Batch, RolloutBuffer
from carom.rl.schedule import linear_anneal, lr_at


@dataclass(frozen=True)
class PPOConfig:
    """PPO hyperparameters (design doc section 8)."""

    lr: float = 3e-4  # peak learning rate, reached after the warmup
    lr_final_frac: float = 0.1  # cosine decay ends at lr * lr_final_frac
    warmup_iters: int = 10  # iterations of linear learning-rate warmup
    epochs: int = 2  # passes over each rollout (fewer if the KL early stop fires)
    num_minibatches: int = 16  # minibatches per epoch
    chunk_len: int = 32  # sequence length for truncated backpropagation through time
    rollout_len: int = 64  # environment steps per rollout
    clip: float = 0.2  # clip range epsilon of the probability ratio
    vf_coef: float = 0.5  # weight of the value loss
    ent_coef: float = 0.003  # weight of the entropy bonus at the start of training ...
    ent_coef_final: float = 0.001  # ... annealed linearly to this value by the end
    max_grad_norm: float = 0.5  # clip the global gradient norm to this value
    target_kl: float = 0.02  # stop the epochs early when the mean KL exceeds 1.5x this
    gamma: float = 0.995  # discount factor
    gae_lambda: float = 0.95  # GAE lambda
    bf16: bool = True  # bfloat16 autocast (CUDA only)
    micro_batches: int = 4  # gradient accumulation: split each minibatch to save memory


def ppo_loss(
    out: PolicyOutput,
    batch: Batch,
    clip: float,
    vf_coef: float,
    ent_coef: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """PPO loss on a batch of sequences: clipped surrogate + value loss - entropy bonus.

    Args:
        out: Network output on ``batch`` (action logits and values, shape [L, M, ...]).
        batch: Sequences from the rollout buffer (actions, old log-probs, advantages, returns).
        clip: Clip range epsilon of the probability ratio.
        vf_coef: Weight of the value loss.
        ent_coef: Weight of the entropy bonus.

    Returns:
        loss, stats: the scalar loss to minimize, and float diagnostics (pg_loss, v_loss,
        entropy, approx_kl, clipfrac).
    """
    dist = FactorizedCategorical(out.logits)
    logp = dist.log_prob(batch.actions)
    # 1. probability ratio r = pi_new(a|s) / pi_old(a|s), computed in log space
    log_ratio = logp - batch.logp
    ratio = log_ratio.exp()
    adv = batch.advantages  # already normalized over the whole minibatch (PPOUpdater.backward)
    # 2. clipped surrogate (the policy loss): -mean(min(r * A, clip(r, 1 - eps, 1 + eps) * A)).
    #    Clipping removes the gain from moving the policy far from the one that collected data.
    pg_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    # 3. value loss: 0.5 * (V(s) - return)^2 regresses the critic onto the GAE targets
    v_loss = 0.5 * (out.value.float() - batch.returns).pow(2).mean()
    # 4. entropy bonus: subtracted from the loss, so a more random policy (exploration) is rewarded
    entropy = dist.entropy().mean()
    loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
    # Diagnostics: approximate KL(old || new) = mean((r - 1) - log r), share of clipped ratios.
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()
        clipfrac = ((ratio - 1).abs() > clip).float().mean()
    stats = {
        "pg_loss": float(pg_loss.detach()),
        "v_loss": float(v_loss.detach()),
        "entropy": float(entropy.detach()),
        "approx_kl": float(approx_kl),
        "clipfrac": float(clipfrac),
    }
    return loss, stats


class PPOUpdater:
    """Owns the optimizer and runs PPO epochs over a finalized rollout buffer."""

    def __init__(self, model: PolicyNet, cfg: PPOConfig, total_iters: int, seed: int = 0) -> None:
        self.model = model
        self.cfg = cfg
        self.total_iters = total_iters  # sets the learning-rate and entropy schedules
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
        # Shuffles the minibatches; checkpointed, so a resumed run draws the same batches.
        self.gen = torch.Generator().manual_seed(seed)

    def update(self, buf: RolloutBuffer, it: int) -> dict[str, float]:
        """Run up to ``cfg.epochs`` epochs of PPO updates on one rollout.

        Args:
            buf: Rollout buffer whose advantages and returns are already computed.
            it: Training iteration; sets the learning rate and the entropy coefficient.

        Returns:
            The loss diagnostics and gradient norm averaged over all minibatch updates, plus
            lr, ent_coef and epochs_run.
        """
        cfg = self.cfg
        # Schedules: linear warmup then cosine decay of the learning rate; linear entropy anneal.
        lr = lr_at(it, self.total_iters, cfg)
        for group in self.opt.param_groups:
            group["lr"] = lr
        ent_coef = linear_anneal(it, self.total_iters, cfg.ent_coef, cfg.ent_coef_final)
        use_amp = cfg.bf16 and buf.obs.device.type == "cuda"
        sums: dict[str, float] = defaultdict(float)
        num_updates = 0
        epochs_run = 0
        self.model.train()
        for _ in range(cfg.epochs):
            epoch_kl = []
            for batch in buf.minibatches(cfg.num_minibatches, self.gen):
                # 1. loss and gradient of this minibatch
                stats = self.backward(batch, ent_coef, use_amp)
                # 2. clip the global gradient norm, then take one Adam step
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                           cfg.max_grad_norm)
                self.opt.step()
                # 3. running sums for the logged means
                for key, value in stats.items():
                    sums[key] += value
                sums["grad_norm"] += float(grad_norm)
                num_updates += 1
                epoch_kl.append(stats["approx_kl"])
            epochs_run += 1
            # Early stop: the policy has already moved too far from the one that collected data.
            if sum(epoch_kl) / len(epoch_kl) > 1.5 * cfg.target_kl:
                break
        result = {}  # means over all minibatch updates
        for key, total in sums.items():
            result[key] = total / max(num_updates, 1)
        result.update(lr=lr, ent_coef=ent_coef, epochs_run=float(epochs_run))
        return result

    def backward(self, batch: Batch, ent_coef: float, use_amp: bool = False) -> dict[str, float]:
        """Zero the gradients, then accumulate the gradient of one minibatch.

        Gradient accumulation: the minibatch's sequences are split into ``cfg.micro_batches``
        slices that go through the network one at a time, so only one slice's activations are
        in memory at once. Each slice's loss is scaled by its share of the sequences, so the
        summed gradient equals the gradient of the whole minibatch. The advantages are
        normalized over the whole minibatch first, so the split does not change them either.

        Returns:
            The loss diagnostics of the whole minibatch (slice values weighted the same way).
        """
        cfg = self.cfg
        adv = batch.advantages
        batch = replace(batch, advantages=(adv - adv.mean()) / (adv.std() + 1e-8))
        self.opt.zero_grad(set_to_none=True)
        num_seqs = batch.obs.shape[1]
        sums: dict[str, float] = defaultdict(float)
        for ids in torch.arange(num_seqs, device=batch.obs.device).chunk(max(1, cfg.micro_batches)):
            part = _slice(batch, ids)
            # 1. forward pass of this slice (bfloat16 autocast on CUDA)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = self.model(part.obs, part.priv, part.init_state, part.starts)
            loss, stats = ppo_loss(out, part, cfg.clip, cfg.vf_coef, ent_coef)
            # 2. backward pass of the scaled loss; .grad adds up over the slices
            fraction = len(ids) / num_seqs
            (loss * fraction).backward()
            for key, value in stats.items():
                sums[key] += value * fraction
        return dict(sums)

    def state_dict(self) -> dict:
        """Optimizer and minibatch-shuffle generator state, for checkpointing."""
        return {"opt": self.opt.state_dict(), "gen": self.gen.get_state()}

    def load_state_dict(self, state: dict) -> None:
        """Restore the state saved by ``state_dict``."""
        self.opt.load_state_dict(state["opt"])
        self.gen.set_state(state["gen"])


def _slice(batch: Batch, ids: torch.Tensor) -> Batch:
    """Select sequences ``ids`` (dim 1 of time-major fields, dim 0 of states)."""
    return Batch(
        obs=batch.obs[:, ids], priv=batch.priv[:, ids], actions=batch.actions[:, ids],
        logp=batch.logp[:, ids], values=batch.values[:, ids],
        advantages=batch.advantages[:, ids], returns=batch.returns[:, ids],
        starts=batch.starts[:, ids], init_state=batch.init_state[ids], seq_ids=batch.seq_ids[ids],
    )
