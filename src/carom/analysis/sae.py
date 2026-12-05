"""Sparse autoencoder over the policy's recurrent state (Bricken et al., 2023; Cunningham et
al., 2023): an overcomplete dictionary in which every state is a sparse, non-negative mix of a
few features, often easier to interpret than single neurons. Each feature is then labelled by
the game variable it correlates with most."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
from typing import Any

import numpy as np
import torch
from torch import nn

logger = logging.getLogger(__name__)


class SparseAutoencoder(nn.Module):
    """ReLU encoder, unit-norm linear decoder, L1 sparsity on the codes."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, d_in: int, expansion: int = 8, l1: float = 1e-2) -> None:
        super().__init__()
        d_hidden = d_in * expansion
        self.enc = nn.Linear(d_in, d_hidden)  # state [d_in] -> feature codes [d_hidden]
        self.dec = nn.Linear(d_hidden, d_in)  # codes -> state; column j is dictionary atom j
        self.l1 = l1
        # per-dimension standardization of the raw features, set by train_sae
        self.register_buffer("mean", torch.zeros(d_in))
        self.register_buffer("std", torch.ones(d_in))
        self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Keep each dictionary atom (decoder column) at unit norm."""
        self.dec.weight.div_(self.dec.weight.norm(dim=0, keepdim=True).clamp(min=1e-8))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(reconstruction, codes)`` for standardized inputs ``x [B, d_in]``."""
        # codes = ReLU(W_enc (x - b_dec) + b_enc): non-negative and, after training, sparse
        codes = torch.relu(self.enc(x - self.dec.bias))
        # reconstruction = W_dec codes + b_dec: the bias plus a weighted sum of active atoms
        return self.dec(codes), codes

    @torch.no_grad()
    def encode(self, features: np.ndarray) -> np.ndarray:
        """Codes for raw (unstandardized) features."""
        x = (torch.as_tensor(features, dtype=torch.float32, device=self.mean.device)
             - self.mean) / self.std
        return self(x)[1].cpu().numpy()


def train_sae(
    features: np.ndarray,
    expansion: int = 8,
    l1: float = 1e-2,
    steps: int = 20_000,
    batch: int = 4096,
    lr: float = 1e-3,
    seed: int = 0,
    device: str | torch.device = "cuda",
) -> tuple[SparseAutoencoder, dict[str, Any]]:
    """Fit the sparse autoencoder to ``features`` [N, D] with Adam.

    Loss = mean squared reconstruction error + ``l1`` * mean L1 norm of the codes.

    Args:
        features: Recurrent states [N, D] (from ``collect_rollouts``).
        expansion: Dictionary size as a multiple of D.
        l1: Weight of the sparsity penalty.
        steps, batch, lr: Adam steps, rows per minibatch (drawn with replacement), step size.
        seed: Seed of the initial weights and the minibatches.

    Returns:
        model, stats: the trained model and its fit on all rows: MSE, fraction of variance
        explained, mean L0 (active features per row) and the fraction of dead features.
    """
    torch.manual_seed(seed)
    x = torch.as_tensor(np.asarray(features, dtype=np.float32), device=device)
    # standardize every dimension; the model keeps mean and std for encode()
    mean, std = x.mean(0), x.std(0).clamp(min=1e-6)
    xs = (x - mean) / std
    model = SparseAutoencoder(x.shape[1], expansion, l1).to(device)
    model.mean.copy_(mean)
    model.std.copy_(std)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    for step in range(steps):
        # 1. a random minibatch of rows
        idx = torch.randint(0, len(xs), (min(batch, len(xs)),), generator=gen, device=x.device)
        # 2. reconstruct it through the codes; loss = MSE + l1 * mean_rows(sum_j |code_j|)
        recon, codes = model(xs[idx])
        loss = (recon - xs[idx]).pow(2).mean() + l1 * codes.abs().sum(-1).mean()
        # 3. gradient step, then put the atoms back at unit norm: otherwise the L1 penalty
        #    could be dodged by shrinking the codes and growing the atoms
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.normalize_decoder()
        if step % 5000 == 0:
            logger.info("sae step %d loss %.4f", step, loss.item())
    # 4. fit statistics on every row
    with torch.no_grad():
        recon, codes = model(xs)
        mse = float((recon - xs).pow(2).mean())
        stats = {"mse": mse, "frac_var_explained": 1.0 - mse / float(xs.var()),
                 "mean_l0": float((codes > 0).float().sum(-1).mean()),
                 "dead_frac": float(((codes > 0).sum(0) == 0).float().mean()),
                 "n_features": int(codes.shape[1]), "n_samples": int(len(xs))}
    return model, stats


def label_features(codes: np.ndarray, variables: dict[str, np.ndarray],
                   top_k: int = 20) -> list[dict[str, Any]]:
    """For each feature: the game variable it correlates with most (Pearson r),
    how often it fires, and its top-activating sample indices.

    Args:
        codes: Feature activations [N, F], e.g. from ``SparseAutoencoder.encode``.
        variables: Game variables, each an array [N].
        top_k: Number of top-activating rows to keep per feature.
    """
    out = []
    # Pearson r of every feature with each variable at once:
    # r = <c - mean(c), v - mean(v)> / (|c - mean(c)| * |v - mean(v)|)
    centred = codes - codes.mean(0)
    norms = np.linalg.norm(centred, axis=0) + 1e-9
    corr = {}
    for name, v in variables.items():
        vc = np.asarray(v, dtype=float) - np.mean(v)
        corr[name] = (centred.T @ vc) / (norms * (np.linalg.norm(vc) + 1e-9))
    names = list(corr)
    for f in range(codes.shape[1]):
        # the variable with the largest |r| (the first one on a tie)
        abs_r = []
        for name in names:
            abs_r.append(abs(corr[name][f]))
        best = names[abs_r.index(max(abs_r))]
        out.append({"feature": f, "best_var": best, "r": float(corr[best][f]),
                    "freq": float((codes[:, f] > 0).mean()),
                    "top_idx": np.argsort(-codes[:, f])[:top_k].tolist()})
    return out
