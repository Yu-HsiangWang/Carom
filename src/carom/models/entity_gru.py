"""EntityGRU (ours): tokenized observation -> self-attention -> GRU memory.

Tokens: proprioception, lidar (circular 1D conv over beams), the enemy (masked when
out of sight), and up to 6 shells (masked when absent). Self-attention lets the
policy relate a variable set of entities; the GRU carries memory through fog of war.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch
from torch import nn

from carom.env.obs import ENEMY_DIM, SHELL_DIM, ObsLayout
from carom.models.base import ModelConfig, RecurrentPolicy, init_linear, mlp
from carom.models.registry import register_model

_N_FIXED = 2  # proprio + lidar tokens are always present


@register_model("entity_gru")
class EntityGRU(RecurrentPolicy):
    """Attention over entity tokens + GRU core + asymmetric critic."""

    def __init__(self, cfg: ModelConfig, layout: ObsLayout) -> None:
        super().__init__(cfg, layout)
        d = cfg.d_token
        # proprio token: own tank (hp, reload, speed, pose, time, ...) [P] -> [d] -> [d]
        self.proprio_enc = mlp([layout.proprio.stop - layout.proprio.start, d, d])
        # lidar: 2 channels (distance, hit-a-tank) per beam, circular convs since beams wrap
        # around: [2, n_beams] -> [16, n_beams] -> [32, n_beams]
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2, padding_mode="circular"), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2, padding_mode="circular"), nn.ReLU(),
        )
        # lidar token: flattened conv features [32 * n_beams] -> [d]
        self.lidar_proj = nn.Sequential(init_linear(nn.Linear(32 * layout.n_beams, d)),
                                        nn.LayerNorm(d), nn.ReLU())
        self.enemy_enc = mlp([ENEMY_DIM, d, d])  # enemy token: [ENEMY_DIM] -> [d] -> [d]
        self.shell_enc = mlp([SHELL_DIM, d, d])  # one token per shell: [SHELL_DIM] -> [d] -> [d]
        # learned type embedding added to each token (0 proprio, 1 lidar, 2 enemy, 3 shell)
        self.type_emb = nn.Parameter(torch.zeros(4, d))
        # pre-norm transformer encoder over the tokens: [M, tokens, d] -> [M, tokens, d]
        attn_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=cfg.ff_mult * d, dropout=0.0,
            batch_first=True, norm_first=True,
        )
        self.attn = nn.TransformerEncoder(attn_layer, num_layers=cfg.n_layers,
                                          enable_nested_tensor=False)
        # pooling: [proprio token, lidar token, mean entity token] [3 * d] -> GRU input [H]
        self.pool = nn.Sequential(init_linear(nn.Linear(3 * d, cfg.hidden)),
                                  nn.LayerNorm(cfg.hidden), nn.ReLU())
        self._make_core(cfg.hidden)  # GRU memory [H] -> [H], then actor and critic heads

    def tokens(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Token matrix ``[M, 2 + 1 + S, d]`` and key-padding mask (True = absent) for a flat
        batch of observations ``[M, D]`` (S shell slots)."""
        lay = self.layout
        m = obs.shape[0]
        # lidar as a 2-channel signal over the beams: [M, n_beams * 2] -> [M, 2, n_beams]
        lidar = obs[:, lay.lidar].view(m, lay.n_beams, 2).transpose(1, 2)
        lidar_tok = self.lidar_proj(self.lidar_conv(lidar).flatten(1))  # [M, d]
        shells = obs[:, lay.shells].view(m, lay.n_shells, SHELL_DIM)  # [M, S, SHELL_DIM]
        toks = torch.cat(
            [
                (self.proprio_enc(obs[:, lay.proprio]) + self.type_emb[0]).unsqueeze(1),
                (lidar_tok + self.type_emb[1]).unsqueeze(1),
                (self.enemy_enc(obs[:, lay.enemy]) + self.type_emb[2]).unsqueeze(1),
                self.shell_enc(shells) + self.type_emb[3],
            ],
            dim=1,
        )
        # proprio and lidar are always there; the enemy only in sight; shells only within range
        present = torch.cat(
            [
                torch.ones(m, _N_FIXED, dtype=torch.bool, device=obs.device),
                obs[:, lay.enemy_mask : lay.enemy_mask + 1] > 0.5,
                obs[:, lay.shell_mask] > 0.5,
            ],
            dim=1,
        )
        return toks, ~present

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Embed observations ``[..., D] -> [..., H]``: tokens, attention, pooling."""
        lead = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])  # [M, D] with M = product of the leading axes
        # 1. self-attention over the tokens; absent ones are masked out
        toks, absent = self.tokens(flat)
        out = self.attn(toks, src_key_padding_mask=absent)
        # 2. mean over the present entity tokens (enemy and shells; 0 if there are none)
        entities = out[:, _N_FIXED:]
        present = (~absent[:, _N_FIXED:]).unsqueeze(-1).float()
        entity_mean = (entities * present).sum(1) / present.sum(1).clamp(min=1.0)
        # 3. pool the proprio token, the lidar token and the entity mean into [M, H]
        pooled = self.pool(torch.cat([out[:, 0], out[:, 1], entity_mean], dim=-1))
        return pooled.view(*lead, -1)
