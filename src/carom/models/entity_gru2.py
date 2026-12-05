"""EntityGRU2: the EntityGRU for Arena v2 observations (``env/brawl_obs.py``).

Tokens: proprioception, lidar, up to six enemies, projectiles (own and the nearest threats,
each with its kind), and power-ups on the field. ``warm_start_from_v1`` copies an Arena v1
EntityGRU into it, with zero weights on every new input column; with no power-ups in play it
then acts exactly like the v1 policy in a duel (attention has no positional encoding and the
entity pooling is a masked mean, so token order does not matter).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch
from torch import nn

from carom.env.brawl_obs import ENEMY_DIM2, ITEM_DIM, SHELL_DIM2, BrawlLayout
from carom.models.base import ModelConfig, RecurrentPolicy, init_linear, mlp
from carom.models.registry import register_model

_N_FIXED = 2  # proprio + lidar tokens are always present


@register_model("entity_gru2")
class EntityGRU2(RecurrentPolicy):
    """Attention over entity tokens + GRU core + asymmetric critic (Arena v2)."""

    def __init__(self, cfg: ModelConfig, layout: BrawlLayout) -> None:
        super().__init__(cfg, layout)  # type: ignore[arg-type]
        d = cfg.d_token
        # proprio token: own tank (v1 features + weapon, buffs, points, alive) [P] -> [d] -> [d]
        self.proprio_enc = mlp([layout.proprio.stop - layout.proprio.start, d, d])
        # lidar, as in v1: circular convs [2, n_beams] -> [16, n_beams] -> [32, n_beams]
        self.lidar_conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2, padding_mode="circular"), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2, padding_mode="circular"), nn.ReLU(),
        )
        # lidar token: flattened conv features [32 * n_beams] -> [d]
        self.lidar_proj = nn.Sequential(init_linear(nn.Linear(32 * layout.n_beams, d)),
                                        nn.LayerNorm(d), nn.ReLU())
        self.enemy_enc = mlp([ENEMY_DIM2, d, d])  # one token per enemy: [ENEMY_DIM2] -> [d]
        self.shell_enc = mlp([SHELL_DIM2, d, d])  # one token per projectile: [SHELL_DIM2] -> [d]
        self.item_enc = mlp([ITEM_DIM, d, d])  # one token per power-up: [ITEM_DIM] -> [d]
        # learned type embedding (0 proprio, 1 lidar, 2 enemy, 3 projectile, 4 power-up)
        self.type_emb = nn.Parameter(torch.zeros(5, d))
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
        """Token matrix ``[M, 2 + E + P + I, d]`` and key-padding mask (True = absent) for a
        flat batch ``[M, D]`` (E enemies, P projectiles, I power-ups)."""
        lay: BrawlLayout = self.layout  # type: ignore[assignment]
        m = obs.shape[0]
        lidar = obs[:, lay.lidar].view(m, lay.n_beams, 2).transpose(1, 2)  # [M, 2, n_beams]
        lidar_tok = self.lidar_proj(self.lidar_conv(lidar).flatten(1))  # [M, d]
        enemies = obs[:, lay.enemies].view(m, lay.n_enemies, ENEMY_DIM2)
        shells = obs[:, lay.shells].view(m, lay.n_shells, SHELL_DIM2)
        items = obs[:, lay.items].view(m, lay.n_items, ITEM_DIM)
        toks = torch.cat([
            (self.proprio_enc(obs[:, lay.proprio]) + self.type_emb[0]).unsqueeze(1),
            (lidar_tok + self.type_emb[1]).unsqueeze(1),
            self.enemy_enc(enemies) + self.type_emb[2],
            self.shell_enc(shells) + self.type_emb[3],
            self.item_enc(items) + self.type_emb[4],
        ], dim=1)
        # proprio and lidar are always there; enemies, projectiles and power-ups when present
        present = torch.cat([
            torch.ones(m, _N_FIXED, dtype=torch.bool, device=obs.device),
            obs[:, lay.enemy_mask] > 0.5, obs[:, lay.shell_mask] > 0.5, obs[:, lay.item_mask] > 0.5,
        ], dim=1)
        return toks, ~present

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Embed observations ``[..., D] -> [..., H]``: tokens, attention, pooling."""
        lead = obs.shape[:-1]
        flat = obs.reshape(-1, obs.shape[-1])  # [M, D] with M = product of the leading axes
        # 1. self-attention over the tokens; absent ones are masked out
        toks, absent = self.tokens(flat)
        out = self.attn(toks, src_key_padding_mask=absent)
        # 2. mean over the present entity tokens (0 if there are none)
        entities = out[:, _N_FIXED:]
        present = (~absent[:, _N_FIXED:]).unsqueeze(-1).float()
        entity_mean = (entities * present).sum(1) / present.sum(1).clamp(min=1.0)
        # 3. pool the proprio token, the lidar token and the entity mean into [M, H]
        pooled = self.pool(torch.cat([out[:, 0], out[:, 1], entity_mean], dim=-1))
        return pooled.view(*lead, -1)


@torch.no_grad()
def warm_start_from_v1(model: EntityGRU2, v1_state: dict[str, torch.Tensor]) -> list[str]:
    """Copy an Arena v1 ``entity_gru`` state into ``model``.

    Wider input layers keep the v1 columns and start the new ones at zero; the critic keeps its
    feature columns and starts its privileged columns at zero (their meaning changed); the
    power-up type embedding starts at zero.

    Args:
        model: The Arena v2 network to fill in place.
        v1_state: ``state_dict`` of a trained Arena v1 ``EntityGRU``.

    Returns:
        The names of parameters that were not copied whole.
    """
    own = model.state_dict()
    hidden = model.cfg.hidden
    partial: list[str] = []
    for name, param in own.items():
        v1_param = v1_state.get(name)
        # 1. same name and shape: copy it as it is
        if v1_param is not None and v1_param.shape == param.shape:
            param.copy_(v1_param)
            continue
        partial.append(name)
        # 2. no v1 counterpart (the power-up encoder): keep the fresh initialisation
        if v1_param is None:
            continue
        # 3. type embeddings: the 4 v1 rows, then a zero row for power-ups
        if name == "type_emb":
            param.zero_()
            param[: v1_param.shape[0]] = v1_param
        # 4. first critic layer: keep the feature columns, zero the privileged ones
        elif name == "critic.0.0.weight":
            param.zero_()
            param[:, :hidden] = v1_param[:, :hidden]
        # 5. wider input layers: keep the v1 columns, zero the new ones
        elif param.dim() == 2 and v1_param.dim() == 2 and param.shape[0] == v1_param.shape[0] \
                and param.shape[1] > v1_param.shape[1]:
            param.zero_()
            param[:, : v1_param.shape[1]] = v1_param
    model.load_state_dict(own)
    return partial
