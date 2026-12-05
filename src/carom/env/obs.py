"""Observations for the duel policy and critic, built from the arena state.

Each tank sees the game in its own frame (egocentric): its own state, a 360-degree lidar, the
enemy (zeroed when out of sight under fog of war) and the shells within range, flattened into
one float32 vector. The critic also gets privileged enemy features (``priv``) that the policy
may not see. ``ObsLayout`` records where each part sits in the vector.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass

import torch

from carom.env.ballistics import N_SIGHT, ballistic_sight
from carom.env.config import EnvConfig
from carom.env.state import ArenaState

PROPRIO_DIM = 12  # own state: hp, reload, shells, speeds, turret, position, heading, time
ENEMY_DIM = 9  # enemy position, distance, heading, turret, hp, and a present flag
SHELL_DIM = 7  # per shell: position, velocity, distance, own flag, bounces left
PRIV_DIM = 12  # critic only: 8 enemy features, its reload, shells, speed; visibility
_POS_SCALE = 16.0  # relative positions are divided by the map width
_DIST_SCALE = 22.7  # distances are divided by about the map diagonal (16 * sqrt(2))


@dataclass(frozen=True)
class ObsLayout:
    """Slices of the flat observation vector."""

    proprio: slice  # own state (+ the ballistic sight under Arena rules)
    lidar: slice  # (distance, is_tank) per beam
    enemy: slice
    enemy_mask: int  # 1 if the enemy is observed
    shells: slice  # SHELL_DIM features per shell slot, own slots first
    shell_mask: slice  # 1 per slot holding a shell within range
    dim: int  # total size D
    priv_dim: int
    n_beams: int
    n_shells: int  # shell slots observed: own + enemy
    action_splits: tuple[int, ...] = (3, 3, 3, 2)  # choices per action head


def obs_layout(cfg: EnvConfig) -> ObsLayout:
    """Layout for the given config: proprio | lidar | enemy | mask | shells | masks."""
    n_shell = 2 * cfg.max_shells
    proprio_end = PROPRIO_DIM + (2 * N_SIGHT if cfg.ballistic_sight else 0)
    lidar_end = proprio_end + 2 * cfg.lidar_beams
    enemy_end = lidar_end + ENEMY_DIM
    shells_end = enemy_end + 1 + SHELL_DIM * n_shell
    return ObsLayout(
        proprio=slice(0, proprio_end),
        lidar=slice(proprio_end, lidar_end),
        enemy=slice(lidar_end, enemy_end),
        enemy_mask=enemy_end,
        shells=slice(enemy_end + 1, shells_end),
        shell_mask=slice(shells_end, shells_end + n_shell),
        dim=shells_end + n_shell,
        priv_dim=PRIV_DIM,
        n_beams=cfg.lidar_beams,
        n_shells=n_shell,
        action_splits=(3, 3, 3, cfg.volley_max + 1),
    )


def _to_local(vec: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors ``[..., 2]`` into the frame of ``heading`` (broadcast).

    In that frame x points along the heading and y to its left.
    """
    c, s = torch.cos(heading), torch.sin(heading)
    return torch.stack([c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1]], -1)


def _proprio_features(s: ArenaState, cfg: EnvConfig, n_active: torch.Tensor) -> torch.Tensor:
    """Own state ``[N, 2, PROPRIO_DIM]`` (+ the ballistic sight under Arena rules);
    ``n_active`` is each tank's number of shells in flight."""
    proprio = torch.stack(
        [
            s.hp.float() / cfg.max_hp,
            s.reload / cfg.reload_time,
            n_active / cfg.max_shells,
            s.lin_vel / cfg.max_speed,
            s.yaw_vel / cfg.max_yaw_rate,
            torch.sin(s.turret_rel),
            torch.cos(s.turret_rel),
            s.pos[..., 0] / (cfg.grid_size / 2) - 1,
            s.pos[..., 1] / (cfg.grid_size / 2) - 1,
            torch.sin(s.heading),
            torch.cos(s.heading),
            (s.t.float() / cfg.max_steps).unsqueeze(1).expand_as(s.heading),
        ],
        dim=-1,
    )
    if cfg.ballistic_sight:  # bank-shot reading: which turret angles hit the enemy or me
        proprio = torch.cat([proprio, ballistic_sight(s, cfg)], dim=-1)
    return proprio


def _enemy_features(s: ArenaState, cfg: EnvConfig) -> torch.Tensor:
    """The enemy relative to each tank ``[N, 2, ENEMY_DIM]``, before fog of war: position in
    the tank's frame, distance, hull and turret angles, HP, and a present flag."""
    to_enemy = s.pos.flip(1) - s.pos  # world frame
    enemy_local = _to_local(to_enemy, s.heading)
    enemy_dist = to_enemy.norm(dim=-1, keepdim=True)
    rel_head = s.heading.flip(1) - s.heading
    rel_turret = s.heading.flip(1) + s.turret_rel.flip(1) - s.heading
    return torch.cat(
        [
            enemy_local / _POS_SCALE,
            enemy_dist / _DIST_SCALE,
            torch.stack([torch.sin(rel_head), torch.cos(rel_head)], -1),
            torch.stack([torch.sin(rel_turret), torch.cos(rel_turret)], -1),
            (s.hp.flip(1).float() / cfg.max_hp).unsqueeze(-1),
            torch.ones_like(enemy_dist),
        ],
        dim=-1,
    )


def _shell_features(s: ArenaState, cfg: EnvConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Shell slots from each tank's view, own shells first, then the enemy's: features
    ``[N, 2, n_shells, SHELL_DIM]`` and mask ``[N, 2, n_shells]``. Empty slots and shells
    beyond ``shell_obs_range`` are zeroed and masked out."""
    own_then_enemy_pos = torch.cat([s.shell_pos, s.shell_pos.flip(1)], dim=2)
    own_then_enemy_vel = torch.cat([s.shell_vel, s.shell_vel.flip(1)], dim=2)
    active = torch.cat([s.shell_active, s.shell_active.flip(1)], dim=2)
    bounces = torch.cat([s.shell_bounces, s.shell_bounces.flip(1)], dim=2)
    rel_pos = own_then_enemy_pos - s.pos.unsqueeze(2)
    slot_heading = s.heading.unsqueeze(-1)
    local_pos = _to_local(rel_pos, slot_heading) / cfg.shell_obs_range
    local_vel = _to_local(own_then_enemy_vel, slot_heading) / cfg.shell_speed
    n_own = cfg.max_shells
    is_own = torch.cat([torch.ones_like(active[..., :n_own]),
                        torch.zeros_like(active[..., n_own:])], -1)
    bounces_left = ((cfg.shell_max_bounces - bounces).clamp(min=0).float()
                    / max(cfg.shell_max_bounces, 1))
    shell_dist = rel_pos.norm(dim=-1)
    mask = (active & (shell_dist <= cfg.shell_obs_range)).float()
    shells = torch.cat(
        [
            local_pos,
            local_vel,
            (shell_dist / cfg.shell_obs_range).unsqueeze(-1),
            is_own.float().unsqueeze(-1),
            bounces_left.unsqueeze(-1),
        ],
        dim=-1,
    )
    return shells * mask.unsqueeze(-1), mask


def build_obs(
    s: ArenaState,
    cfg: EnvConfig,
    lidar: tuple[torch.Tensor, torch.Tensor],
    los: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble each tank's observation and the critic's privileged input.

    Args:
        s: Arena state.
        cfg: Game constants.
        lidar: ``(distance, is_tank)`` from ``sensors.cast_lidar``, each ``[N, 2, B]``.
        los: Bool ``[N]``: the tanks see each other.

    Returns:
        obs ``[N, 2, D]`` (layout from ``obs_layout``) and priv ``[N, 2, PRIV_DIM]``.
    """
    n_active = s.shell_active.sum(-1).float()
    # 1. own state (proprioception)
    proprio = _proprio_features(s, cfg, n_active)
    # 2. lidar: (distance, is_tank) per beam
    dist, is_tank = lidar
    lidar_feat = torch.stack([dist, is_tank], dim=-1).flatten(2)
    # 3. enemy features, zeroed when the enemy is out of sight
    enemy_full = _enemy_features(s, cfg)
    if not cfg.fog_of_war:  # Arena rules: full information
        los = torch.ones_like(los)
    visible = los.view(-1, 1, 1).expand(-1, 2, 1).float()
    enemy = enemy_full * visible
    # 4. shell slots: own shells first, then the enemy's
    shells, mask = _shell_features(s, cfg)
    # 5. the policy's vector; the critic also gets enemy state that may be hidden from it
    obs = torch.cat([proprio, lidar_feat, enemy, visible, shells.flatten(2), mask], dim=-1)
    priv = torch.cat(
        [
            enemy_full[..., :8],
            (s.reload.flip(1) / cfg.reload_time).unsqueeze(-1),
            (n_active.flip(1) / cfg.max_shells).unsqueeze(-1),
            (s.lin_vel.flip(1) / cfg.max_speed).unsqueeze(-1),
            visible,
        ],
        dim=-1,
    )
    return obs.float(), priv.float()
