"""Arena v2 observations: one flat float32 vector per tank, built for all N x K tanks at once.

The vector is proprio | lidar | enemy tokens | enemy masks | projectile tokens | projectile
masks | power-up tokens | power-up masks (``BrawlLayout`` holds the slices). Every other tank
is an enemy token wherever it is on the map (nearest first, dead ones masked); projectile
tokens are the tank's own shots, then the nearest threats. Each part starts with the Arena v1
features of ``obs.build_obs`` in the same order and scale, so that an Arena v1 policy can
warm-start a v2 policy with zero weights on the new inputs.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from carom.env.ballistics import N_SIGHT
from carom.env.brawl_sensors import ballistic_sight_k
from carom.env.config import EnvConfig
from carom.env.items import (
    FIELD_SLOTS,
    FRAGMENTS,
    MINE_SLOTS,
    N_ITEM_TYPES,
    WEAPONS,
    ItemConfig,
    ItemState,
)
from carom.env.obs import _DIST_SCALE, _POS_SCALE, ENEMY_DIM, PROPRIO_DIM, SHELL_DIM, _to_local
from carom.env.state import ArenaState

N_WEAPON_CLASSES = len(WEAPONS) + 1  # none + the four weapons
PROPRIO_EXTRA = N_WEAPON_CLASSES + 3 + 2  # weapon, rapid/triple/shield timers, points, alive
ENEMY_DIM2 = ENEMY_DIM + N_WEAPON_CLASSES + 3 + 1  # + weapon, shield/rapid/triple, points gap
KINDS = 5  # shell, fragment, missile, fragmentation shell, mine
SHELL_DIM2 = SHELL_DIM + KINDS  # + one-hot projectile kind
ITEM_DIM = 3 + N_ITEM_TYPES + 1  # local position, distance, type, age
HOSTILE_SLOTS = 12  # nearest threatening projectiles each tank observes
OWN_SPECIAL = 2 + MINE_SLOTS  # missile, fragmentation shell, mines
PRIV_PER_ENEMY = 3 + N_WEAPON_CLASSES  # reload, shells in flight, speed, weapon
PRIV_GLOBAL = 4  # own points, best rival's points, time left, alive
POINTS_SCALE = 10.0  # points are observed divided by this


@dataclass(frozen=True)
class BrawlLayout:
    """Slices of the flat v2 observation vector and token counts."""

    proprio: slice
    lidar: slice
    enemies: slice
    enemy_mask: slice
    shells: slice
    shell_mask: slice
    items: slice
    item_mask: slice
    dim: int  # observation length D
    priv_dim: int  # privileged critic input length Q
    n_beams: int
    n_enemies: int  # enemy slots: n_tanks - 1
    n_own: int  # own projectile slots
    n_shells: int  # all projectile slots: own + HOSTILE_SLOTS
    n_items: int  # power-up slots
    proprio_v1: int  # leading proprio features shared with Arena v1
    action_splits: tuple[int, ...] = (3, 3, 3, 2)  # choices of the drive/turn/turret/fire heads


def brawl_layout(cfg: EnvConfig) -> BrawlLayout:
    """Layout of the observation for ``cfg`` (``n_tanks`` - 1 enemy slots)."""
    proprio_v1 = PROPRIO_DIM + (2 * N_SIGHT if cfg.ballistic_sight else 0)
    n_enemies, n_own = cfg.n_tanks - 1, cfg.max_shells + OWN_SPECIAL
    n_shells = n_own + HOSTILE_SLOTS
    widths = [proprio_v1 + PROPRIO_EXTRA, 2 * cfg.lidar_beams, n_enemies * ENEMY_DIM2, n_enemies,
              n_shells * SHELL_DIM2, n_shells, FIELD_SLOTS * ITEM_DIM, FIELD_SLOTS]
    # The parts follow each other: cut the vector into consecutive slices of these widths.
    cuts, start = [], 0
    for width in widths:
        cuts.append(slice(start, start + width))
        start += width
    proprio, lidar, enemies, enemy_mask, shells, shell_mask, items, item_mask = cuts
    return BrawlLayout(proprio=proprio, lidar=lidar, enemies=enemies, enemy_mask=enemy_mask,
                       shells=shells, shell_mask=shell_mask, items=items, item_mask=item_mask,
                       dim=start, priv_dim=n_enemies * PRIV_PER_ENEMY + PRIV_GLOBAL,
                       n_beams=cfg.lidar_beams, n_enemies=n_enemies, n_own=n_own,
                       n_shells=n_shells, n_items=FIELD_SLOTS, proprio_v1=proprio_v1,
                       action_splits=(3, 3, 3, cfg.volley_max + 1))


def weapon_onehot(held: torch.Tensor) -> torch.Tensor:
    """``[..., 5]``: none, laser, homing, frag, mine."""
    # Weapon ids 4..7 become classes 1..4; an empty slot (0) stays class 0.
    return F.one_hot(torch.where(held > 0, held - (WEAPONS[0] - 1), 0), N_WEAPON_CLASSES).float()


def _gather_other(x: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Per-tank ``x [N, K, ...]`` -> ``[N, K_observer, E, ...]`` in each observer's order."""
    n, k = x.shape[:2]
    rest = x.shape[2:]
    e = order.shape[-1]
    idx = order.view(n, k, e, *([1] * len(rest))).expand(n, k, e, *rest)
    return x.unsqueeze(1).expand(n, k, k, *rest).gather(2, idx)


def _pad(x: torch.Tensor, size: int) -> torch.Tensor:
    """Zero-pad dim 2 of ``x`` to ``size`` (fewer tanks than enemy slots)."""
    if x.shape[2] >= size:
        return x
    pad = torch.zeros(*x.shape[:2], size - x.shape[2], *x.shape[3:], dtype=x.dtype,
                      device=x.device)
    return torch.cat([x, pad], dim=2)


def _enemies(s: ArenaState, it: ItemState, cfg: EnvConfig, points: torch.Tensor,
             weapon: torch.Tensor, slots: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enemy tokens ``[N, K, slots, ENEMY_DIM2]``, their mask ``[N, K, slots]``, and each
    observer's enemy order ``[N, K, K - 1]`` (living enemies nearest first, then the dead)."""
    n, k = s.pos.shape[:2]
    eye = torch.eye(k, dtype=torch.bool, device=s.pos.device)
    rel = s.pos.unsqueeze(1) - s.pos.unsqueeze(2)  # [N, i, j, 2]: pos_j - pos_i
    dist = rel.norm(dim=-1)
    # 1. sort the other tanks by distance, the dead after the living, the observer last
    living = s.alive.unsqueeze(1) & ~eye
    key = torch.where(eye, torch.full_like(dist, float("inf")),
                      torch.where(living, dist, dist + 1e6))
    order = key.argsort(dim=-1)[..., : k - 1]
    rel_sorted = rel.gather(2, order.unsqueeze(-1).expand(n, k, k - 1, 2))
    # 2. hull and turret angles of each enemy relative to the observer's hull
    heading = s.heading.unsqueeze(-1)
    enemy_hull, enemy_turret = _gather_other(s.heading, order), _gather_other(s.turret_rel, order)
    rel_hull, rel_turret = enemy_hull - heading, enemy_hull + enemy_turret - heading
    # 3. v2 extras: shield/rapid/triple on, and the enemy's points minus the observer's
    flags = torch.stack([_gather_other(it.shield, order) > 0, _gather_other(it.rapid, order) > 0,
                         _gather_other(it.triple, order) > 0], dim=-1).float()
    gap = (_gather_other(points, order) - points.unsqueeze(-1)) / POINTS_SCALE
    # 4. the v1 enemy features (position in the observer's frame, distance, angles, HP and a
    #    constant 1), then weapon, flags and points gap; dead enemies are zeroed
    feats = torch.cat([
        _to_local(rel_sorted, heading) / _POS_SCALE,
        rel_sorted.norm(dim=-1, keepdim=True) / _DIST_SCALE,
        torch.stack([torch.sin(rel_hull), torch.cos(rel_hull)], -1),
        torch.stack([torch.sin(rel_turret), torch.cos(rel_turret)], -1),
        (_gather_other(s.hp.float(), order) / cfg.max_hp).unsqueeze(-1),
        torch.ones_like(gap).unsqueeze(-1),
        _gather_other(weapon, order), flags, gap.unsqueeze(-1),
    ], dim=-1)
    mask = _gather_other(s.alive, order).float()
    return _pad(feats * mask.unsqueeze(-1), slots), _pad(mask, slots), order


def _projectile_slots(cfg: EnvConfig) -> tuple[list[int], list[int], torch.Tensor]:
    """Per-owner slot order: shells | missile | frag shell | fragments | mines. Returns the
    own-token slots, the fragment slots, and the kind of every slot."""
    s = cfg.max_shells
    own = [*range(s), s, s + 1, *range(s + 2 + FRAGMENTS, s + 2 + FRAGMENTS + MINE_SLOTS)]
    frags = list(range(s + 2, s + 2 + FRAGMENTS))
    kind = torch.tensor([0] * s + [2, 3] + [1] * FRAGMENTS + [4] * MINE_SLOTS)
    return own, frags, kind


def _projectiles(s: ArenaState, it: ItemState, cfg: EnvConfig) -> tuple[torch.Tensor,
                                                                          torch.Tensor]:
    """Projectile tokens ``[N, K, n_shells, SHELL_DIM2]`` and their mask: the observer's own
    projectiles in fixed slots, then the ``HOSTILE_SLOTS`` nearest threats within
    ``shell_obs_range`` (other tanks' projectiles and the observer's own fragments)."""
    n, k = s.pos.shape[:2]
    dev = s.pos.device
    own_slots, frag_slots, kind = _projectile_slots(cfg)
    # 1. every tank's projectiles side by side: [N, K_owner, P, ...]
    pos = torch.cat([s.shell_pos, it.missile_pos.unsqueeze(2), it.frag_pos.unsqueeze(2),
                     it.bits_pos, it.mine_pos], dim=2)
    vel = torch.cat([s.shell_vel, it.missile_vel.unsqueeze(2), it.frag_vel.unsqueeze(2),
                     it.bits_vel, torch.zeros_like(it.mine_pos)], dim=2)
    act = torch.cat([s.shell_active, it.missile_on.unsqueeze(2), it.frag_on.unsqueeze(2),
                     it.bits_on, it.mine_on], dim=2)
    p = pos.shape[2]
    bounces_left = torch.zeros(n, k, p, device=dev)  # shells only; 0 for the rest
    bounces_left[..., : cfg.max_shells] = (
        (cfg.shell_max_bounces - s.shell_bounces).clamp(min=0).float()
        / max(cfg.shell_max_bounces, 1))
    # 2. every projectile as seen by every tank: [N, i (observer), j (owner), P, ...], with
    #    the v1 shell features (local position and velocity, distance, own, bounces left)
    #    then the kind
    obs_range = cfg.shell_obs_range
    rel = pos.unsqueeze(1) - s.pos.view(n, k, 1, 1, 2)
    heading = s.heading.view(n, k, 1, 1)
    dist = rel.norm(dim=-1)
    eye = torch.eye(k, dtype=torch.bool, device=dev).view(1, k, k, 1).expand(n, k, k, p)
    feat = torch.cat([
        _to_local(rel, heading) / obs_range,
        _to_local(vel.unsqueeze(1).expand(n, k, k, p, 2), heading) / cfg.shell_speed,
        (dist / obs_range).unsqueeze(-1),
        eye.float().unsqueeze(-1),
        bounces_left.unsqueeze(1).expand(n, k, k, p).unsqueeze(-1),
        F.one_hot(kind.to(dev), KINDS).float().view(1, 1, 1, p, KINDS).expand(n, k, k, p, KINDS),
    ], dim=-1)
    seen = act.unsqueeze(1) & (dist <= obs_range)  # [N, i, j, P]
    # 3. own tokens: the observer's own slots (i == j), fragments excluded
    tanks = torch.arange(k, device=dev)
    own_idx = torch.tensor(own_slots, device=dev)
    own_feat = feat[:, tanks, tanks][:, :, own_idx]
    own_mask = seen[:, tanks, tanks][:, :, own_idx]
    # 4. threat tokens: the nearest seen projectiles of other tanks, and own fragments (they
    #    hurt their owner too)
    is_frag = torch.zeros(p, dtype=torch.bool, device=dev)
    is_frag[frag_slots] = True
    threat = seen & (~eye | is_frag.view(1, 1, 1, p))
    threat_dist = torch.where(threat, dist, torch.full_like(dist, float("inf"))).view(n, k, k * p)
    near_dist, near_idx = threat_dist.topk(HOSTILE_SLOTS, dim=-1, largest=False)
    n_feat = feat.shape[-1]
    threat_feat = feat.view(n, k, k * p, n_feat).gather(
        2, near_idx.unsqueeze(-1).expand(n, k, HOSTILE_SLOTS, n_feat))
    mask = torch.cat([own_mask.float(), torch.isfinite(near_dist).float()], dim=2)
    return torch.cat([own_feat, threat_feat], dim=2) * mask.unsqueeze(-1), mask


def _field_items(s: ArenaState, it: ItemState, icfg: ItemConfig) -> tuple[torch.Tensor,
                                                                            torch.Tensor]:
    """Power-up tokens ``[N, K, F, ITEM_DIM]`` (position in the tank's frame, distance, type,
    age) and their mask; every tank sees every power-up on the field."""
    n, k = s.pos.shape[:2]
    n_slots = it.field_type.shape[1]
    rel = it.field_pos.unsqueeze(1) - s.pos.unsqueeze(2)  # [N, K, F, 2]
    item_type = F.one_hot((it.field_type - 1).clamp(min=0), N_ITEM_TYPES).float()
    feats = torch.cat([
        _to_local(rel, s.heading.unsqueeze(-1)) / _POS_SCALE,
        rel.norm(dim=-1, keepdim=True) / _DIST_SCALE,
        item_type.unsqueeze(1).expand(n, k, n_slots, N_ITEM_TYPES),
        (it.field_age / icfg.lifetime).view(n, 1, n_slots, 1).expand(n, k, n_slots, 1),
    ], dim=-1)
    mask = (it.field_type > 0).float().unsqueeze(1).expand(n, k, n_slots)
    return feats * mask.unsqueeze(-1), mask


def _privileged(s: ArenaState, cfg: EnvConfig, points: torch.Tensor, order: torch.Tensor,
                weapon: torch.Tensor, slots: int) -> torch.Tensor:
    """Critic-only input ``[N, K, Q]``: per enemy (in the enemy-token order) its reload,
    shells in flight, speed and weapon; then own points, the best rival's points, time left
    and alive."""
    n, k = s.pos.shape[:2]
    n_active = s.shell_active.sum(-1).float()
    per_enemy = torch.cat([
        (_gather_other(s.reload, order) / cfg.reload_time).unsqueeze(-1),
        (_gather_other(n_active, order) / cfg.max_shells).unsqueeze(-1),
        (_gather_other(s.lin_vel, order) / cfg.max_speed).unsqueeze(-1),
        _gather_other(weapon, order),
    ], dim=-1) * _gather_other(s.alive, order).float().unsqueeze(-1)
    # Best rival: the most points among the other tanks (0 when there is no other tank).
    eye = torch.eye(k, dtype=torch.bool, device=s.pos.device)
    rival = points.unsqueeze(1).expand(n, k, k).masked_fill(eye, float("-inf")).amax(-1)
    rival = torch.where(torch.isfinite(rival), rival, torch.zeros_like(rival))
    own = torch.stack([points / POINTS_SCALE, rival / POINTS_SCALE,
                       1.0 - s.t.float().unsqueeze(1).expand(n, k) / cfg.max_steps,
                       s.alive.float()], dim=-1)
    return torch.cat([_pad(per_enemy, slots).flatten(2), own], dim=-1)


def build_obs_k(s: ArenaState, it: ItemState, cfg: EnvConfig,
                lidar: tuple[torch.Tensor, torch.Tensor], points: torch.Tensor,
                icfg: ItemConfig | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Observations of every tank in every arena.

    Args:
        s: Tank and shell state of N arenas with K tanks each.
        it: Power-up state of the same arenas.
        cfg: Environment rules.
        lidar: ``(dist, is_tank)`` from ``cast_lidar_k``, each ``[N, K, beams]``.
        points: Match points ``[N, K]``.
        icfg: Power-up tuning, for the timer scales (default ``ItemConfig()``).

    Returns:
        ``obs [N, K, D]`` laid out as ``brawl_layout(cfg)``, and the privileged critic input
        ``priv [N, K, Q]``.
    """
    icfg = icfg or ItemConfig()
    layout = brawl_layout(cfg)
    heading = s.heading
    n_active = s.shell_active.sum(-1).float()
    # 1. proprioception: the 12 Arena v1 features (HP, reload, shells in flight, speeds,
    #    turret angle, position, heading, time), the ballistic sight if on, then the weapon,
    #    buff timers, points and alive
    base = torch.stack([
        s.hp.float() / cfg.max_hp, s.reload / cfg.reload_time, n_active / cfg.max_shells,
        s.lin_vel / cfg.max_speed, s.yaw_vel / cfg.max_yaw_rate,
        torch.sin(s.turret_rel), torch.cos(s.turret_rel),
        s.pos[..., 0] / (cfg.grid_size / 2) - 1, s.pos[..., 1] / (cfg.grid_size / 2) - 1,
        torch.sin(heading), torch.cos(heading),
        (s.t.float() / cfg.max_steps).unsqueeze(1).expand_as(heading),
    ], dim=-1)
    weapon = weapon_onehot(it.held)
    parts = [base]
    if cfg.ballistic_sight:
        parts.append(ballistic_sight_k(s, cfg))
    parts += [weapon, torch.stack([it.rapid / icfg.buff_time, it.triple / icfg.buff_time,
                                   it.shield / icfg.shield_time, points / POINTS_SCALE,
                                   s.alive.float()], dim=-1)]
    # 2. tokens: enemies, projectiles and power-ups
    dist, is_tank = lidar
    enemy, enemy_mask, order = _enemies(s, it, cfg, points, weapon, layout.n_enemies)
    shells, shell_mask = _projectiles(s, it, cfg)
    items, item_mask = _field_items(s, it, icfg)
    # 3. one flat vector per tank, in ``BrawlLayout`` order
    obs = torch.cat([torch.cat(parts, dim=-1), torch.stack([dist, is_tank], dim=-1).flatten(2),
                     enemy.flatten(2), enemy_mask, shells.flatten(2), shell_mask,
                     items.flatten(2), item_mask], dim=-1)
    priv = _privileged(s, cfg, points, order, weapon, layout.n_enemies)
    return obs.float(), priv.float()
