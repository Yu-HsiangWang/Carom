"""System 0 aim for the shielded-RL hybrid (Arena v2): the policy net keeps movement and the
trigger; this layer sets the turret key and may hold a trigger pull.

For every living tank, batched over arenas and tanks, ``aim_actions`` picks a target, turns the
barrel toward the point where a shell fired now would meet it, and lets a pull through only
when the barrel is on that point. Dead tanks' actions are returned unchanged.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from dataclasses import dataclass

import torch

from carom.env.config import EnvConfig
from carom.env.csrl import segment_clear
from carom.env.items import HOMING, MINE
from carom.env.physics import _MUZZLE_GAP, wrap_angle
from carom.env.state import ArenaState


@dataclass(frozen=True)
class AimConfig:
    """Fire-gate parameters."""

    tolerance: float = 0.12  # radians: a barrel error the trigger always accepts


def lead_point(shooter: torch.Tensor, target: torch.Tensor, target_vel: torch.Tensor,
               speed: float) -> torch.Tensor:
    """Where a shell fired now from ``shooter`` at ``speed`` meets a target moving at the
    constant velocity ``target_vel``.

    The meeting time is the smallest t >= 0 with |target + target_vel * t - shooter| = speed * t,
    a root of a t^2 + b t + c = 0 with d = target - shooter, a = |target_vel|^2 - speed^2,
    b = 2 d . target_vel and c = |d|^2.

    Args:
        shooter, target, target_vel: Positions and the target's velocity, [..., 2] (broadcast).
        speed: Shell speed.

    Returns:
        ``target + target_vel * t``, [..., 2]; the target's current position when there is no
        such t (the target outruns the shell).
    """
    d = target - shooter
    a = (target_vel * target_vel).sum(-1) - speed * speed
    b = 2.0 * (d * target_vel).sum(-1)
    c = (d * d).sum(-1)
    disc = b * b - 4.0 * a * c
    root = disc.clamp(min=0.0).sqrt()
    # the two roots as q / a and c / q, which avoids the cancellation in -b + root
    q = -0.5 * (b + torch.where(b >= 0, root, -root))
    roots = torch.stack([q / a, c / q], dim=-1)  # inf or nan where a or q is 0
    # t: the smallest real, finite, non-negative root; with none, 0 (aim at the target itself)
    ok = (disc >= 0).unsqueeze(-1) & torch.isfinite(roots) & (roots >= 0)
    t = torch.where(ok, roots, torch.full_like(roots, math.inf)).amin(-1)
    t = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
    return target + target_vel * t.unsqueeze(-1)


def _targets(state: ArenaState, cfg: EnvConfig
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per tank ``[N, K]``: its target's index, whether another tank lives, and whether the
    target is in sight."""
    n, k = state.hp.shape
    dev = state.pos.device
    # 1. line of sight between every pair of tanks (centre to centre, wall samples at most
    #    ``cfg.los_step`` apart), tested once per pair since it is symmetric
    i, j = torch.triu_indices(k, k, 1, device=dev).unbind(0)
    clear = segment_clear(state.walls, state.pos[:, i], state.pos[:, j], cfg.los_step)
    seen = torch.zeros(n, k, k, dtype=torch.bool, device=dev)
    seen[:, i, j] = clear
    seen[:, j, i] = clear
    # 2. the target: the nearest living other tank in sight, else the nearest living other tank
    enemy = state.alive.unsqueeze(1) & ~torch.eye(k, dtype=torch.bool, device=dev)
    dist = (state.pos.unsqueeze(1) - state.pos.unsqueeze(2)).norm(dim=-1)  # [N, shooter, other]
    far = torch.full_like(dist, math.inf)
    sight_dist, sight_idx = torch.where(enemy & seen, dist, far).min(-1)
    near_dist, near_idx = torch.where(enemy, dist, far).min(-1)
    in_sight = torch.isfinite(sight_dist)
    return torch.where(in_sight, sight_idx, near_idx), torch.isfinite(near_dist), in_sight


def _barrels(state: ArenaState, cfg: EnvConfig, turn: torch.Tensor
             ) -> tuple[torch.Tensor, torch.Tensor]:
    """Barrel angles ``[N, K, 3]`` under turret keys 0, 1, 2 (left, none, right): when this
    step's shell would spawn (first substep: turret slewed, hull not yet turned) and at the
    end of the control step. Replays ``physics.apply_actions`` and ``physics.integrate``."""
    _, yaw_scale, slew_scale = state.dyn_scale.unbind(-1)
    slew_step = cfg.turret_slew * slew_scale * cfg.dt  # how far the turret turns in one substep
    # key 0 turns the turret left (+), key 2 right (-)
    turn_by = torch.stack([slew_step, torch.zeros_like(slew_step), -slew_step], dim=-1)
    # The hull's heading after the control step under the net's turn key: each substep its yaw
    # rate moves toward the target rate by at most ``limit``, then the hull turns.
    target_w = (1 - turn).float() * cfg.max_yaw_rate * yaw_scale
    limit = cfg.yaw_accel * yaw_scale * cfg.dt
    yaw_vel, heading = state.yaw_vel, state.heading
    for _ in range(cfg.action_repeat):
        yaw_vel = yaw_vel + (target_w - yaw_vel).clamp(-limit, limit)
        heading = heading + yaw_vel * cfg.dt
    spawn = (state.heading + state.turret_rel).unsqueeze(-1) + turn_by
    end = (heading + state.turret_rel).unsqueeze(-1) + cfg.action_repeat * turn_by
    return spawn, end


def _gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``x [N, K, D]`` at the per-tank index ``idx [N, K]``."""
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def aim_actions(state: ArenaState, cfg: EnvConfig, actions: torch.Tensor,
                acfg: AimConfig = AimConfig(), held: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Set every living tank's turret key and gate its trigger.

    Args:
        state: Arena state (N arenas, K tanks).
        cfg: Arena configuration.
        actions: Long [N, K, 4] (drive, turn, turret, fire) as the net chose them (not changed).
        acfg: Fire-gate parameters.
        held: Long [N, K], each tank's power-up weapon (``ItemState.held``), or None.

    Returns:
        The new actions, and ``vetoed`` (bool [N, K]): the net pulled the trigger and this
        layer held it.
    """
    _, turn, turret, fire = actions.unbind(-1)
    # 1. target: the nearest living other tank in sight, else the nearest one, which the turret
    #    follows but never fires at
    target_idx, has_enemy, in_sight = _targets(state, cfg)
    target = _gather(state.pos, target_idx)
    # 2. aim point: where a shell fired now from the muzzle side of the hull meets the target if
    #    it keeps the velocity it really had over the last physics step (pos - prev_pos, so a
    #    tank driving into a wall counts as standing still)
    vel = (state.pos - state.prev_pos) / cfg.dt
    to_target = target - state.pos
    unit = to_target / to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    muzzle = state.pos + (cfg.tank_radius + _MUZZLE_GAP) * unit  # the muzzle facing the target
    lead = lead_point(muzzle, target, _gather(vel, target_idx), cfg.shell_speed) - state.pos
    # shells fly along a ray from the hull centre through the muzzle: aim from the centre
    bearing = torch.atan2(lead[..., 1], lead[..., 0]).unsqueeze(-1)
    # 3. turret key: when a pull goes out this step (target in sight, gun reloaded by the first
    #    substep), the key whose barrel at the spawn is closest to the aim point; otherwise the
    #    key closest at the end of the control step. (Tracking only the step end can park an
    #    idle turret half a step of slew, 0.13 rad in Arena v2, off a still target: outside the
    #    0.12 rad tolerance, so the trigger would be held for good.)
    spawn, end = _barrels(state, cfg, turn)
    miss_spawn = wrap_angle(spawn - bearing).abs()
    miss_end = wrap_angle(end - bearing).abs()
    shot = (fire > 0) & in_sight & (state.reload <= cfg.dt)  # reload ticks by dt, then shells spawn
    key = torch.where(shot, miss_spawn.argmin(-1), miss_end.argmin(-1))
    # 4. trigger: a pull passes only with the target in sight and the barrel at the spawn within
    #    max(tolerance, asin(tank_radius / distance)) of the aim point (the second term is the
    #    target's angular radius there)
    miss = miss_spawn.gather(-1, key.unsqueeze(-1)).squeeze(-1)
    distance = lead.norm(dim=-1).clamp(min=1e-6)
    angular_radius = torch.asin((cfg.tank_radius / distance).clamp(max=1.0))
    on_aim = in_sight & (miss <= angular_radius.clamp(min=acfg.tolerance))
    if held is not None:
        # never hold a mine (it drops behind the hull) or a homing missile (it steers itself)
        on_aim = on_aim | (held == MINE) | (held == HOMING)
    # 5. write the turret key and the gated trigger; dead tanks keep their actions
    alive = state.alive
    out = actions.clone()
    out[..., 2] = torch.where(alive, torch.where(has_enemy, key, torch.ones_like(key)), turret)
    out[..., 3] = torch.where(alive & ~on_aim, torch.zeros_like(fire), fire)
    return out, alive & (fire > 0) & ~on_aim
