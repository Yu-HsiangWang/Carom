"""The duel environment: N independent 1v1 tank games stepped together as batched tensors.

``TankArena.step`` advances every game by one control step (physics, shells, safe zone,
rewards), resets the games that ended, and returns the next observations. Training
(``rl/trainer.py``), evaluation (``eval/match.py``) and the web app all play through this class.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from carom.env.config import EnvConfig
from carom.env.csrl import ResetSample
from carom.env.obs import ObsLayout, build_obs, obs_layout
from carom.env.physics import (
    ShellEvents,
    apply_actions,
    integrate,
    resolve_collisions,
    step_shells,
)
from carom.env.rewards import compute_rewards
from carom.env.sensors import cast_lidar, line_of_sight
from carom.env.spawn import sample_spawns
from carom.env.state import ArenaState

logger = logging.getLogger(__name__)
_HIST = 46  # control steps of position history kept for "stuck" classification
# Reset hook: (walls [k, G, G], cfg, generator) -> start states for those k arenas (optionally
# with a shell in flight); see csrl.CSRLResetter and omnireset.OmniResetter.
ResetFn = Callable[[torch.Tensor, EnvConfig, torch.Generator | None], ResetSample]


def _rounded(values: list[float], digits: int) -> list[float]:
    """Each value rounded to ``digits`` decimals (for the JSON snapshots)."""
    out = []
    for v in values:
        out.append(round(v, digits))
    return out


@dataclass
class EpisodeStats:
    """Per-arena episode summary; meaningful only where ``done`` is true."""

    winner: torch.Tensor  # i64 [N]: -1 draw, 0 or 1
    length: torch.Tensor  # i64 [N]: control steps played
    shots: torch.Tensor  # i64 [N, 2]: shells fired
    dealt: torch.Tensor  # i64 [N, 2]: damage dealt to the enemy
    self_hits: torch.Tensor  # i64 [N, 2]: damage dealt to oneself
    ricochet_kill: torch.Tensor  # bool [N]: a dying tank was hit by a bounced shell
    unseen_kill: torch.Tensor  # bool [N]: a dying tank was hit by a shell fired unseen
    map_idx: torch.Tensor  # i64 [N]: map of the episode that just ended
    start_config: torch.Tensor  # i64 [N]: start region of that episode (-1: fair spawn hook off)


@dataclass
class StepResult:
    """Output of one control step."""

    obs: torch.Tensor  # f32 [N, 2, D]: each tank's policy observation
    priv: torch.Tensor  # f32 [N, 2, Q]: privileged critic input
    reward: torch.Tensor  # f32 [N, 2]
    done: torch.Tensor  # bool [N]
    episode: EpisodeStats


class TankArena:
    """Vectorized duel environment: ``num_envs`` games of tank 0 against tank 1.

    Done arenas reset automatically; the returned observation for a done arena is the first
    observation of its next episode.

    Args:
        cfg: Game constants.
        maps: Map pool ``[M, G, G]`` (1 = wall); every episode draws one map at random.
        num_envs: Number of games N stepped together.
        device: Device of all state tensors.
        seed: Seed of the arena's random generator (maps, spawns, randomization, lidar noise).
        record_events: Log every kill in ``self.events`` (for analysis).
    """

    def __init__(
        self,
        cfg: EnvConfig,
        maps: torch.Tensor,
        num_envs: int,
        device: str | torch.device = "cpu",
        seed: int = 0,
        record_events: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.maps = maps.to(self.device).bool()
        self.layout: ObsLayout = obs_layout(cfg)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.state = ArenaState.allocate(num_envs, cfg, self.device)
        self.map_idx = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.shaping_weight = 1.0  # multiplies hit_reward; the trainers fade it to 0
        self.record_events = record_events
        self.events: list[dict[str, Any]] = []
        self._dr = cfg.dr_enabled  # domain randomization (dynamics, action delay, lidar noise)
        # Evaluation overrides from set_eval_dynamics (None: follow the config).
        self._dyn_range: tuple[float, float] | None = None
        self._noise: float | None = None
        self._delay: int | None = None
        n, dev = num_envs, self.device
        self._dealt = torch.zeros(n, 2, dtype=torch.long, device=dev)  # per-episode tallies
        self._self_hits = torch.zeros(n, 2, dtype=torch.long, device=dev)
        # Positions [N, _HIST, 2 tanks, xy], newest first (only for the event log).
        self._pos_hist = torch.zeros(n, _HIST, 2, 2, device=dev) if record_events else None
        self._obs = torch.zeros(n, 2, self.layout.dim, device=dev)
        self._priv = torch.zeros(n, 2, self.layout.priv_dim, device=dev)
        # Potential-based shaping (the "dense" reward): phi of the current state per tank.
        self._dense = cfg.dense_aim > 0 or cfg.dense_zone > 0
        self._phi = torch.zeros(n, 2, device=dev)
        # Optional start-state sampler (the CSRL curriculum); None keeps the fair spawns.
        self.reset_fn: ResetFn | None = None
        self.start_config = torch.full((n,), -1, dtype=torch.long, device=dev)

    # ------------------------------------------------------------------ resets
    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset every arena; return ``(obs, priv)``."""
        return self.force_reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def force_reset(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Start new episodes in masked arenas; return fresh ``(obs, priv)`` for all."""
        if bool(mask.any()):
            self._reset_envs(mask)
        if self._dense:
            self._phi = self._potential()
        self._obs, self._priv = self._observe()
        return self._obs, self._priv

    def _reset_envs(self, mask: torch.Tensor) -> None:
        """Start a new episode in every arena where ``mask`` is true."""
        s, cfg, dev = self.state, self.cfg, self.device
        idx = mask.nonzero().squeeze(1)
        k = len(idx)
        # 1. a random map from the pool
        self.map_idx[idx] = torch.randint(len(self.maps), (k,), generator=self.gen, device=dev)
        s.walls[idx] = self.maps[self.map_idx[idx]]
        # 2. start poses: from the reset hook (curriculum) if set, else the fair mirrored spawn
        sample: ResetSample | None = None
        if self.reset_fn is not None:
            sample = self.reset_fn(s.walls[idx], cfg, self.gen)
            if sample.map_idx is not None:  # the hook's start state lives on another map
                moved = sample.map_idx >= 0
                self.map_idx[idx[moved]] = sample.map_idx[moved]
                s.walls[idx[moved]] = self.maps[sample.map_idx[moved]]
            pos, heading = sample.pos, sample.heading
        else:
            pos, heading = sample_spawns(s.walls[idx], cfg, self.gen)
        s.pos[idx] = pos
        s.prev_pos[idx] = pos
        s.heading[idx] = heading
        # 3. clear motion, reloads, shells and counters; full health; idle action history
        for name in ("turret_rel", "lin_vel", "yaw_vel", "reload", "shell_age"):
            getattr(s, name)[idx] = 0.0
        if sample is not None:
            s.turret_rel[idx] = sample.turret
        for name in ("shots", "shell_bounces", "t"):
            getattr(s, name)[idx] = 0
        s.shell_active[idx] = False
        s.shell_unseen[idx] = False
        s.hp[idx] = cfg.max_hp
        s.action_hist[idx] = 0
        s.action_hist[idx, :, :, :3] = 1  # the idle action (1, 1, 1, 0)
        self._dealt[idx] = 0
        self._self_hits[idx] = 0
        # 4. domain randomization: speed, yaw and slew multipliers in 1 +- dr_dyn_frac, and an
        #    action delay of 0..dr_max_delay control steps (evaluation can override both)
        scale = torch.ones(k, 2, 3, device=dev)
        delay = torch.zeros(k, 2, dtype=torch.long, device=dev)
        if self._dr:
            spread = cfg.dr_dyn_frac
            scale = 1 + (torch.rand(k, 2, 3, generator=self.gen, device=dev) * 2 - 1) * spread
            delay = torch.randint(0, cfg.dr_max_delay + 1, (k, 2), generator=self.gen, device=dev)
        if self._dyn_range is not None:
            lo, hi = self._dyn_range
            scale[..., 0] = lo + (hi - lo) * torch.rand(k, 2, generator=self.gen, device=dev)
        if self._delay is not None:
            delay[:] = self._delay
        s.dyn_scale[idx] = scale
        s.delay[idx] = delay.clamp(max=cfg.max_delay)
        if self._pos_hist is not None:
            self._pos_hist[idx] = pos.unsqueeze(1)
        # 5. the rest of the hook's start state: region id, HP, reloads, shells in flight
        self.start_config[idx] = -1
        if sample is not None:
            if sample.config is not None:
                self.start_config[idx] = sample.config
            if sample.hp is not None:
                s.hp[idx] = sample.hp
            if sample.reload is not None:
                s.reload[idx] = sample.reload
            self._inject_shells(idx, sample)  # last: the resets above clear all shells

    def _inject_shells(self, idx: torch.Tensor, sample: ResetSample) -> None:
        """Put the sample's shell in flight in arenas ``idx`` where ``sample.shell_on``.

        By default side 1 fired it at side 0 (a dodge drill); ``shell_side`` = 0 makes it the
        learner's own shell. With ``shell_count`` n > 1 the shell is the centre of a whole
        volley: n shells ``volley_spread_deg`` apart in slots 0..n-1, fanned as
        ``physics._fire_volley`` fans them, and the shooter gets a volley's reload.
        """
        if sample.shell_on is None or sample.shell_pos is None or sample.shell_vel is None:
            return
        on = sample.shell_on
        if not bool(on.any()):
            return
        cfg, s, envs = self.cfg, self.state, idx[on]
        ones = torch.ones(len(envs), dtype=torch.long, device=envs.device)
        side = sample.shell_side[on] if sample.shell_side is not None else ones
        count = sample.shell_count[on] if sample.shell_count is not None else ones
        count = count.clamp(1, cfg.max_shells)
        pos, vel = sample.shell_pos[on], sample.shell_vel[on]
        # Fill slot 0, 1, ... of every volley that large; shell `slot` turns
        # (slot - (count - 1) / 2) spreads away from the centre shell's velocity.
        for slot in range(int(count.max())):
            use = count > slot
            env, shooter, v = envs[use], side[use], vel[use]
            turn = (slot - (count[use].float() - 1) / 2) * math.radians(cfg.volley_spread_deg)
            cos_t, sin_t = torch.cos(turn), torch.sin(turn)
            s.shell_active[env, shooter, slot] = True
            s.shell_pos[env, shooter, slot] = pos[use]
            rotated = torch.stack([cos_t * v[:, 0] - sin_t * v[:, 1],
                                   sin_t * v[:, 0] + cos_t * v[:, 1]], dim=-1)
            s.shell_vel[env, shooter, slot] = rotated
            s.shell_bounces[env, shooter, slot] = 0
            s.shell_age[env, shooter, slot] = 0.0
            s.shell_unseen[env, shooter, slot] = False
        # reload after a volley: linear from reload_time (1 shell) to volley_cooldown (full)
        step = (cfg.volley_cooldown - cfg.reload_time) / max(1, cfg.volley_max - 1)
        s.reload[envs, side] = cfg.reload_time + (count - 1).float() * step
        s.shots[envs, side] += count

    def set_eval_dynamics(
        self,
        dyn_range: tuple[float, float] | None = None,
        lidar_noise: float | None = None,
        delay: int | None = None,
        dr: bool | None = None,
    ) -> None:
        """Override dynamics for evaluation; takes effect at the next resets.

        Args:
            dyn_range: Draw each tank's speed multiplier uniformly from this range.
            lidar_noise: Lidar noise std (None: the config's, if domain randomization is on).
            delay: Fixed action delay in control steps for every tank.
            dr: Turn domain randomization on or off (None keeps the current setting).
        """
        self._dyn_range = dyn_range
        self._noise = lidar_noise
        self._delay = delay
        if dr is not None:
            self._dr = dr

    # ------------------------------------------------------------------ stepping
    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Sense (line of sight, lidar) and build ``(obs, priv)`` for the current state."""
        # lidar noise: the evaluation override if set, else the config's under domain randomization
        noise: float
        if self._noise is not None:
            noise = self._noise
        elif self._dr:
            noise = self.cfg.dr_lidar_noise
        else:
            noise = 0.0
        los = line_of_sight(self.state, self.cfg)
        lidar = cast_lidar(self.state, self.cfg, noise, self.gen)
        return build_obs(self.state, self.cfg, lidar, los)

    def step(self, actions: torch.Tensor) -> StepResult:
        """Advance every game by one control step (``action_repeat`` physics steps).

        Args:
            actions: Long ``[N, 2, 4]``: (drive, turn, turret, fire) for each tank.

        Returns:
            StepResult: next observations, rewards ``[N, 2]``, done flags, and the stats of
            the episodes that just ended (those games are already reset).
        """
        s, cfg = self.state, self.cfg
        # 1. action delay: push the new actions into the history; each tank executes the
        #    action from `delay` control steps ago
        s.action_hist.copy_(torch.cat([actions.unsqueeze(2), s.action_hist[:, :, :-1]], dim=2))
        gather_idx = s.delay.view(-1, 2, 1, 1).expand(-1, 2, 1, 4)
        executed = s.action_hist.gather(2, gather_idx).squeeze(2)
        # 2. physics substeps: drive, move, collide, fly shells. Tanks fire only on the first
        #    substep; shells fired without line of sight (checked once, here) count as unseen.
        los = line_of_sight(s, cfg)
        ev = ShellEvents.zeros(self.num_envs, self.device)
        for sub in range(cfg.action_repeat):
            apply_actions(s, executed, cfg, cfg.dt, allow_fire=(sub == 0), los=los)
            integrate(s, cfg, cfg.dt)
            resolve_collisions(s, cfg)
            ev.add_(step_shells(s, cfg, cfg.dt))
        s.t.add_(1)
        # 3. safe zone: tanks outside the shrinking square lose 1 HP every zone_tick steps
        zone = torch.zeros_like(ev.damage)
        if cfg.safe_zone:
            zone = self._zone_damage()
            ev.damage.add_(zone)
            s.hp.sub_(zone).clamp_(min=0)
        self._dealt.add_(ev.dealt)
        self._self_hits.add_(ev.self_hit)
        if self._pos_hist is not None:
            self._pos_hist.copy_(torch.cat([s.pos.unsqueeze(1), self._pos_hist[:, :-1]], dim=1))
        # 4. episode end: a tank died or time ran out; a lone survivor wins (-1: draw)
        alive = s.alive
        died = ~alive
        done = died.any(-1) | (s.t >= cfg.max_steps)
        winner = torch.full_like(s.t, -1)
        winner = torch.where(alive[:, 0] & died[:, 1], torch.zeros_like(winner), winner)
        winner = torch.where(alive[:, 1] & died[:, 0], torch.ones_like(winner), winner)
        # 5. rewards: win/loss and hit shaping, plus the optional potential-based shaping
        #    F = gamma * phi(s') - phi(s) with phi = 0 after the end, minus the enemy's F
        reward = compute_rewards(ev, winner, done, cfg.hit_reward * self.shaping_weight)
        if self._dense:
            zero = torch.zeros_like(self._phi)
            phi_next = torch.where(done.unsqueeze(1), zero, self._potential())
            shaping = cfg.dense_gamma * phi_next - self._phi
            reward = reward + shaping - shaping.flip(1)  # zero-sum potential-based shaping
        # 6. stats of the episodes that just ended (copied before the resets below)
        killed = died & (ev.damage > 0)
        episode = EpisodeStats(
            winner=winner,
            length=s.t.clone(),
            shots=s.shots.clone(),
            dealt=self._dealt.clone(),
            self_hits=self._self_hits.clone(),
            ricochet_kill=(killed & (ev.ricochet_dmg > 0)).any(-1),
            unseen_kill=(killed & (ev.unseen_dmg > 0)).any(-1),
            map_idx=self.map_idx.clone(),
            start_config=self.start_config.clone(),
        )
        if self.record_events and bool(done.any()):
            self._record(done, killed, ev, zone)
        # 7. start the next episode where this one ended, then observe
        if bool(done.any()):
            self._reset_envs(done)
        if self._dense:
            self._phi = self._potential()
        self._obs, self._priv = self._observe()
        return StepResult(self._obs, self._priv, reward, done, episode)

    def _potential(self) -> torch.Tensor:
        """Shaping potential per tank ``[N, 2]`` (Ng et al., 1999): aim quality at a
        visible enemy, minus being outside the safe zone.

        phi = dense_aim * max(0, cos(aim error)) * visible - dense_zone * outside
        """
        s, cfg = self.state, self.cfg
        phi = torch.zeros_like(self._phi)
        if cfg.dense_aim > 0:
            to_enemy = s.pos.flip(1) - s.pos
            bearing = torch.atan2(to_enemy[..., 1], to_enemy[..., 0])
            # err - pi is the gun's angle error to the enemy, wrapped to [-pi, pi)
            err = torch.remainder(bearing - s.heading - s.turret_rel + math.pi, 2 * math.pi)
            aim = torch.cos(err - math.pi).clamp(min=0.0)
            phi = phi + cfg.dense_aim * aim * line_of_sight(s, cfg).unsqueeze(1).float()
        if cfg.dense_zone > 0 and cfg.safe_zone:
            half = self.zone_half().unsqueeze(1).unsqueeze(-1)
            outside = ((s.pos - cfg.grid_size / 2.0).abs() > half).any(-1)
            phi = phi - cfg.dense_zone * outside.float()
        return phi

    def zone_half(self) -> torch.Tensor:
        """Current safe-zone half-size per arena ``[N]`` (metres, centred square).

        It shrinks linearly from the whole map at ``zone_start`` to ``zone_final_half`` at
        ``max_steps``.
        """
        cfg = self.cfg
        full_half = cfg.grid_size / 2.0
        span = max(1, cfg.max_steps - cfg.zone_start)
        fraction = ((self.state.t - cfg.zone_start).float() / span).clamp(0.0, 1.0)
        return full_half - (full_half - cfg.zone_final_half) * fraction

    def _zone_damage(self) -> torch.Tensor:
        """1 HP of damage ``[N, 2]`` to living tanks outside the zone on a tick step."""
        s, cfg = self.state, self.cfg
        centre = cfg.grid_size / 2.0
        half = self.zone_half().unsqueeze(1)
        outside = ((s.pos - centre).abs() > half.unsqueeze(-1)).any(-1)
        tick = (s.t > cfg.zone_start) & (s.t % cfg.zone_tick == 0)
        return (outside & tick.unsqueeze(1) & s.alive).long()

    def _record(self, done: torch.Tensor, killed: torch.Tensor, ev: ShellEvents,
                zone: torch.Tensor) -> None:
        """Log one event per tank killed in the games that just ended (``self.events``)."""
        s = self.state
        assert self._pos_hist is not None
        for env in done.nonzero().squeeze(1).tolist():
            for victim in (0, 1):
                if not bool(killed[env, victim]):
                    continue
                # a self-kill: its own shells hit it and the enemy's dealt nothing
                own = int(ev.self_hit[env, victim]) > 0 and int(ev.dealt[env, 1 - victim]) == 0
                by_zone = int(zone[env, victim]) > 0 and int(ev.damage[env, victim]) == int(
                    zone[env, victim])
                # distance moved over the last 45 steps (a stuck tank barely moves)
                disp = (self._pos_hist[env, 0, victim] - self._pos_hist[env, -1, victim]).norm()
                self.events.append({
                    "env": env, "t": int(s.t[env]), "victim": victim,
                    "killer": victim if own else 1 - victim,
                    "ricochet": bool(ev.ricochet_dmg[env, victim] > 0),
                    "unseen": bool(ev.unseen_dmg[env, victim] > 0),
                    "zone": by_zone,
                    "victim_pos": s.pos[env, victim].tolist(),
                    "victim_disp_45": float(disp),
                    "map_idx": int(self.map_idx[env]),
                })

    # ------------------------------------------------------------------ rendering
    def render_state(self, i: int) -> dict[str, Any]:
        """JSON-safe snapshot of arena ``i`` for the web client and replays."""
        s = self.state
        los = bool(line_of_sight(s, self.cfg)[i])
        tanks: list[dict[str, Any]] = []
        for k in (0, 1):  # tank index
            turret = math.remainder(float(s.heading[i, k] + s.turret_rel[i, k]), 2 * math.pi)
            tanks.append({
                "pos": _rounded(s.pos[i, k].tolist(), 4),
                "heading": round(float(s.heading[i, k]), 4),
                "turret": round(turret, 4),
                "hp": int(s.hp[i, k]),
                "reload": round(float(s.reload[i, k]) / self.cfg.reload_time, 3),
                "alive": bool(s.hp[i, k] > 0),
            })
        active = s.shell_active[i]
        # id: the shell's slot (owner-major); age resets when a slot fires again, so the
        # client can tell a new shell from the one it is drawing between frames
        shells: list[dict[str, Any]] = []
        for owner in (0, 1):
            for slot in range(self.cfg.max_shells):
                if not bool(active[owner, slot]):
                    continue
                shells.append({
                    "id": owner * self.cfg.max_shells + slot,
                    "pos": _rounded(s.shell_pos[i, owner, slot].tolist(), 3),
                    "owner": owner,
                    "vel": _rounded(s.shell_vel[i, owner, slot].tolist(), 3),
                    "bounces": int(s.shell_bounces[i, owner, slot]),
                    "age": round(float(s.shell_age[i, owner, slot]), 3),
                })
        return {
            "walls": s.walls[i].int().tolist(),
            "tanks": tanks,
            "shells": shells,
            "t": int(s.t[i]),
            "visible": los,
        }
