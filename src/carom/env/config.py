"""Environment constants for the tank duel (design doc section 5)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class EnvConfig:
    """Immutable game and simulation constants.

    Distances are metres, angles radians, times seconds. Defaults are the
    values fixed in the design doc; experiments may override them.
    """

    grid_size: int = 16  # map width in 1 m cells
    tank_radius: float = 0.35
    max_speed: float = 2.0  # m/s forward
    reverse_frac: float = 0.5  # reverse speed as a share of max_speed
    max_yaw_rate: float = 2.5  # rad/s
    lin_accel: float = 4.0  # m/s^2
    yaw_accel: float = 10.0  # rad/s^2
    turret_slew: float = 3.0  # rad/s relative to the hull
    max_hp: int = 3  # hit points; a shell hit costs 1
    shell_speed: float = 6.0  # m/s
    shell_max_bounces: int = 1  # wall bounces a shell survives
    shell_lifetime: float = 2.5
    max_shells: int = 3  # shells in flight per tank (shell slots)
    reload_time: float = 0.5
    physics_hz: int = 30
    action_repeat: int = 2  # physics steps per control step (control at 15 Hz)
    max_steps: int = 900  # control steps per episode (60 s)
    lidar_beams: int = 32
    lidar_range: float = 10.0
    lidar_step: float = 0.2  # spacing of the wall samples along a beam
    los_step: float = 0.25  # spacing of the line-of-sight samples
    shell_obs_range: float = 8.0  # shells farther away are left out of the observation
    spawn_min_dist: float = 6.0  # minimum distance between spawns, when the map allows it
    hit_reward: float = 0.2  # zero-sum shaping per hit (scaled by TankArena.shaping_weight)
    dr_enabled: bool = True  # domain randomization
    dr_dyn_frac: float = 0.15  # speed, yaw and slew multipliers drawn from 1 +- this
    dr_lidar_noise: float = 0.02  # lidar noise std (normalised distance)
    dr_max_delay: int = 1  # action delay drawn from 0..this control steps
    max_delay: int = 2  # longest action delay the action history holds
    safe_zone: bool = True  # anti-stalemate zone (design doc section 15; see docs/iterations.md)
    zone_start: int = 600  # control step when the zone starts shrinking (40 s)
    zone_final_half: float = 2.0  # half-size of the final square (4 m wide) at max_steps
    zone_tick: int = 30  # steps between 1-HP damage ticks outside the zone
    dense_aim: float = 0.0  # potential weight: turret aimed at a visible enemy ("dense" reward)
    dense_zone: float = 0.0  # potential weight: being outside the shrinking safe zone
    dense_gamma: float = 0.995  # discount used for potential-based shaping (matches PPO)
    volley_max: int = 1  # shells per trigger pull (1 = classic rules; Arena rules: 5)
    volley_cooldown: float = 3.0  # reload after a full volley; 1 shell keeps reload_time
    volley_spread_deg: float = 6.0  # angle between neighbouring shells of a volley
    fog_of_war: bool = True  # False: the enemy is always observed (Arena rules, as in the video)
    ballistic_sight: bool = False  # add bank-shot features to the observation (Arena rules)
    sight_horizon: float = 2.0  # seconds of shell flight the sight traces
    n_tanks: int = 2  # tanks per arena (Arena v2: a seven-tank free-for-all)
    items: bool = False  # power-ups on the field (Arena v2)
    respawn_steps: int = 0  # control steps a dead tank waits before respawning (0: never)
    kill_points: float = 1.0  # deathmatch points per kill (Arena v2: most points wins)
    self_kill_points: float = -1.0  # points for killing yourself

    @property
    def dt(self) -> float:
        """Physics time step in seconds."""
        return 1.0 / self.physics_hz


def arena_config(base: EnvConfig | None = None) -> EnvConfig:
    """Arena rules for the showcase tanks (design doc section 18): volleys of 1-5 shells
    (a full volley reloads in 3 s), bullets that bounce up to 5 times and live 5 s, and
    full information, like the reference video. Research runs keep the classic rules."""
    return replace(base if base is not None else EnvConfig(), volley_max=5, volley_cooldown=3.0,
                   shell_max_bounces=5, shell_lifetime=5.0, max_shells=10, fog_of_war=False,
                   shell_obs_range=24.0, ballistic_sight=True)


def arena2_config(base: EnvConfig | None = None) -> EnvConfig:
    """Arena rules v2 (plan/2026-11-30-arena-v2.md): the Arena volleys on 33 m brawl mazes
    (``env/brawl_maps.py``), snappy tanks (full speed in 0.13 s instead of 0.5 s), seven
    tanks per match with respawns after 3 s, 2 HP (two hits kill), kills as points, and
    power-ups."""
    a = arena_config(base)
    per_second = a.physics_hz / a.action_repeat
    return replace(a, grid_size=33, n_tanks=7, items=True, safe_zone=False, max_hp=2,
                   max_speed=2.6, reverse_frac=0.7, max_yaw_rate=3.6, lin_accel=20.0,
                   yaw_accel=40.0, turret_slew=4.0, spawn_min_dist=4.0,
                   respawn_steps=round(3.0 * per_second), max_steps=round(120 * per_second))
