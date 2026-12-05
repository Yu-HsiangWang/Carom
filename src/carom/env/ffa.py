"""Free-for-all showcase arena for the web app: one map, 3-6 tanks, last tank standing or a
timed deathmatch with respawns (design doc section 17).

Every agent type speaks the 1v1 interface, so each tank acts through a *duel view*: itself
plus its nearest visible enemy (or the nearest enemy, masked), with the nearest hostile shells
in the enemy's shell slots. Lidar sees every tank. The duel physics is reused; only multi-tank
collisions and shell hits are generalised here. The Arena rules v1 deathmatch table in
docs/evaluation.md §3 comes from this mode (``eval/deathmatch.py``).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from carom.env.actions import IDLE_ACTION
from carom.env.config import EnvConfig
from carom.env.obs import build_obs, obs_layout
from carom.env.physics import (
    _push_out_of_walls,
    _segment_hits,
    apply_actions,
    cell_is_wall,
    integrate,
)
from carom.env.state import ArenaState

# Per-tank state copied into a duel view, and the per-tank shell state.
_DUEL_FIELDS = ("pos", "prev_pos", "heading", "turret_rel", "lin_vel", "yaw_vel", "hp",
                "reload", "shots", "dyn_scale", "delay")
_SHELL_FIELDS = ("shell_pos", "shell_vel", "shell_active", "shell_bounces", "shell_age",
                 "shell_unseen")


@dataclass(frozen=True)
class DeathmatchConfig:
    """Timed deathmatch: dead tanks respawn; the clock, not survival, ends the match."""

    match_steps: int = 2700  # 3:00 at 15 control steps per second
    respawn_delay: int = 75  # 5 s
    respawn_min_dist: float = 4.0  # metres from every living tank


@dataclass
class FFAStep:
    """Outcome of one control step (``feed``: deaths that happened during it;
    ``ricochet_kills``: kills by shells that had bounced off a wall, per tank)."""

    done: bool
    winner: int | None
    alive: list[bool]
    kills: list[int]
    t: int
    deaths: list[int] = field(default_factory=list)
    feed: list[dict[str, Any]] = field(default_factory=list)
    ricochet_kills: list[int] = field(default_factory=list)


class DuelView:
    """The TankArena-like object controllers see: a two-tank state (side 0 = me)."""

    def __init__(self, state: ArenaState, cfg: EnvConfig, zone_half: float) -> None:
        self.state, self.cfg, self.layout = state, cfg, obs_layout(cfg)
        self.device = state.pos.device
        self._zone = zone_half

    def zone_half(self) -> torch.Tensor:
        """Safe-zone half-size ``[1]``."""
        return torch.tensor([self._zone], device=self.device)


def _rounded(values: list[float], digits: int) -> list[float]:
    """Each value rounded to ``digits`` decimals (for the JSON snapshot)."""
    rounded = []
    for v in values:
        rounded.append(round(v, digits))
    return rounded


def _draw_spaced_cells(rng: np.random.Generator, free: np.ndarray, n: int,
                       min_d: float) -> np.ndarray | None:
    """Up to 300 random draws of ``n`` distinct cells from ``free``: the first draw whose
    cells are all at least ``min_d`` apart, or None."""
    for _ in range(300):
        pick = free[rng.choice(len(free), n, replace=False)]
        d = np.linalg.norm(pick[:, None] - pick[None], axis=-1) + np.eye(n) * 99
        if d.min() >= min_d:
            return pick
    return None


class FFAArena:
    """Single-arena free-for-all for ``n_tanks`` tanks (no domain randomisation).

    Args:
        cfg: Environment rules; domain randomisation is turned off, and so is the safe zone
            in a deathmatch.
        map_grid: Wall grid ``[G, G]``.
        n_tanks: Number of tanks T.
        seed: Seed of the NumPy generator for spawns, respawns and headings.
        device: Torch device.
        deathmatch: Timed deathmatch settings; None plays last tank standing.
    """

    def __init__(self, cfg: EnvConfig, map_grid: torch.Tensor, n_tanks: int, seed: int = 0,
                 device: str = "cpu", deathmatch: DeathmatchConfig | None = None) -> None:
        self.dm = deathmatch  # no shrinking zone in a deathmatch: kills are the objective
        self.cfg = replace(cfg, dr_enabled=False, safe_zone=cfg.safe_zone and deathmatch is None)
        self.T = n_tanks
        self.layout = obs_layout(self.cfg)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.walls = map_grid.to(self.device).bool().unsqueeze(0)
        self.state = ArenaState.allocate(1, self.cfg, self.device, n_tanks=n_tanks)
        self.decide_ms = [0.0] * n_tanks  # each controller's latest decision time
        self._scores_reset()

    def _scores_reset(self) -> None:
        """Zero the scoreboard, the kill feed and the respawn bookkeeping."""
        self.kills = [0] * self.T
        self.deaths = [0] * self.T
        self.ricochet_kills = [0] * self.T
        self.feed: list[dict[str, Any]] = []
        self._step_feed: list[dict[str, Any]] = []
        self.respawn_at: list[int | None] = [None] * self.T  # control step of the respawn
        self.spawn_t = [0] * self.T  # control step of each tank's latest (re)spawn
        self.starts = [True] * self.T  # the next decision starts a new life

    # ------------------------------------------------------------------ episode
    def reset(self) -> None:
        """New episode: spread tanks over free cells at least ~4 m apart."""
        s = self.state
        fresh = ArenaState.allocate(1, self.cfg, self.device, n_tanks=self.T)
        for name in fresh.tensor_fields():
            getattr(s, name).copy_(getattr(fresh, name))
        s.walls.copy_(self.walls)
        # Random distinct free cells: up to 300 draws at each minimum gap, relaxed from 5 m
        # down to 0 m (which every draw passes).
        free = np.argwhere(~self.walls[0].cpu().numpy()) + 0.5
        for min_d in (5.0, 4.0, 3.0, 2.0, 0.0):
            pick = _draw_spaced_cells(self.rng, free, self.T, min_d)
            if pick is not None:
                break
        s.pos[0] = torch.tensor(pick, dtype=torch.float32)
        s.prev_pos.copy_(s.pos)
        s.heading[0] = torch.tensor(self.rng.uniform(-math.pi, math.pi, self.T),
                                    dtype=torch.float32)
        self._scores_reset()

    def zone_half(self) -> float:
        """Current safe-zone half-size (metres): the whole map until ``zone_start``, then
        shrinking linearly to ``zone_final_half`` at ``max_steps`` (whole map in a deathmatch)."""
        cfg = self.cfg
        g = cfg.grid_size / 2.0
        if self.dm is not None:
            return g
        span = max(1, cfg.max_steps - cfg.zone_start)
        fraction = min(1.0, max(0.0, (int(self.state.t[0]) - cfg.zone_start) / span))
        return g - (g - cfg.zone_final_half) * fraction

    # ------------------------------------------------------------------ sensing
    def _alive(self) -> torch.Tensor:
        """Bool ``[T]``: tank has HP left."""
        return self.state.hp[0] > 0

    def los_matrix(self) -> torch.Tensor:
        """Bool ``[T, T]``: clear line of sight between tank centres."""
        p = self.state.pos[0]
        # m evenly spaced samples on every centre-to-centre segment (at most ``los_step``
        # apart, even across the map diagonal); the line is clear if none is in a wall.
        m = math.ceil(self.cfg.grid_size * math.sqrt(2.0) / self.cfg.los_step)
        fraction = torch.arange(1, m + 1, dtype=torch.float32, device=self.device) / (m + 1)
        delta = p[None, :, None, :] - p[:, None, None, :]
        pts = p[:, None, None, :] + fraction[None, None, :, None] * delta
        blocked = cell_is_wall(self.walls, pts[..., 0].unsqueeze(0), pts[..., 1].unsqueeze(0))
        return ~blocked[0].any(-1)

    def _lidar(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Lidar of tank ``i`` against walls and every other living tank: distance per beam
        ``[B]`` as a fraction of the range, and whether a tank is what the beam hits."""
        cfg, s = self.cfg, self.state
        b = cfg.lidar_beams
        # 1. beams evenly spaced around the hull, marched to the first wall cell
        ang = s.heading[0, i] + 2 * math.pi * torch.arange(b, device=self.device) / b
        dirs = torch.stack([torch.cos(ang), torch.sin(ang)], -1)  # [B, 2]
        m = math.ceil(cfg.lidar_range / cfg.lidar_step)
        d = cfg.lidar_step * torch.arange(1, m + 1, dtype=torch.float32, device=self.device)
        pts = s.pos[0, i] + d[None, :, None] * dirs[:, None, :]  # [B, M, 2]
        wall = cell_is_wall(self.walls, pts[..., 0].unsqueeze(0), pts[..., 1].unsqueeze(0))[0]
        first = wall.float().argmax(-1)
        wall_d = torch.where(wall.any(-1), d[first] - 0.5 * cfg.lidar_step,
                             torch.full((b,), cfg.lidar_range, device=self.device))
        # 2. where each beam enters the circle of another living tank
        tank_d = torch.full((b,), math.inf, device=self.device)
        r2 = cfg.tank_radius**2
        for j in range(self.T):
            if j == i or not bool(self._alive()[j]):
                continue
            rel = s.pos[0, j] - s.pos[0, i]
            along = dirs @ rel
            perp2 = rel.dot(rel) - along**2
            hit = (along > 0) & (perp2 < r2)
            dj = along - torch.sqrt((r2 - perp2).clamp(min=0))
            tank_d = torch.minimum(tank_d, torch.where(hit, dj, torch.full_like(dj, math.inf)))
        # 3. the nearer of the two
        dist = torch.minimum(wall_d, tank_d) / cfg.lidar_range
        return dist.clamp(0, 1), (tank_d < wall_d).float()

    def _enemy_of(self, i: int, los: torch.Tensor) -> tuple[int, bool]:
        """Tank ``i``'s duel opponent and whether ``i`` sees it: the nearest living enemy in
        line of sight (any living enemy without fog of war), else the nearest living enemy;
        dead enemies count only when nobody else is alive."""
        alive, p = self._alive(), self.state.pos[0]
        # 1. the candidates: the other living tanks, or all other tanks when none of them lives
        living: list[int] = []
        everyone_else: list[int] = []
        for j in range(self.T):
            if j == i:
                continue
            everyone_else.append(j)
            if bool(alive[j]):
                living.append(j)
        others = living
        if not living:
            others = everyone_else
        # 2. their distances, and the ones tank i can see (all of them without fog of war)
        dist = {}
        for j in others:
            dist[j] = float((p[j] - p[i]).norm())
        visible = []
        for j in others:
            if bool(los[i, j]) or not self.cfg.fog_of_war:
                visible.append(j)
        # 3. the nearest visible candidate, else the nearest candidate (the first one on a tie)
        pool = visible or others
        e = pool[0]
        for j in pool:
            if dist[j] < dist[e]:
                e = j
        return e, bool(visible)

    def duel_state(self, i: int, los: torch.Tensor | None = None) -> tuple[ArenaState, bool]:
        """Two-tank state for tank ``i`` and its chosen enemy; also whether it is seen."""
        los = self.los_matrix() if los is None else los
        e, seen = self._enemy_of(i, los)
        s = self.state
        v = ArenaState.allocate(1, self.cfg, self.device)
        v.walls.copy_(s.walls)
        v.t.copy_(s.t)
        if self.dm is not None:  # each life looks like a fresh duel episode to the policy
            v.t[0] = min(int(s.t[0]) - self.spawn_t[i], self.cfg.max_steps - 1)
        # 1. me on side 0 with my shells, the enemy on side 1
        for name in _DUEL_FIELDS:
            getattr(v, name)[0, 0] = getattr(s, name)[0, i]
            getattr(v, name)[0, 1] = getattr(s, name)[0, e]
        for name in _SHELL_FIELDS:
            getattr(v, name)[0, 0] = getattr(s, name)[0, i]
        # 2. the enemy's shell slots hold every other tank's shells, nearest to me first
        hostile: list[tuple[float, int, int]] = []  # (distance to me, owner, shell slot)
        for o in range(self.T):
            if o == i:
                continue
            for k in range(self.cfg.max_shells):
                if bool(s.shell_active[0, o, k]):
                    hostile.append((float((s.shell_pos[0, o, k] - s.pos[0, i]).norm()), o, k))
        nearest = sorted(hostile)[: self.cfg.max_shells]
        for slot in range(len(nearest)):
            _, o, k = nearest[slot]
            for name in _SHELL_FIELDS:
                getattr(v, name)[0, 1, slot] = getattr(s, name)[0, o, k]
        return v, seen

    def act_all(self, controllers: list[Any]) -> torch.Tensor:
        """Ask every controller for an action through its tank's duel view."""
        out = torch.tensor([IDLE_ACTION] * self.T, dtype=torch.long, device=self.device)
        los = self.los_matrix()
        zone = self.zone_half()
        for i, ctrl in enumerate(controllers):
            self.decide_ms[i] = 0.0
            if not bool(self._alive()[i]):
                continue
            # The duel view and its observation (side 1 of the lidar is unused), then the
            # controller's decision, timed on its own.
            v, seen = self.duel_state(i, los)
            dist, is_tank = self._lidar(i)
            lidar = (torch.stack([dist, torch.zeros_like(dist)])[None],
                     torch.stack([is_tank, torch.zeros_like(is_tank)])[None])
            obs, priv = build_obs(v, self.cfg, lidar, torch.tensor([seen], device=self.device))
            starts = torch.tensor([self.starts[i]], device=self.device)
            t0 = time.perf_counter()
            out[i] = ctrl.act(DuelView(v, self.cfg, zone), 0, obs[:, 0], priv[:, 0], starts)[0]
            self.decide_ms[i] = 1000 * (time.perf_counter() - t0)  # the decision itself
            self.starts[i] = False
        return out

    # ------------------------------------------------------------------ physics
    def _separate(self) -> None:
        """Push overlapping living tanks apart, pair by pair (half the overlap each)."""
        p, r, alive = self.state.pos[0], self.cfg.tank_radius, self._alive()
        for a in range(self.T):
            for b in range(a + 1, self.T):
                if not (bool(alive[a]) and bool(alive[b])):
                    continue
                delta = p[b] - p[a]
                dist = float(delta.norm())
                overlap = 2 * r - dist
                if overlap > 0:
                    n = delta / dist if dist > 1e-6 else torch.tensor([1.0, 0.0])
                    p[a] -= 0.5 * overlap * n
                    p[b] += 0.5 * overlap * n

    def _shells(self) -> None:
        """Move every shell one physics step: tank hits (1 HP each), wall bounces, expiry."""
        s, cfg, dt = self.state, self.cfg, self.cfg.dt
        active = s.shell_active[0].clone()
        prev, new = s.shell_pos[0], s.shell_pos[0] + s.shell_vel[0] * dt
        # 1. the first living tank along each shell's path (its own tank only after a bounce)
        owner = torch.arange(self.T, device=self.device).view(self.T, 1)
        best_u = torch.full(active.shape, 2.0, device=self.device)
        target = torch.full(active.shape, -1, dtype=torch.long, device=self.device)
        alive = self._alive()
        for j in range(self.T):
            if not bool(alive[j]):
                continue
            hit, u = _segment_hits(prev, new, s.pos[0, j].view(1, 1, 2), self.cfg.tank_radius)
            ok = hit & active & ((owner != j) | (s.shell_bounces[0] >= 1)) & (u < best_u)
            best_u = torch.where(ok, u, best_u)
            target = torch.where(ok, torch.full_like(target, j), target)
        # 2. each hit costs 1 HP; the shell that takes a tank's last HP gives its owner the
        #    kill (nobody gets a self-kill)
        for o, k in (target >= 0).nonzero().tolist():
            j = int(target[o, k])
            was_alive = int(s.hp[0, j]) > 0
            s.hp[0, j] -= 1
            if was_alive and int(s.hp[0, j]) <= 0:
                self._death(j, o if o != j else None, int(s.shell_bounces[0, o, k]) >= 1)
        active &= target < 0
        # 3. wall bounces: flip vx if moving along x alone hits the wall, vy if moving along
        #    y alone does, both at a corner
        walls = self.walls
        in_wall = cell_is_wall(walls, new[..., 0][None], new[..., 1][None])[0] & active
        wx = cell_is_wall(walls, new[..., 0][None], prev[..., 1][None])[0]
        wy = cell_is_wall(walls, prev[..., 0][None], new[..., 1][None])[0]
        corner = ~wx & ~wy
        sign = torch.stack([1.0 - 2.0 * (in_wall & (wx | corner)).float(),
                            1.0 - 2.0 * (in_wall & (wy | corner)).float()], -1)
        s.shell_vel[0] *= sign
        s.shell_bounces[0] += in_wall.long()
        s.shell_pos[0] = torch.where((in_wall | ~active).unsqueeze(-1), prev, new)
        s.shell_age[0] += dt * active.float()
        # 4. expiry: too many bounces or too old
        active &= s.shell_bounces[0] <= cfg.shell_max_bounces
        active &= s.shell_age[0] <= cfg.shell_lifetime
        s.shell_active[0] = active
        s.hp.clamp_(min=0)

    def _death(self, victim: int, killer: int | None, bounced: bool = False) -> None:
        """Score a death (``killer`` None: nobody's kill) and add it to the kill feed."""
        ricochet = bounced and killer is not None
        if killer is not None:
            self.kills[killer] += 1
            self.ricochet_kills[killer] += int(ricochet)
        self.deaths[victim] += 1
        event = {"t": int(self.state.t[0]), "killer": killer, "victim": victim,
                 "ricochet": ricochet}
        self.feed.append(event)
        self._step_feed.append(event)

    def _respawn(self, i: int) -> None:
        """Bring tank ``i`` back at a random free cell far from every living tank."""
        s = self.state
        # A random free cell at least ``respawn_min_dist`` from every living tank, else the
        # free cell farthest from them.
        free = np.argwhere(~self.walls[0].cpu().numpy()) + 0.5
        living = s.pos[0, self._alive()].cpu().numpy()
        gap = (np.linalg.norm(free[:, None] - living[None], axis=-1).min(1) if len(living)
               else np.full(len(free), np.inf))
        ok = np.flatnonzero(gap >= self.dm.respawn_min_dist) if self.dm else np.arange(0)
        cell = free[self.rng.choice(ok)] if len(ok) else free[int(np.argmax(gap))]
        s.pos[0, i] = torch.tensor(cell, dtype=torch.float32)
        s.prev_pos[0, i] = s.pos[0, i]
        s.heading[0, i] = float(self.rng.uniform(-math.pi, math.pi))
        for name in ("turret_rel", "lin_vel", "yaw_vel", "reload"):
            getattr(s, name)[0, i] = 0.0
        s.action_hist[0, i] = 0
        s.action_hist[0, i, :, :3] = 1
        s.hp[0, i] = self.cfg.max_hp
        self.respawn_at[i] = None
        self.spawn_t[i] = int(s.t[0])
        self.starts[i] = True

    def _respawns(self) -> None:
        """Deathmatch: schedule a respawn for each newly dead tank, and bring back the tanks
        whose time has come."""
        assert self.dm is not None
        t = int(self.state.t[0])
        for i, alive in enumerate(self._alive().tolist()):
            if alive:
                continue
            due = self.respawn_at[i]
            if due is None:
                self.respawn_at[i] = t + self.dm.respawn_delay
            elif t >= due:
                self._respawn(i)

    def _leader(self) -> int | None:
        """Most kills, then fewest deaths; None on a tie."""
        key = []
        for k, d in zip(self.kills, self.deaths):
            key.append((k, -d))
        best = max(key)
        return key.index(best) if key.count(best) == 1 else None

    def step(self, actions: torch.Tensor) -> FFAStep:
        """Advance one control step with ``actions [T, 4]``."""
        s, cfg = self.state, self.cfg
        self._step_feed = []
        acts = actions.to(self.device).unsqueeze(0)
        # 1. physics substeps: drive and fire (first substep only), move, collide, shells
        for sub in range(cfg.action_repeat):
            apply_actions(s, acts, cfg, cfg.dt, allow_fire=(sub == 0))
            integrate(s, cfg, cfg.dt)
            for _ in range(2):
                self._separate()
                _push_out_of_walls(s, cfg)
            self._shells()
        s.t += 1
        # 2. safe zone: every ``zone_tick`` steps after ``zone_start``, tanks outside the
        #    shrinking square lose 1 HP
        if cfg.safe_zone and int(s.t[0]) > cfg.zone_start and int(s.t[0]) % cfg.zone_tick == 0:
            outside = ((s.pos[0] - cfg.grid_size / 2.0).abs() > self.zone_half()).any(-1)
            hurt = (outside & self._alive()).long()
            s.hp[0] -= hurt
            s.hp.clamp_(min=0)
            for j in (hurt.bool() & ~self._alive()).nonzero().flatten().tolist():
                self._death(j, None)
        # 3. deathmatch: respawns, and the leader wins when the clock runs out; last tank
        #    standing: the match ends when at most one tank is alive (or at max_steps)
        if self.dm is not None:
            self._respawns()
            done = int(s.t[0]) >= self.dm.match_steps
            winner = self._leader() if done else None
            alive = self._alive().tolist()
        else:
            alive = self._alive().tolist()
            n_alive = sum(alive)
            done = n_alive <= 1 or int(s.t[0]) >= cfg.max_steps
            winner = alive.index(True) if n_alive == 1 else None
        return FFAStep(done, winner, alive, list(self.kills), int(s.t[0]), list(self.deaths),
                       list(self._step_feed), list(self.ricochet_kills))

    def _respawn_in(self, i: int) -> float | None:
        """Seconds until dead tank ``i`` respawns; None while alive or not yet scheduled."""
        due = self.respawn_at[i]
        if due is None or bool(self.state.hp[0, i] > 0):
            return None
        return round(max(0, due - int(self.state.t[0])) / self.steps_per_second, 1)

    @property
    def steps_per_second(self) -> float:
        """Control steps per simulated second (15 by default)."""
        return self.cfg.physics_hz / self.cfg.action_repeat

    def render_state(self, names: list[str] | None = None) -> dict[str, Any]:
        """JSON-safe snapshot (same shape as the duel's ``render_state`` plus names)."""
        s = self.state
        if not names:
            names = []
            for i in range(self.T):
                names.append(f"tank{i}")
        tanks: list[dict[str, Any]] = []
        for i in range(self.T):
            tanks.append({
                "pos": _rounded(s.pos[0, i].tolist(), 4),
                "heading": round(float(s.heading[0, i]), 4),
                "turret": round(math.remainder(float(s.heading[0, i] + s.turret_rel[0, i]),
                                               2 * math.pi), 4),
                "hp": int(s.hp[0, i]),
                "reload": round(float(s.reload[0, i]) / self.cfg.reload_time, 3),
                "alive": bool(s.hp[0, i] > 0), "name": names[i], "kills": self.kills[i],
                "deaths": self.deaths[i], "ricochet_kills": self.ricochet_kills[i],
                "respawn": self._respawn_in(i)})
        shells: list[dict[str, Any]] = []
        for o in range(self.T):
            for k in range(self.cfg.max_shells):
                if bool(s.shell_active[0, o, k]):
                    shells.append({
                        "id": o * self.cfg.max_shells + k,
                        "pos": _rounded(s.shell_pos[0, o, k].tolist(), 3), "owner": o,
                        "vel": _rounded(s.shell_vel[0, o, k].tolist(), 3),
                        "bounces": int(s.shell_bounces[0, o, k]),
                        "age": round(float(s.shell_age[0, o, k]), 3)})
        clock = None
        if self.dm is not None:
            left = max(0, self.dm.match_steps - int(s.t[0]))
            clock = round(left / self.steps_per_second, 1)
        return {"walls": s.walls[0].int().tolist(), "tanks": tanks, "shells": shells,
                "t": int(s.t[0]), "zone": round(self.zone_half(), 3), "visible": True,
                "mode": "deathmatch" if self.dm is not None else "last_standing", "clock": clock}
