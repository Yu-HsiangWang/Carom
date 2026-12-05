"""Arena v2 environment: N independent free-for-all matches of K tanks, stepped together.

Each match is a timed deathmatch of ``cfg.max_steps`` control steps. A destroyed tank respawns
``cfg.respawn_steps`` later at a free cell away from the others, a kill scores
``cfg.kill_points`` for the tank that dealt the most damage that step, and dying to your own
shot scores ``cfg.self_kill_points``. Finished matches restart automatically. Power-ups
(``items.py``) and dodge drills (``drills.py``) plug in here; ``rl/brawl_trainer.py`` trains
PPO on it, and docs/evaluation.md §3b has the rules and results.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from dataclasses import dataclass

import torch

from carom.env.brawl_obs import BrawlLayout, brawl_layout, build_obs_k
from carom.env.brawl_physics import HitEvents, separate_tanks_k, step_shells_k
from carom.env.brawl_sensors import cast_lidar_k
from carom.env.config import EnvConfig
from carom.env.drills import DrillConfig, launch_drills
from carom.env.item_field import tick_field
from carom.env.item_weapons import buffs_after_fire, step_weapons, trigger_buffs, use_weapons
from carom.env.items import ItemConfig, ItemState
from carom.env.physics import _push_out_of_walls, apply_actions, integrate
from carom.env.state import ArenaState

_CANDIDATES = 48  # random cells considered per spawn
STILL_SPEED = 0.3  # m/s: a living tank slower than this counts as standing still


@dataclass(frozen=True)
class BrawlReward:
    """Per-tank reward weights. Each control step a tank gets

        kill * kills + death * died + self_kill * self_kills
        + shaping_weight * (hit * (damage dealt - damage taken) + pickup * power-ups picked up)
        + win * (1 for the sole leader when the match ends)
        + gamma * phi(s') - phi(s),   phi = dense_aim * aim quality (``BrawlArena._potential``)

    where damage excludes the tank's own shots and ``shaping_weight`` is annealed from 1 to 0
    by the trainer.
    """

    kill: float = 1.0
    death: float = -0.3
    self_kill: float = -1.0
    hit: float = 0.2  # per hit dealt to another tank, minus per hit taken; x shaping_weight
    win: float = 0.0  # end-of-match bonus for the sole leader
    dense_aim: float = 0.0  # potential weight: turret aimed at the nearest living enemy
    gamma: float = 0.995  # discount for the potential-based shaping
    pickup: float = 0.0  # per power-up picked up; x shaping_weight (fades out with the hits)


@dataclass
class BrawlStats:
    """Per-arena match summary, returned every step; read it where ``done`` is true."""

    winner: torch.Tensor  # i64 [N]: tank with the most points, -1 on a tie
    points: torch.Tensor  # f32 [N, K]
    kills: torch.Tensor  # i64 [N, K]
    deaths: torch.Tensor  # i64 [N, K]
    self_kills: torch.Tensor  # i64 [N, K]
    shots: torch.Tensor  # i64 [N, K]
    length: torch.Tensor  # i64 [N]
    map_idx: torch.Tensor  # i64 [N]
    pickups: torch.Tensor  # i64 [N, K]: power-ups picked up
    still_steps: torch.Tensor  # i64 [N, K]: alive steps slower than STILL_SPEED
    alive_steps: torch.Tensor  # i64 [N, K]
    drill_volleys: torch.Tensor  # i64 [N, K]: dodge drills fired at the tank
    drill_hits: torch.Tensor  # i64 [N, K]: drill shells that hit it (shield-absorbed included)
    drill_deaths: torch.Tensor  # i64 [N, K]: deaths that were drill deaths (no kill credited)


@dataclass
class BrawlStep:
    """Output of one control step."""

    obs: torch.Tensor  # f32 [N, K, D]
    priv: torch.Tensor  # f32 [N, K, Q]: privileged critic input
    reward: torch.Tensor  # f32 [N, K]
    done: torch.Tensor  # bool [N]: the match ended (already restarted in obs)
    episode: BrawlStats


class BrawlArena:
    """Vectorized Arena v2 environment: ``num_envs`` arenas of ``cfg.n_tanks`` tanks each.

    Args:
        cfg: Environment rules (``config.arena2_config()``).
        maps: Wall grids ``[M, G, G]``; every new match draws one at random.
        num_envs: Number of arenas N stepped in parallel.
        device: Torch device that holds all state.
        seed: Seed of the arena's generator (maps, spawns, power-up drops, drills, noise).
        reward: Reward weights (default ``BrawlReward()``).
        icfg: Power-up tuning (default ``ItemConfig()``); power-ups are on when ``cfg.items``.
        drills: Dodge-drill settings; None turns drills off.
    """

    def __init__(self, cfg: EnvConfig, maps: torch.Tensor, num_envs: int,
                 device: str | torch.device = "cpu", seed: int = 0,
                 reward: BrawlReward | None = None, icfg: ItemConfig | None = None,
                 drills: DrillConfig | None = None) -> None:
        self.cfg, self.device = cfg, torch.device(device)
        self.drills = drills
        self.num_envs, self.n_tanks = num_envs, cfg.n_tanks
        self.maps = maps.to(self.device).bool()
        self.layout: BrawlLayout = brawl_layout(cfg)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.icfg = icfg or ItemConfig()
        self.reward = reward or BrawlReward()
        self.shaping_weight = 1.0  # the trainer anneals it to 0
        n, k, dev = num_envs, cfg.n_tanks, self.device
        self.state = ArenaState.allocate(n, cfg, dev, n_tanks=k)
        self.items = ItemState.allocate(n, k, dev, self.icfg, grid=cfg.grid_size)
        self.map_idx = torch.zeros(n, dtype=torch.long, device=dev)
        # Match counters per tank, [N, K]; a new match zeroes them.
        self.points = torch.zeros(n, k, device=dev)
        self.kills = torch.zeros(n, k, dtype=torch.long, device=dev)
        self.deaths = torch.zeros_like(self.kills)
        self.self_kills = torch.zeros_like(self.kills)
        self.respawn_in = torch.zeros_like(self.kills)  # control steps until a dead tank returns
        self.pickups = torch.zeros_like(self.kills)
        self.still_steps = torch.zeros_like(self.kills)
        self.alive_steps = torch.zeros_like(self.kills)
        self.drill_volleys = torch.zeros_like(self.kills)
        self.drill_hits = torch.zeros_like(self.kills)
        self.drill_deaths = torch.zeros_like(self.kills)
        self.drill_due = torch.zeros_like(self.kills, dtype=torch.bool)  # waiting for a carrier
        self.shell_drill = torch.zeros_like(self.state.shell_active)  # [N, K, S]: drill shells
        self._phi = torch.zeros(n, k, device=dev)  # aim potential of the current state
        self.record_feed = False  # web app: keep kill events in ``self.feed``
        self.feed: list[dict[str, object]] = []
        self._obs = torch.zeros(n, k, self.layout.dim, device=dev)
        self._priv = torch.zeros(n, k, self.layout.priv_dim, device=dev)

    # ------------------------------------------------------------------ resets
    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Start a new match in every arena; return ``(obs, priv)``."""
        return self.force_reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def force_reset(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """New matches in the arenas where ``mask [N]`` is set; return fresh ``(obs, priv)``
        for all arenas."""
        if bool(mask.any()):
            self._reset_envs(mask)
        self._phi = self._potential()
        self._obs, self._priv = self._observe()
        return self._obs, self._priv

    def _free_cells(self, walls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``_CANDIDATES`` random cells of each map ``walls [M, G, G]``: their centres
        ``[M, C, 2]`` and whether each is free (a wall only if the map has too few free cells)."""
        m, g, _ = walls.shape
        flat = walls.reshape(m, g * g)
        # A random score per cell and -1 for walls: the top scores are random free cells.
        scores = torch.rand(m, g * g, generator=self.gen, device=self.device).masked_fill(flat, -1)
        cells = scores.topk(_CANDIDATES, dim=1).indices
        centres = torch.stack([(cells // g).float() + 0.5, (cells % g).float() + 0.5], dim=-1)
        return centres, ~flat.gather(1, cells)

    def _spawn_positions(self, walls: torch.Tensor, count: int) -> torch.Tensor:
        """``count`` spawn points per map ``[M, count, 2]``, chosen one by one at least
        ``spawn_min_dist`` from the spawns before them where possible."""
        centres, free = self._free_cells(walls)
        rows = torch.arange(len(walls), device=self.device)
        used = ~free
        chosen: list[torch.Tensor] = []
        for _ in range(count):
            # 1. distance from each candidate to the nearest spawn chosen so far
            if chosen:
                nearest = torch.cdist(centres, torch.stack(chosen, dim=1)).amin(-1)
            else:
                nearest = torch.full(free.shape, math.inf, device=self.device)
            # 2. the first unused candidate that far away (candidates come in random order),
            #    else the unused candidate farthest from the chosen spawns
            ok = (nearest >= self.cfg.spawn_min_dist) & ~used
            far = torch.where(used, torch.full_like(nearest, -1.0), nearest)
            pick = torch.where(ok.any(1), ok.float().argmax(1), far.argmax(1))
            chosen.append(centres[rows, pick])
            used[rows, pick] = True
        return torch.stack(chosen, dim=1)

    def _reset_envs(self, mask: torch.Tensor) -> None:
        """Start new matches in the arenas where ``mask [N]`` is set."""
        s, cfg, dev, k = self.state, self.cfg, self.device, self.n_tanks
        idx = mask.nonzero().squeeze(1)
        m = len(idx)
        # 1. a random map, spread-out spawns and random headings
        self.map_idx[idx] = torch.randint(len(self.maps), (m,), generator=self.gen, device=dev)
        s.walls[idx] = self.maps[self.map_idx[idx]]
        pos = self._spawn_positions(s.walls[idx], k)
        s.pos[idx], s.prev_pos[idx] = pos, pos
        s.heading[idx] = torch.rand(m, k, generator=self.gen, device=dev) * 2 * math.pi - math.pi
        # 2. tanks at rest with full HP, no shells in flight, an action history of no-ops
        for name in ("turret_rel", "lin_vel", "yaw_vel", "reload", "shell_age"):
            getattr(s, name)[idx] = 0.0
        for name in ("shots", "shell_bounces", "t"):
            getattr(s, name)[idx] = 0
        s.shell_active[idx], s.shell_unseen[idx] = False, False
        s.hp[idx] = cfg.max_hp
        s.action_hist[idx] = 0
        s.action_hist[idx, :, :, :3] = 1  # drive, turn and turret index 1 = hold still
        # 3. domain randomisation: per-tank scales of speed, turn rate and turret slew, and an
        #    action delay in control steps
        scale = torch.ones(m, k, 3, device=dev)
        delay = torch.zeros(m, k, dtype=torch.long, device=dev)
        if cfg.dr_enabled:
            noise = torch.rand(m, k, 3, generator=self.gen, device=dev) * 2 - 1
            scale = 1 + noise * cfg.dr_dyn_frac
            delay = torch.randint(0, cfg.dr_max_delay + 1, (m, k), generator=self.gen, device=dev)
        s.dyn_scale[idx], s.delay[idx] = scale, delay.clamp(max=cfg.max_delay)
        # 4. zero the match counters; no drill shells, no power-ups
        for t in (self.points, self.kills, self.deaths, self.self_kills, self.respawn_in,
                  self.pickups, self.still_steps, self.alive_steps, self.drill_volleys,
                  self.drill_hits, self.drill_deaths):
            t[idx] = 0
        self.shell_drill[idx] = False
        self.drill_due[idx] = False
        self.items.reset_(idx, self.icfg)

    def _respawn(self, due: torch.Tensor) -> None:
        """Bring back the dead tanks ``due [N, K]`` at random free cells at least
        ``spawn_min_dist`` from every living tank (else the farthest candidate)."""
        s, cfg, dev = self.state, self.cfg, self.device
        n_idx, t_idx = due.nonzero(as_tuple=True)
        centres, free = self._free_cells(s.walls[n_idx])
        # Distance from each candidate to the nearest living tank of its arena, [R, C].
        d = torch.cdist(centres, s.pos[n_idx])  # [R, C, K]
        d = torch.where(s.alive[n_idx].unsqueeze(1), d, torch.full_like(d, math.inf)).amin(-1)
        ok = free & (d >= cfg.spawn_min_dist)
        far = torch.where(free, d, torch.full_like(d, -1.0))
        pick = torch.where(ok.any(1), ok.float().argmax(1), far.argmax(1))
        pos = centres[torch.arange(len(n_idx), device=dev), pick]
        s.pos[n_idx, t_idx], s.prev_pos[n_idx, t_idx] = pos, pos
        s.heading[n_idx, t_idx] = (torch.rand(len(n_idx), generator=self.gen, device=dev)
                                   * 2 * math.pi - math.pi)
        for name in ("turret_rel", "lin_vel", "yaw_vel", "reload"):
            getattr(s, name)[n_idx, t_idx] = 0.0
        s.hp[n_idx, t_idx] = cfg.max_hp
        s.action_hist[n_idx, t_idx] = 0
        s.action_hist[n_idx, t_idx, :, :3] = 1

    # ------------------------------------------------------------------ stepping
    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Lidar (noisy under domain randomisation) and ``(obs, priv)`` for every tank."""
        noise = self.cfg.dr_lidar_noise if self.cfg.dr_enabled else 0.0
        lidar = cast_lidar_k(self.state, self.cfg, noise, self.gen)
        return build_obs_k(self.state, self.items, self.cfg, lidar, self.points, self.icfg)

    def _potential(self) -> torch.Tensor:
        """Aim potential ``[N, K]``: ``dense_aim * max(0, cos(aim error))``, where the aim error
        is the angle from the turret to the nearest living enemy (0 when dead or alone)."""
        if self.reward.dense_aim <= 0:
            return torch.zeros_like(self._phi)
        s = self.state
        k = self.n_tanks
        rel = s.pos.unsqueeze(1) - s.pos.unsqueeze(2)  # [N, i, j, 2]: pos_j - pos_i
        dist = rel.norm(dim=-1)
        eye = torch.eye(k, dtype=torch.bool, device=self.device)
        dist = torch.where(s.alive.unsqueeze(1) & ~eye, dist, torch.full_like(dist, math.inf))
        nearest = dist.argmin(-1, keepdim=True)
        to_enemy = rel.gather(2, nearest.unsqueeze(-1).expand(-1, -1, 1, 2)).squeeze(2)
        error = torch.atan2(to_enemy[..., 1], to_enemy[..., 0]) - s.heading - s.turret_rel
        aim = torch.cos(error).clamp(min=0.0) * torch.isfinite(dist.amin(-1)) * s.alive
        return self.reward.dense_aim * aim

    def step(self, actions: torch.Tensor) -> BrawlStep:
        """Advance one control step (``cfg.action_repeat`` physics steps).

        Args:
            actions: Long ``[N, K, 4]``: drive, turn, turret (0-2 each) and fire (volley size).

        Returns:
            Next observations, rewards ``[N, K]``, ``done [N]`` and the match stats. Finished
            matches have already restarted, so their ``obs`` is the first of the next match.
        """
        s, cfg, k = self.state, self.cfg, self.n_tanks
        # 1. queue the actions; each tank executes the one from ``delay`` steps ago
        s.action_hist.copy_(torch.cat([actions.unsqueeze(2), s.action_hist[:, :, :-1]], dim=2))
        executed = s.action_hist.gather(2, s.delay.view(-1, k, 1, 1).expand(-1, k, 1, 4)).squeeze(2)
        alive_before = s.alive.clone()
        pos_before = s.pos.clone()
        # 2. dodge drills: volleys aimed at random tanks, carried by one of their enemies
        if self.drills is not None:
            self._drill(cfg.action_repeat * cfg.dt)
        weapon_dmg = torch.zeros(self.num_envs, k, k, device=self.device)
        # 3. a held power-up weapon takes the trigger pull; triple shot fans it into 3 shells
        if cfg.items:
            fire, weapon_dmg = use_weapons(self.items, s, executed[..., 3], cfg, self.icfg)
            fire = trigger_buffs(self.items, fire)
            executed = torch.cat([executed[..., :3], fire.unsqueeze(-1)], dim=-1)
        # 4. physics substeps: drive and fire, move, collide, shells and weapons fly and hit
        hits, weapon_dmg = self._substeps(executed, weapon_dmg)
        s.t.add_(1)
        # 5. power-ups on the field: timers, expiry, new drops, pickups
        picks = torch.zeros(self.num_envs, k, device=self.device)
        if cfg.items:
            picks = tick_field(self.items, s, self.icfg, cfg.action_repeat * cfg.dt, self.gen)
        speed = (s.pos - pos_before).norm(dim=-1) / (cfg.action_repeat * cfg.dt)  # m/s, actual
        still = alive_before & (speed < STILL_SPEED)
        # 6. damage -> HP, kills, points and respawns, and the kill/death/hit reward
        reward = self._resolve(hits.hits.float() + weapon_dmg, alive_before, hits.env.float())
        self.drill_hits += hits.env
        if self.reward.pickup:
            reward = reward + self.reward.pickup * self.shaping_weight * picks
        self.pickups += picks.long()
        self.still_steps += still.long()
        self.alive_steps += alive_before.long()
        if self.record_feed:
            self._record_feed(hits.ricochet, weapon_dmg)
        # 7. end-of-match bonus for the sole leader, then potential-based aim shaping
        #    r += gamma * phi(s') - phi(s), with phi(s') = 0 when the match ends
        done = s.t >= cfg.max_steps
        winner = self._winner()
        if self.reward.win and bool(done.any()):
            sole_leader = (torch.nn.functional.one_hot(winner.clamp(min=0), k).bool()
                           & (winner >= 0).unsqueeze(1))
            reward = reward + self.reward.win * (sole_leader & done.unsqueeze(1)).float()
        phi = self._potential()
        if self.reward.dense_aim > 0:
            next_phi = torch.where(done.unsqueeze(1), torch.zeros_like(phi), phi)
            reward = reward + self.reward.gamma * next_phi - self._phi
        # 8. stats of this step; then restart finished matches and observe
        episode = self._stats(winner)
        if bool(done.any()):
            self._reset_envs(done)
        self._phi = self._potential()
        self._obs, self._priv = self._observe()
        return BrawlStep(self._obs, self._priv, reward, done, episode)

    def _substeps(self, executed: torch.Tensor, weapon_dmg: torch.Tensor
                  ) -> tuple[HitEvents, torch.Tensor]:
        """The ``cfg.action_repeat`` physics steps of one control step: drive and fire (first
        substep only), move, collide, then shells and power-up weapons fly and hit.

        Args:
            executed: Long ``[N, K, 4]``: the actions the tanks execute this step.
            weapon_dmg: Damage ``[N, shooter, target]`` dealt so far this step (lasers).

        Returns:
            The shell hits, and ``weapon_dmg`` plus the damage of weapons in flight.
        """
        s, cfg = self.state, self.cfg
        hits = HitEvents.zeros(self.num_envs, self.n_tanks, self.device)
        shots_before = s.shots.clone()
        for sub in range(cfg.action_repeat):
            apply_actions(s, executed, cfg, cfg.dt, allow_fire=(sub == 0))
            if cfg.items and sub == 0:
                buffs_after_fire(self.items, s, shots_before, cfg, self.icfg)
            integrate(s, cfg, cfg.dt)
            for _ in range(2):
                separate_tanks_k(s, cfg)
                _push_out_of_walls(s, cfg)
            hits.add_(step_shells_k(s, cfg, cfg.dt, self.shell_drill))
            if cfg.items:
                weapon_dmg = weapon_dmg + step_weapons(self.items, s, cfg, self.icfg, cfg.dt)
        return hits, weapon_dmg

    def _stats(self, winner: torch.Tensor) -> BrawlStats:
        """Copies of the match counters for this step's ``BrawlStats``."""
        s = self.state
        return BrawlStats(
            winner=winner, points=self.points.clone(), kills=self.kills.clone(),
            deaths=self.deaths.clone(), self_kills=self.self_kills.clone(),
            shots=s.shots.clone(), length=s.t.clone(), map_idx=self.map_idx.clone(),
            pickups=self.pickups.clone(), still_steps=self.still_steps.clone(),
            alive_steps=self.alive_steps.clone(), drill_volleys=self.drill_volleys.clone(),
            drill_hits=self.drill_hits.clone(), drill_deaths=self.drill_deaths.clone())

    def _drill(self, dt: float) -> None:
        """Dodge drills fall due at random (``dt / every`` per living tank) and stay due until
        one launches, so carriers that are short of free shell slots delay drills instead of
        cancelling them."""
        assert self.drills is not None
        s = self.state
        if self.drills.every > 0:
            self.drill_due |= torch.rand(self.drill_due.shape, generator=self.gen,
                                         device=self.device) < dt / self.drills.every
        self.drill_due &= s.alive
        fired = launch_drills(s, self.shell_drill, self.cfg, self.drills, self.gen, dt,
                              force=self.drill_due)
        self.drill_volleys += fired
        self.drill_due &= fired == 0

    def _resolve(self, dmg: torch.Tensor, alive_before: torch.Tensor,
                 drill_dmg: torch.Tensor | None = None) -> torch.Tensor:
        """Apply one step's damage: HP, kill credit, points and respawns.

        Args:
            dmg: Damage ``[N, shooter, target]`` from shells and power-up weapons.
            alive_before: Bool ``[N, K]``: tanks alive at the start of the step.
            drill_dmg: Dodge-drill damage ``[N, target]``, credited to nobody (None: none).

        Returns:
            The kill, death and hit part of the reward, ``[N, K]``.
        """
        s, cfg, r, k = self.state, self.cfg, self.reward, self.n_tanks
        if drill_dmg is None:
            drill_dmg = torch.zeros_like(dmg[:, 0])
        # 1. a shield absorbs everything its tank takes in one step, then breaks
        if cfg.items:
            blocked = (self.items.shield > 0) & ((dmg.sum(1) + drill_dmg) > 0)
            dmg = dmg * (~blocked).unsqueeze(1).float()
            drill_dmg = drill_dmg * (~blocked).float()
            self.items.shield.masked_fill_(blocked, 0.0)
        # 2. take the damage (a lethal weapon counts as one full kill of damage)
        dmg = dmg.clamp(max=float(cfg.max_hp))
        drill_dmg = drill_dmg.clamp(max=float(cfg.max_hp))
        own = torch.diagonal(dmg, dim1=1, dim2=2)  # [N, K]: damage from the tank's own shots
        damage = dmg.sum(1) + drill_dmg  # [N, K]: all damage each tank takes
        s.hp.sub_(damage.round().long()).clamp_(min=0)
        died = alive_before & ~s.alive
        # 3. the kill goes to the shooter that dealt the most damage. Nobody gets it for a
        #    drill death (drill damage beats every shooter, or ties the tank's own shots when
        #    those are the top) or a self-kill (the tank's own shots are the top).
        top = dmg.argmax(1)  # [N, target]
        mine = top == torch.arange(k, device=self.device)
        by_drill = died & (drill_dmg > 0) & ((drill_dmg > dmg.amax(1))
                                             | (mine & (drill_dmg >= own)))
        self_kill = died & ~by_drill & mine & (damage > 0)
        by_other = died & ~by_drill & ~self_kill & (damage > 0)
        credit = torch.nn.functional.one_hot(top, k).bool() & by_other.unsqueeze(-1)
        kills = credit.sum(1)  # [N, shooter]
        # 4. counters and points; dead tanks lose their weapon, buffs and shield
        self.kills += kills
        self.deaths += died.long()
        self.drill_deaths += by_drill.long()
        self.self_kills += self_kill.long()
        self.points += kills.float() * cfg.kill_points + self_kill.float() * cfg.self_kill_points
        self.items.clear_tank_(died)
        self._died, self._top, self._self_kill, self._by_drill = died, top, self_kill, by_drill
        # 5. respawn timers: count down, bring back tanks whose timer ran out, and start the
        #    timer of tanks that just died
        if cfg.respawn_steps > 0:
            waiting = (self.respawn_in > 0) & ~died
            self.respawn_in -= waiting.long()
            due = waiting & (self.respawn_in == 0)
            self.respawn_in = torch.where(died, torch.full_like(self.respawn_in, cfg.respawn_steps),
                                          self.respawn_in)
            if bool(due.any()):
                self._respawn(due)
        # 6. reward: kills, deaths, self-kills, and damage dealt minus damage taken (own shots
        #    left out of both)
        dealt = (dmg.sum(2) - own).float()
        taken = (damage - own).float()
        return (r.kill * kills.float() + r.death * died.float() + r.self_kill * self_kill.float()
                + r.hit * self.shaping_weight * (dealt - taken))

    def _record_feed(self, ricochet: torch.Tensor, item_dmg: torch.Tensor) -> None:
        """Kill events of this step: killer (None for a self-kill or a drill death), victim
        and weapon."""
        for n, victim in self._died.nonzero().tolist():
            top = int(self._top[n, victim])
            own, drilled = bool(self._self_kill[n, victim]), bool(self._by_drill[n, victim])
            if drilled:
                kind = "drill"
            elif float(item_dmg[n, top, victim]) > 0:
                kind = "power-up"
            elif int(ricochet[n, top, victim]) > 0:
                kind = "ricochet"
            else:
                kind = "shell"
            self.feed.append({"env": n, "t": int(self.state.t[n]),
                              "killer": None if own or drilled else top,
                              "victim": victim, "kind": kind, "ricochet": kind == "ricochet"})

    def _winner(self) -> torch.Tensor:
        """Tank with the most points per arena, -1 on a tie for first."""
        best, arg = self.points.max(dim=1)
        ties = (self.points == best.unsqueeze(1)).sum(1) > 1
        return torch.where(ties, torch.full_like(arg, -1), arg)
