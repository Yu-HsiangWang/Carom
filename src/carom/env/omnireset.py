"""OmniReset reset bank with success-guided sampling, filled by CSRL's constrained sampler.

Sources (design doc section 18):
* OmniReset: Yin et al., "Emergent Dexterity via Diverse Resets and Large-Scale
  Reinforcement Learning", ICLR 2026 (code: UW-Lab/UWLab, ``MultiResetManager``). Episodes
  start from fixed regions of feasible states covering the path to the goal; the real start
  keeps a fixed share (25%) and is the evaluation distribution.
* Success-guided sampling (SGS), as combined with OmniReset in AlphaNIST and reproduced in
  SediBY571's article: keep a running success rate per start configuration and sample
  configurations whose success is near 0.5; unsolved and solved ones keep a small share.
* CSRL (Toussaint et al., CoRL 2026) supplies the constrained sampler that generates
  feasible states for each region, so the bank covers the duel continuously.

Regions for the learner (side 0), whose goal is destroying the enemy:
  spawn     - the fair spawn (the real start)
  contact   - the enemy in sight at 2-10 m, random turrets and reloads
  aim       - a firing solution: in sight, <= 6 m, side 0's turret on the enemy
  near_kill - aim, plus the enemy on 1 HP with side 0's shell already flying at it
  dodge     - an enemy shell flying at side 0 from 4.5-7.5 m, hull side-on (a dodge drill)
  bank      - the enemy hidden behind walls at 3-10 m, side 0's turret on an angle that the
              ballistic sight says ricochets into it (a bank-shot drill). The ricochet search
              traces shells for 2 s; on a GPU it costs the same for 2 maps as for 500, so it
              runs in batches on random maps of the arena's set, and an arena that draws a
              drill moves to the drill's map.
  fan       - optional (``fan``): the dodge drill fired as a 2-5 shell volley fanned around
              the shell aimed at side 0 (Arena rules only), the fire every tank meets in the
              showcase and the single-shell drills never show.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from dataclasses import dataclass

import torch

from carom.env.ballistics import N_SIGHT, SIGHT_OFFSETS_DEG, ballistic_sight
from carom.env.config import EnvConfig
from carom.env.csrl import (
    Candidates,
    CSRLConfig,
    CSRLResetter,
    Reset,
    ResetSample,
    sample_constrained,
)
from carom.env.physics import _MUZZLE_GAP, wrap_angle
from carom.env.spawn import sample_spawns
from carom.env.state import ArenaState

REGIONS = ("spawn", "contact", "aim", "near_kill", "dodge", "bank")
FAN = "fan"  # the optional seventh region (OmniConfig.fan)
_BANK_SWEEP = 24  # base turret angles tried for a bank shot (15 degrees apart)


@dataclass(frozen=True)
class OmniConfig:
    """Reset-bank and sampler settings."""

    enabled: bool = False
    spawn_share: float = 0.25  # OmniReset: the real start's fixed share
    sgs: bool = True  # success-guided weights over the other regions (else uniform)
    sgs_target: float = 0.5
    sgs_temperature: float = 2.0
    sgs_floor: float = 0.05
    sgs_window: int = 100  # episodes of history (EMA rate 1/window)
    bank_pool: int = 512  # maps searched per refill of the bank-shot drill pool
    fan: bool = False  # add the fan region (dodge drills fired as 2-5 shell volleys)


class SuccessGuidedSampler:
    """Running success rate ``p`` per configuration and weights that peak at the target.

    ``w = floor + (1 - floor) * (1 - |p - target| / max(target, 1 - target)) ** (1 / T)``:
    1 at the target, ``floor`` for configurations that are always or never solved.
    """

    def __init__(self, n: int, cfg: OmniConfig) -> None:
        self.cfg = cfg
        self.p = torch.full((n,), 0.5)

    def weights(self) -> torch.Tensor:
        """Sampling weight ``w`` per configuration (formula in the class docstring)."""
        cfg = self.cfg
        gap = (self.p - cfg.sgs_target).abs() / max(cfg.sgs_target, 1 - cfg.sgs_target)
        peak = (1 - gap).clamp(min=0) ** (1 / cfg.sgs_temperature)
        return cfg.sgs_floor + (1 - cfg.sgs_floor) * peak

    def update(self, ids: torch.Tensor, outcomes: torch.Tensor) -> None:
        """Exponential moving average over finished episodes (outcome 1 win, 0.5 draw)."""
        ids, outcomes = ids.detach().cpu().long(), outcomes.detach().cpu().float()
        keep = 1 - 1 / self.cfg.sgs_window
        for i in ids.unique().tolist():
            sel = outcomes[ids == i]
            decay = keep ** len(sel)
            self.p[i] = decay * self.p[i] + (1 - decay) * sel.mean()


class OmniResetter:
    """Arena reset hook: pick a region per arena, then a constrained state inside it."""

    def __init__(self, cfg: OmniConfig, csrl: CSRLConfig, maps: torch.Tensor) -> None:
        self.cfg = cfg
        self.csrl = CSRLResetter(csrl)  # reuses its firing solutions and dodge drills
        # runs without fans keep the six regions (and their saved sampler state) unchanged
        self.regions: tuple[str, ...] = REGIONS + ((FAN,) if cfg.fan else ())
        self.sgs = SuccessGuidedSampler(len(self.regions), cfg)
        self.maps = maps.bool()  # the arena's map set: bank drills are searched on it
        self._pool: tuple[torch.Tensor, ...] = ()  # bank drills: (map id, pos, heading, turret)

    def probabilities(self) -> torch.Tensor:
        """Region probabilities: the fixed spawn share, SGS (or uniform) over the rest."""
        rest = self.sgs.weights()[1:] if self.cfg.sgs else torch.ones(len(self.regions) - 1)
        rest = rest / rest.sum() * (1 - self.cfg.spawn_share)
        return torch.cat([torch.tensor([self.cfg.spawn_share]), rest])

    def __call__(self, walls: torch.Tensor, env_cfg: EnvConfig,
                 gen: torch.Generator | None) -> ResetSample:
        """Start states for ``k`` arenas, tagged with their region in ``config``.

        An arena whose drawn region has no feasible state falls back to the spawn region.
        """
        ccfg, k, dev = self.csrl.cfg, len(walls), walls.device
        ar = torch.arange(k, device=dev)
        # 1. candidate starts for the spawn, contact, aim, near_kill and dodge regions
        s_pos, s_head = sample_spawns(walls, env_cfg, gen)
        c = sample_constrained(walls, ccfg.n_candidates, env_cfg, ccfg, gen)
        (a_pos, a_head, a_tur), has_aim = self.csrl._attack(c, gen)
        drill, has_drill, d_spos, d_svel = self.csrl._drill(c, env_cfg, gen)
        sep = (c.pos[:, :, 0] - c.pos[:, :, 1]).norm(dim=-1)
        near = c.valid & c.sight & (sep >= 2.0) & (sep <= 10.0)
        j = self.csrl._pick(near, gen)
        contact = (c.pos[ar, j], c.heading[ar, j], c.turret[ar, j])
        k_spos, k_svel = self._shot_in_flight(a_pos, env_cfg, gen)
        # 2. draw a region per arena; bank-shot drills come from the pool (on their own maps)
        region = torch.multinomial(self.probabilities().to(dev).expand(k, -1), 1,
                                   generator=gen).squeeze(1)
        b_pos, b_head, b_tur = s_pos.clone(), s_head.clone(), torch.zeros(k, 2, device=dev)
        has_bank = torch.zeros(k, dtype=torch.bool, device=dev)
        map_idx = torch.full((k,), -1, dtype=torch.long, device=dev)
        want = (region == REGIONS.index("bank")).nonzero().squeeze(1)
        if len(want):
            ids, (bp, bh, bt) = self._take_bank(len(want), env_cfg, gen)
            got = want[:len(ids)]  # a short pool leaves the rest on the spawn fallback
            b_pos[got], b_head[got], b_tur[got], map_idx[got] = bp, bh, bt, ids
            has_bank[got] = True
        # 3. each arena's start from its region (the spawn where the region is infeasible)
        fan_max = min(env_cfg.volley_max, env_cfg.max_shells)  # a fan needs volleys
        feasible = [torch.ones_like(has_aim), near.any(1), has_aim, has_aim, has_drill, has_bank]
        spawn = (s_pos, s_head, torch.zeros(k, 2, device=dev))
        starts = [spawn, contact, (a_pos, a_head, a_tur), (a_pos, a_head, a_tur), drill,
                  (b_pos, b_head, b_tur)]  # one start per region, in REGIONS order
        if self.cfg.fan:
            feasible.append(has_drill & (fan_max >= 2))
            starts.append(drill)
        region = torch.where(torch.stack(feasible, 1)[ar, region], region,
                             torch.zeros_like(region))
        # for pos, heading and turret in turn: stack the regions' starts, take each arena's region
        picked = []
        for i in range(3):
            per_region = []
            for region_start in starts:
                per_region.append(region_start[i])
            picked.append(torch.stack(per_region, 1)[ar, region])
        pos, head, tur = picked
        # 4. the region's extras: shells in flight, the enemy on 1 HP, random reloads
        kill, dodge = region == REGIONS.index("near_kill"), region == REGIONS.index("dodge")
        fan = region == len(REGIONS) if self.cfg.fan else torch.zeros_like(dodge)
        count = torch.ones(k, dtype=torch.long, device=dev)
        if bool(fan.any()):  # volley size: 2 to 5 shells, uniformly
            count[fan] = torch.randint(2, fan_max + 1, (int(fan.sum()),), generator=gen,
                                       device=dev)
        hp = torch.full((k, 2), env_cfg.max_hp, dtype=torch.long, device=dev)
        hp[kill, 1] = 1
        reload = torch.zeros(k, 2, device=dev)
        is_contact = (region == REGIONS.index("contact")).unsqueeze(1)
        random_reload = torch.rand(k, 2, generator=gen, device=dev) * env_cfg.reload_time
        reload = torch.where(is_contact, random_reload, reload)
        return ResetSample(pos, head, tur, shell_on=kill | dodge | fan,
                           shell_pos=torch.where(kill.unsqueeze(1), k_spos, d_spos),
                           shell_vel=torch.where(kill.unsqueeze(1), k_svel, d_svel),
                           shell_side=torch.where(kill, 0, 1), hp=hp, reload=reload,
                           config=region, map_idx=torch.where(has_bank, map_idx, -1),
                           shell_count=count if self.cfg.fan else None)

    def _take_bank(self, n: int, env_cfg: EnvConfig, gen: torch.Generator | None
                   ) -> tuple[torch.Tensor, Reset]:
        """Up to ``n`` bank drills ``(map ids, (pos, heading, turret))`` from the pool; an
        empty pool is refilled by one search over ``bank_pool`` (or ``2n``) random maps."""
        if not self._pool or len(self._pool[0]) < n:
            ids = torch.randint(len(self.maps), (max(self.cfg.bank_pool, 2 * n),),
                                generator=gen, device=self.maps.device)
            walls = self.maps[ids]
            ccfg = self.csrl.cfg
            c = sample_constrained(walls, ccfg.n_candidates, env_cfg, ccfg, gen)
            (pos, head, tur), ok = self._bank(c, walls, env_cfg, gen)
            fresh = (ids[ok], pos[ok], head[ok], tur[ok])
            if self._pool:  # append the new drills to what is left in the pool
                joined = []
                for old, new in zip(self._pool, fresh):
                    joined.append(torch.cat([old, new]))
                self._pool = tuple(joined)
            else:
                self._pool = fresh
        # take the first n drills; the rest stay in the pool
        taken = []
        rest = []
        for t in self._pool:
            taken.append(t[:n])
            rest.append(t[n:])
        ids, pos, head, tur = taken
        self._pool = tuple(rest)
        return ids, (pos, head, tur)

    def _bank(self, c: Candidates, walls: torch.Tensor, env_cfg: EnvConfig,
              gen: torch.Generator | None) -> tuple[Reset, torch.Tensor]:
        """Bank-shot drills: a pair with no line of sight at 3-10 m, and side 0's turret on
        an angle whose ballistic sight hits the enemy without coming back at side 0."""
        k, dev = len(walls), walls.device
        sep = (c.pos[:, :, 0] - c.pos[:, :, 1]).norm(dim=-1)
        hidden = c.valid & ~c.sight & (sep >= 3.0) & (sep <= 10.0)
        j, ar = self.csrl._pick(hidden, gen), torch.arange(k, device=dev)
        pos, head, tur = c.pos[ar, j], c.heading[ar, j], c.turret[ar, j].clone()
        base = torch.arange(_BANK_SWEEP, device=dev) * (2 * math.pi / _BANK_SWEEP)
        s = ArenaState.allocate(k * _BANK_SWEEP, env_cfg, dev)
        s.walls[:] = walls.repeat_interleave(_BANK_SWEEP, 0)
        s.pos[:] = pos.repeat_interleave(_BANK_SWEEP, 0)
        s.heading[:] = head.repeat_interleave(_BANK_SWEEP, 0)
        s.turret_rel[:, 0] = wrap_angle(base.repeat(k) - s.heading[:, 0])
        sight = ballistic_sight(s, env_cfg)[:, 0].view(k, _BANK_SWEEP, 2 * N_SIGHT)
        good = (sight[..., :N_SIGHT] > 0) & (sight[..., N_SIGHT:] == 0)
        good = good.flatten(1) & hidden.any(1, keepdim=True)
        score = torch.rand(good.shape, generator=gen, device=dev).masked_fill(~good, -1.0)
        pick = score.argmax(1)
        offsets = torch.tensor(SIGHT_OFFSETS_DEG, device=dev) * (math.pi / 180.0)
        world = base[pick // N_SIGHT] + offsets[pick % N_SIGHT]
        tur[:, 0] = wrap_angle(world - head[:, 0])
        return (pos, head, tur), good.any(1)

    @staticmethod
    def _shot_in_flight(pos: torch.Tensor, env_cfg: EnvConfig, gen: torch.Generator | None
                        ) -> tuple[torch.Tensor, torch.Tensor]:
        """Side 0's shell part-way to side 1, aimed with a spread that hits about half the
        time (the uniform angular error spans twice the target's angular radius)."""
        k, dev = len(pos), pos.device
        u = pos[:, 1] - pos[:, 0]
        dist = u.norm(dim=-1).clamp(min=1e-6)
        u = u / dist.unsqueeze(-1)
        half = 2 * torch.atan2(torch.full_like(dist, env_cfg.tank_radius), dist)
        err = (torch.rand(k, generator=gen, device=dev) * 2 - 1) * half
        ang = torch.atan2(u[:, 1], u[:, 0]) + err
        v = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        muzzle = env_cfg.tank_radius + _MUZZLE_GAP
        travel = torch.rand(k, generator=gen, device=dev) * 0.5 * (dist - 2 * muzzle).clamp(min=0)
        return pos[:, 0] + (muzzle + travel).unsqueeze(-1) * v, env_cfg.shell_speed * v

