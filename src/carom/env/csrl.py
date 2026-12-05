"""CSRL-style reset curriculum, adapted from robot manipulation to tank duels.

Source: Toussaint et al., "Combining Constrained Sampling and Reinforcement Learning for
Manipulation", CoRL 2026 (code: LIS-TU-Berlin/csrl, ``CSRL_resetter.py``). Each reset samples
feasible duel states and starts from the one nearest a point between a goal state and the fair
spawn. The goal is a firing solution for the learner (side 0) or, with probability
``p_defense``, an incoming shell it can dodge; the curriculum weight ``alpha`` widens the range
from the goal toward the spawn as training goes on. Design doc section 17 maps the paper's
terms to ours.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from carom.env.config import EnvConfig
from carom.env.physics import _MUZZLE_GAP, cell_is_wall, wrap_angle
from carom.env.spawn import sample_spawns

# A start state for k arenas: (pos [k, 2, 2], heading [k, 2], turret [k, 2]).
Reset = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class ResetSample(NamedTuple):
    """Start states for ``k`` arenas. ``shell_*`` describe an enemy shell already in flight
    (side 1, slot 0) where ``shell_on``; the arena injects it, or a whole volley fanned
    around it (slots 0..n-1) where ``shell_count`` is n > 1."""

    pos: torch.Tensor  # [k, 2, 2]
    heading: torch.Tensor  # [k, 2]
    turret: torch.Tensor  # [k, 2]
    shell_on: torch.Tensor | None = None  # bool [k]
    shell_pos: torch.Tensor | None = None  # [k, 2]
    shell_vel: torch.Tensor | None = None  # [k, 2]
    shell_side: torch.Tensor | None = None  # long [k]: who fired it (default: side 1)
    hp: torch.Tensor | None = None  # long [k, 2]; default full health
    reload: torch.Tensor | None = None  # [k, 2]; default ready
    config: torch.Tensor | None = None  # long [k]: start region id (for success tracking)
    map_idx: torch.Tensor | None = None  # long [k]: map to move the arena to (-1 keeps it)
    shell_count: torch.Tensor | None = None  # long [k]: shells in the volley (default 1)


class Candidates(NamedTuple):
    """Constraint samples (the set D) for ``k`` arenas, ``K`` each."""

    pos: torch.Tensor  # [k, K, 2, 2]
    heading: torch.Tensor  # [k, K, 2]
    turret: torch.Tensor  # [k, K, 2]
    valid: torch.Tensor  # bool [k, K]: feasible (both tanks in free cells, far enough apart)
    goal_ok: torch.Tensor  # bool [k, K]: feasible firing position (sight + range)
    sight: torch.Tensor  # bool [k, K]: clear line of sight


@dataclass(frozen=True)
class CSRLConfig:
    """Curriculum and constraint parameters (lengths in metres = cells)."""

    enabled: bool = False
    t_curr_frac: float = 0.5  # T_curr as a fraction of the training budget
    t_block_frac: float = 0.02  # T_block offset, so alpha starts slightly above 0
    n_candidates: int = 64  # constraint samples per reset (the set D)
    fire_range: float = 6.0  # firing solutions: the enemy at most this far away
    min_sep: float = 1.5  # every sample: the tanks at least this far apart
    aim_tol_deg: float = 10.0  # firing solutions: turret within +-this of the enemy
    w_aim: float = 0.5  # embedding weight on the aim features (the paper's w_q)
    p_defense: float = 0.0  # share of goals that are incoming-fire (dodge) drills
    drill_min_dist: float = 4.5  # closer shells cannot be dodged (shell 6 m/s, tank 2 m/s)
    drill_max_dist: float = 7.5  # inside the 8 m shell-observation range
    until_frac: float = 1.0  # share of the budget trained with CSRL starts (1 = always)


def csrl_alpha(step: int, budget: int, cfg: CSRLConfig) -> float:
    """Curriculum weight after ``step`` of ``budget`` training steps (linear, clipped at 1).

    ``alpha = min(1, (step + T_block) / (T_curr + 1))``, with T_curr and T_block given as
    shares of the budget.
    """
    t_curr = cfg.t_curr_frac * budget
    t_block = cfg.t_block_frac * budget
    return min(1.0, (step + t_block) / (t_curr + 1.0))


def aim_error(pos: torch.Tensor, heading: torch.Tensor, turret: torch.Tensor) -> torch.Tensor:
    """Signed angle between side 0's gun and the bearing to side 1. ``pos [..., 2, 2]``."""
    to_enemy = pos[..., 1, :] - pos[..., 0, :]
    bearing = torch.atan2(to_enemy[..., 1], to_enemy[..., 0])
    return wrap_angle(heading[..., 0] + turret[..., 0] - bearing)


def segment_clear(walls: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                  step: float) -> torch.Tensor:
    """Bool ``[k, K]``: the segment ``a -> b`` (``[k, K, 2]`` each) crosses no wall cell.

    Tested at evenly spaced points at most ``step`` apart, as ``sensors.line_of_sight`` does.
    """
    k_env, k_cand, _ = a.shape
    m = math.ceil(walls.shape[-1] * math.sqrt(2.0) / step)
    fraction = torch.arange(1, m + 1, device=a.device, dtype=a.dtype) / (m + 1)
    points = a.unsqueeze(2) + fraction.view(1, 1, m, 1) * (b - a).unsqueeze(2)
    hit = cell_is_wall(walls, points[..., 0].reshape(k_env, -1), points[..., 1].reshape(k_env, -1))
    return ~hit.view(k_env, k_cand, m).any(-1)


def sample_constrained(
    walls: torch.Tensor, n_cand: int, env_cfg: EnvConfig, cfg: CSRLConfig,
    gen: torch.Generator | None,
) -> Candidates:
    """``n_cand`` random duel configurations per arena (rejection sampling).

    Args:
        walls: Bool ``[k, G, G]`` wall grids.
        n_cand: Samples K per arena.
        env_cfg: Game constants (tank radius, line-of-sight step).
        cfg: Constraint parameters (minimum separation, firing range).
        gen: Random generator.

    Returns:
        Candidates: random positions, headings and turrets, with their feasibility flags.
    """
    k, g, _ = walls.shape
    dev = walls.device
    # 1. 2K distinct cells per arena in random order, free cells first (walls score -1)
    flat = walls.reshape(k, g * g)
    scores = torch.rand(k, g * g, generator=gen, device=dev).masked_fill(flat, -1.0)
    cells = scores.topk(2 * n_cand, dim=1).indices
    free = scores.gather(1, cells) >= 0.0
    # 2. a random point in each cell that keeps the hull inside it; tank 0 takes the first
    #    K cells, tank 1 the other K
    jitter = 0.5 - env_cfg.tank_radius - 0.02
    noise = (torch.rand(k, 2 * n_cand, 2, generator=gen, device=dev) * 2 - 1) * jitter
    points = torch.stack([(cells // g).float() + 0.5, (cells % g).float() + 0.5], -1) + noise
    pos = torch.stack([points[:, :n_cand], points[:, n_cand:]], dim=2)
    # 3. feasibility, random hull and turret angles, and the firing-position test
    sep = (pos[:, :, 0] - pos[:, :, 1]).norm(dim=-1)
    valid = free[:, :n_cand] & free[:, n_cand:] & (sep >= cfg.min_sep)
    heading = torch.rand(k, n_cand, 2, generator=gen, device=dev) * 2 * math.pi - math.pi
    turret = torch.rand(k, n_cand, 2, generator=gen, device=dev) * 2 * math.pi - math.pi
    sight = segment_clear(walls, pos[:, :, 0], pos[:, :, 1], env_cfg.los_step)
    goal_ok = valid & sight & (sep <= cfg.fire_range)
    return Candidates(pos, heading, turret, valid, goal_ok, sight)


def embed(pos: torch.Tensor, heading: torch.Tensor, turret: torch.Tensor, grid: int,
          w_aim: float) -> torch.Tensor:
    """``phi``: both tanks' normalized positions and side 0's weighted aim error. ``[..., 6]``.

    phi = (x0, y0, x1, y1) / grid, then w_aim * (cos e, sin e) with e = ``aim_error``.
    """
    err = aim_error(pos, heading, turret)
    aim = w_aim * torch.stack([err.cos(), err.sin()], dim=-1)
    return torch.cat([pos.flatten(-2) / grid, aim], dim=-1)


class CSRLResetter:
    """Arena reset hook: projected interpolation between a goal state and the fair spawn.

    Set ``alpha`` from the training progress (``csrl_alpha``) before resets happen.
    """

    def __init__(self, cfg: CSRLConfig, alpha: float = 0.0) -> None:
        self.cfg = cfg
        self.alpha = alpha

    @staticmethod
    def _pick(mask: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
        """A random eligible candidate per arena (index 0 if none is eligible)."""
        score = torch.rand(mask.shape, generator=gen, device=mask.device)
        return score.masked_fill(~mask, -1.0).argmax(1)

    def _drill(self, c: Candidates, env_cfg: EnvConfig, gen: torch.Generator | None
               ) -> tuple[Reset, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Incoming-fire goals: the enemy (side 1) just fired at the learner from a dodgeable
        range; the learner's hull is projected 45-135 degrees off the shell's path.

        Returns the states, which arenas have one, and the shell's position and velocity.
        """
        cfg = self.cfg
        k, dev = len(c.pos), c.pos.device
        sep = (c.pos[:, :, 0] - c.pos[:, :, 1]).norm(dim=-1)
        ok = c.valid & c.sight & (sep >= cfg.drill_min_dist) & (sep <= cfg.drill_max_dist)
        j, rows = self._pick(ok, gen), torch.arange(k, device=dev)
        pos, head, tur = c.pos[rows, j], c.heading[rows, j].clone(), c.turret[rows, j].clone()
        # the shell flies along the unit vector u from side 1 to side 0, from side 1's turret
        u = pos[:, 0] - pos[:, 1]
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        path_angle = torch.atan2(u[:, 1], u[:, 0])
        tur[:, 1] = wrap_angle(path_angle - head[:, 1])
        # the learner's hull: 45-135 degrees to either side of the path, so it can drive clear
        side = torch.where(torch.rand(k, generator=gen, device=dev) < 0.5, -1.0, 1.0)
        offset = math.pi / 4 + torch.rand(k, generator=gen, device=dev) * math.pi / 2
        head[:, 0] = wrap_angle(path_angle + side * offset)
        shell_pos = pos[:, 1] + (env_cfg.tank_radius + _MUZZLE_GAP) * u
        return (pos, head, tur), ok.any(1), shell_pos, env_cfg.shell_speed * u

    def _attack(self, c: Candidates, gen: torch.Generator | None) -> tuple[Reset, torch.Tensor]:
        """Firing solutions: a feasible firing position with side 0's turret projected onto
        the aim constraint. Returns the states and which arenas have one."""
        k, dev = len(c.pos), c.pos.device
        pick, rows = self._pick(c.goal_ok, gen), torch.arange(k, device=dev)
        g_pos, g_head = c.pos[rows, pick], c.heading[rows, pick]
        g_tur = c.turret[rows, pick].clone()
        # side 0's turret on the bearing to the enemy, plus a uniform error of +-aim_tol_deg
        to_enemy = g_pos[:, 1] - g_pos[:, 0]
        tol = math.radians(self.cfg.aim_tol_deg)
        noise = (torch.rand(k, generator=gen, device=dev) * 2 - 1) * tol
        g_tur[:, 0] = wrap_angle(torch.atan2(to_enemy[:, 1], to_enemy[:, 0]) - g_head[:, 0] + noise)
        return (g_pos, g_head, g_tur), c.goal_ok.any(1)

    def _goal(self, walls: torch.Tensor, env_cfg: EnvConfig, gen: torch.Generator | None,
              spawn: Reset) -> tuple[Reset, ResetSample, Candidates]:
        """The goal g per arena: a dodge drill with probability ``p_defense`` (where one
        exists), else a firing solution, else the fair spawn. Also returns the drills' shells
        and the candidate set."""
        cfg = self.cfg
        k, dev = len(walls), walls.device
        c = sample_constrained(walls, cfg.n_candidates, env_cfg, cfg, gen)
        (g_pos, g_head, g_tur), _ = self._attack(c, gen)
        drill, has_drill, shell_pos, shell_vel = self._drill(c, env_cfg, gen)
        defend = has_drill & (torch.rand(k, generator=gen, device=dev) < cfg.p_defense)
        attack = c.goal_ok.any(1) & ~defend  # neither: fall back to the fair spawn
        # For pos, heading and turret in turn: the drill where defend, else the firing
        # solution where attack, else the spawn ([k] masks broadcast over the other dims).
        goal: list[torch.Tensor] = []
        for from_attack, from_drill, from_spawn in zip((g_pos, g_head, g_tur), drill, spawn):
            shape = (-1, *[1] * (from_attack.dim() - 1))
            goal.append(torch.where(defend.view(shape), from_drill,
                                    torch.where(attack.view(shape), from_attack, from_spawn)))
        shell = ResetSample(goal[0], goal[1], goal[2], defend, shell_pos, shell_vel)
        return (goal[0], goal[1], goal[2]), shell, c

    def __call__(self, walls: torch.Tensor, env_cfg: EnvConfig,
                 gen: torch.Generator | None) -> ResetSample:
        """Start states for ``k`` arenas (see ``ResetSample``).

        Projected interpolation (paper Eq. 9): the start is the feasible member of
        ``D = {candidates, g, s'}`` nearest to ``t * phi(s') + (1 - t) * phi(g)``, where ``s'``
        is the fair spawn, ``g`` the goal, ``phi`` the ``embed`` features and ``t ~ U(0, alpha)``.
        """
        k, grid, dev = len(walls), walls.shape[-1], walls.device
        # 1. the fair spawn s' and the goal g
        s_pos, s_head = sample_spawns(walls, env_cfg, gen)
        spawn = (s_pos, s_head, torch.zeros(k, 2, device=dev))
        goal, shell, c = self._goal(walls, env_cfg, gen, spawn)
        # 2. the interpolation target in embedding space
        t = (torch.rand(k, generator=gen, device=dev) * self.alpha).unsqueeze(-1)
        w = self.cfg.w_aim
        target = t * embed(*spawn, grid, w) + (1 - t) * embed(*goal, grid, w)
        # 3. the feasible member of D nearest to the target (g and s' are always feasible)
        all_pos = torch.cat([c.pos, goal[0].unsqueeze(1), s_pos.unsqueeze(1)], 1)
        all_head = torch.cat([c.heading, goal[1].unsqueeze(1), s_head.unsqueeze(1)], 1)
        all_tur = torch.cat([c.turret, goal[2].unsqueeze(1), spawn[2].unsqueeze(1)], 1)
        ok = torch.cat([c.valid, torch.ones(k, 2, dtype=torch.bool, device=dev)], 1)
        dist = (embed(all_pos, all_head, all_tur, grid, w) - target.unsqueeze(1)).norm(dim=-1)
        j = dist.masked_fill(~ok, math.inf).argmin(1)
        rows = torch.arange(k, device=dev)
        on = shell.shell_on & (j == c.pos.shape[1])  # the drill shell exists only at the goal
        return ResetSample(all_pos[rows, j], all_head[rows, j], all_tur[rows, j], on,
                           shell.shell_pos, shell.shell_vel)
