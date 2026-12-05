"""Scripted baseline opponents for the classic duel.

They see the enemy only in line of sight and remember its last-seen position, so they play
under the same fog as the agents. Each bot acts for one side of N arenas at once.
Actions per head: drive 0 back / 1 stop / 2 forward; turn and turret 0 counter-clockwise /
1 hold / 2 clockwise; fire 0 hold / 1 fire.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from abc import ABC, abstractmethod

import torch

from carom.agents.navigation import distance_field, next_waypoint
from carom.env.config import EnvConfig
from carom.env.physics import wrap_angle
from carom.env.sensors import line_of_sight
from carom.env.state import ArenaState

AIM_DEADBAND = 0.05  # rad: turret errors smaller than this count as on target
FIRE_TOLERANCE = 0.0873  # 5 degrees


class ScriptedPolicy(ABC):
    """Vectorized rule-based controller for one side of N arenas."""

    name = "scripted"

    def __init__(self, cfg: EnvConfig, num_envs: int, device: str | torch.device, seed: int = 0):
        self.cfg = cfg
        self.n = num_envs
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        # memory per arena: was the enemy seen this episode, and where was it last seen
        self.seen = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.last_seen = torch.zeros(num_envs, 2, device=self.device)
        self.home = torch.zeros(num_envs, 2, device=self.device)  # our spawn point
        # True for arenas that just started an episode (their spawn point is not recorded yet)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.steps = 0

    def reset(self, mask: torch.Tensor) -> None:
        """Forget memory for arenas that started a new episode."""
        self.seen &= ~mask
        self.fresh |= mask

    def _observe(self, s: ArenaState, side: int) -> torch.Tensor:
        """Update the memory from the current state; returns where the enemy is in sight [N]."""
        if bool(self.fresh.any()):
            self.home[self.fresh] = s.pos[self.fresh, side]
            self.fresh[:] = False
        visible = line_of_sight(s, self.cfg)
        enemy = s.pos[:, 1 - side]
        self.last_seen = torch.where(visible.unsqueeze(1), enemy, self.last_seen)
        self.seen |= visible
        return visible

    def _aim(
        self, s: ArenaState, side: int, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn the turret toward ``target [N, 2]``; returns (turret action, aim error) [N]."""
        delta = target - s.pos[:, side]
        desired = torch.atan2(delta[:, 1], delta[:, 0])  # world angle of the target
        err = wrap_angle(desired - (s.heading[:, side] + s.turret_rel[:, side]))
        # rotate toward the target unless already within the deadband
        turret = torch.ones_like(err, dtype=torch.long)
        turret = torch.where(err > AIM_DEADBAND, torch.zeros_like(turret), turret)
        turret = torch.where(err < -AIM_DEADBAND, torch.full_like(turret, 2), turret)
        return turret, err

    def _drive_to(
        self, s: ArenaState, side: int, point: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn the hull toward ``point [N, 2]`` and drive forward once roughly facing it;
        returns (drive action, turn action) [N]."""
        delta = point - s.pos[:, side]
        desired = torch.atan2(delta[:, 1], delta[:, 0])
        heading_err = wrap_angle(desired - s.heading[:, side])
        # turn toward the point unless within 0.1 rad of it
        turn = torch.ones_like(heading_err, dtype=torch.long)
        turn = torch.where(heading_err > 0.1, torch.zeros_like(turn), turn)
        turn = torch.where(heading_err < -0.1, torch.full_like(turn, 2), turn)
        # forward when within 45 degrees of the point, otherwise stop and turn in place
        drive = torch.where(heading_err.abs() < math.pi / 4, torch.full_like(turn, 2),
                            torch.ones_like(turn))
        return drive, turn

    def _fire(
        self, s: ArenaState, side: int, visible: torch.Tensor, err: torch.Tensor
    ) -> torch.Tensor:
        """Fire when the enemy is in sight, the gun is loaded and the aim error is small."""
        ready = s.reload[:, side] <= 0
        return (visible & ready & (err.abs() < FIRE_TOLERANCE)).long()

    def _guess(self) -> torch.Tensor:
        """Enemy position estimate: last seen, else the mirror of our spawn."""
        grid = float(self.cfg.grid_size)
        return torch.where(self.seen.unsqueeze(1), self.last_seen, grid - self.home)

    @abstractmethod
    def act(self, s: ArenaState, side: int) -> torch.Tensor:
        """Return long actions ``[N, 4]`` for tank ``side``."""


class RandomBot(ScriptedPolicy):
    """Uniformly random actions."""

    name = "random"

    def act(self, s: ArenaState, side: int) -> torch.Tensor:
        # one uniform draw per head, in the order drive, turn, turret, fire
        heads = []
        for options in (3, 3, 3, 2):
            heads.append(torch.randint(0, options, (self.n,), generator=self.gen,
                                       device=self.device))
        return torch.stack(heads, dim=1)


class ChaserBot(ScriptedPolicy):
    """Shortest-path pursuit of the enemy's last-seen cell; aims and fires on sight."""

    name = "chaser"
    replan_every = 4  # steps between distance-field updates

    def __init__(self, cfg: EnvConfig, num_envs: int, device: str | torch.device, seed: int = 0):
        super().__init__(cfg, num_envs, device, seed)
        g = cfg.grid_size
        self.field = torch.zeros(num_envs, g, g, device=self.device)  # distances to the target

    def _navigate(
        self, s: ArenaState, side: int, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Follow the shortest path to ``target``; returns (drive action, turn action) [N]."""
        g = self.cfg.grid_size
        cell = s.pos[:, side].floor().long().clamp(0, g - 1)
        target_cell = target.floor().long().clamp(0, g - 1)
        # 1. recompute the distance field to the target cell every few steps
        if self.steps % self.replan_every == 0:
            self.field = distance_field(s.walls, target_cell)
        # 2. reached the guessed cell and the enemy is not in sight: forget the guess
        arrived = (cell == target_cell).all(1)
        self.seen &= ~(arrived & ~line_of_sight(s, self.cfg))
        # 3. drive to the centre of the neighbouring cell closest to the target
        return self._drive_to(s, side, next_waypoint(self.field, cell))

    def act(self, s: ArenaState, side: int) -> torch.Tensor:
        visible = self._observe(s, side)
        target = self._guess()
        drive, turn = self._navigate(s, side, target)
        turret, err = self._aim(s, side, target)
        self.steps += 1
        return torch.stack([drive, turn, turret, self._fire(s, side, visible, err)], dim=1)


class SniperBot(ScriptedPolicy):
    """Holds near its spawn, sweeps the turret while blind, fires on sight."""

    name = "sniper"

    def act(self, s: ArenaState, side: int) -> torch.Tensor:
        visible = self._observe(s, side)
        # drive back to the spawn point when more than 1 m away, else stand still
        far = (s.pos[:, side] - self.home).norm(dim=1) > 1.0
        drive, turn = self._drive_to(s, side, self.home)
        drive = torch.where(far, drive, torch.ones_like(drive))
        turn = torch.where(far, turn, torch.ones_like(turn))
        turret, err = self._aim(s, side, self._guess())
        sweep = torch.zeros_like(turret)  # rotate left continuously while blind
        turret = torch.where(visible, turret, sweep)
        return torch.stack([drive, turn, turret, self._fire(s, side, visible, err)], dim=1)


class KiterBot(ChaserBot):
    """Keeps 5-7 m from a visible enemy (back off / approach / strafe); chases otherwise."""

    name = "kiter"

    def act(self, s: ArenaState, side: int) -> torch.Tensor:
        visible = self._observe(s, side)
        target = self._guess()
        # 1. two ways to move: along the shortest path (blind) or facing the target (in sight)
        nav_drive, nav_turn = self._navigate(s, side, target)
        face_drive, face_turn = self._drive_to(s, side, target)
        # 2. in sight: back off under 5 m, circle (forward + turn left) at 5-7 m, close in
        #    beyond 7 m
        dist = (target - s.pos[:, side]).norm(dim=1)
        drive = torch.where(dist < 5.0, torch.zeros_like(nav_drive), face_drive)
        strafe = (dist >= 5.0) & (dist <= 7.0)
        drive = torch.where(strafe, torch.full_like(drive, 2), drive)
        turn = torch.where(strafe, torch.zeros_like(face_turn), face_turn)
        # 3. out of sight: chase along the shortest path
        drive = torch.where(visible, drive, nav_drive)
        turn = torch.where(visible, turn, nav_turn)
        turret, err = self._aim(s, side, target)
        self.steps += 1
        return torch.stack([drive, turn, turret, self._fire(s, side, visible, err)], dim=1)


SCRIPTED_BOTS: dict[str, type[ScriptedPolicy]] = {
    "random": RandomBot,
    "chaser": ChaserBot,
    "sniper": SniperBot,
    "kiter": KiterBot,
}


def make_bot(
    name: str, cfg: EnvConfig, num_envs: int, device: str | torch.device, seed: int = 0
) -> ScriptedPolicy:
    """Instantiate a scripted bot by registry name."""
    if name not in SCRIPTED_BOTS:
        raise ValueError(f"unknown bot {name!r}; choose from {sorted(SCRIPTED_BOTS)}")
    return SCRIPTED_BOTS[name](cfg, num_envs, device, seed)
