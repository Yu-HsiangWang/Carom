"""CodeController: an LLM-written program playing as a normal tournament controller.

Each step, the arena state is turned into the plain ``obs`` dicts the task prompt documents
(``spec.py``; ``v2_obs.py`` under Arena v2 rules) and sent to the program, which runs in a
sandboxed worker process (``sandbox.py``).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
import math
import multiprocessing as mp
from typing import Any

import torch

from carom.agents.codegen.sandbox import validate_code, worker_main
from carom.agents.codegen.v2_obs import build_obs_dicts_v2
from carom.env.actions import IDLE_ACTION
from carom.env.arena import TankArena
from carom.env.brawl import BrawlArena
from carom.env.config import EnvConfig
from carom.eval.controllers import Controller

logger = logging.getLogger(__name__)


def _shells_in_range(cfg: EnvConfig, side: int, x: float, y: float, on: list[Any],
                     pos: list[Any], vel: list[Any], bounces: list[Any]) -> list[dict[str, Any]]:
    """The shells in flight within sensing range of the tank at ``(x, y)``, ours first.

    Args:
        cfg: The rules (shell slots, sensing range, wall bounces a shell survives).
        side: The tank (0 or 1) the program drives.
        x, y: That tank's position.
        on, pos, vel, bounces: One arena's shell lists, indexed ``[owner][slot]``.

    Returns:
        The ``obs["shells"]`` list.
    """
    shells = []
    for owner in (side, 1 - side):
        for k in range(cfg.max_shells):
            if not on[owner][k]:
                continue
            px, py = pos[owner][k]
            if math.hypot(px - x, py - y) <= cfg.shell_obs_range:
                vx, vy = vel[owner][k]
                bounces_left = max(0, cfg.shell_max_bounces - bounces[owner][k])
                shells.append({"x": px, "y": py, "vx": vx, "vy": vy, "own": owner == side,
                               "bounces_left": bounces_left})
    return shells


def build_obs_dicts(
    arena: TankArena, side: int, obs: torch.Tensor, starts: torch.Tensor
) -> list[tuple[int, bool, dict[str, Any]]]:
    """The documented ``obs`` dict for every arena (same information as the RL agents:
    enemy only in line of sight, shells within 8 m, noisy lidar).

    Args:
        arena: The batched classic arena.
        side: The tank (0 or 1) the program drives.
        obs: That tank's network observation ``[N, D]`` (gives visibility and noisy lidar).
        starts: True where an episode starts ``[N]``; only then is ``walls`` included.

    Returns:
        ``(arena index, first step of an episode, obs dict)`` for every arena.
    """
    s, cfg, lay = arena.state, arena.cfg, arena.layout
    other = 1 - side
    # Copy every tensor to Python lists once, instead of once per arena.
    pos, enemy_pos = s.pos[:, side].tolist(), s.pos[:, other].tolist()
    heading, enemy_heading = s.heading[:, side].tolist(), s.heading[:, other].tolist()
    turret = (s.heading[:, side] + s.turret_rel[:, side]).tolist()  # world angles
    enemy_turret = (s.heading[:, other] + s.turret_rel[:, other]).tolist()
    hp, enemy_hp = s.hp[:, side].tolist(), s.hp[:, other].tolist()
    reload, speed = s.reload[:, side].tolist(), s.lin_vel[:, side].tolist()
    shells_left = (cfg.max_shells - s.shell_active[:, side].sum(-1)).tolist()
    visible = (obs[:, lay.enemy_mask] > 0.5).tolist()
    lidar = (obs[:, lay.lidar][:, 0::2] * cfg.lidar_range).tolist()  # distances in metres
    zone = arena.zone_half().tolist()
    t = s.t.tolist()
    shell_pos, shell_vel = s.shell_pos.tolist(), s.shell_vel.tolist()
    shell_on, shell_bounces = s.shell_active.tolist(), s.shell_bounces.tolist()
    batch = []
    for n, start in enumerate(starts.tolist()):
        x, y = pos[n]
        # 1. the shells in flight within sensing range (ours first)
        shells = _shells_in_range(cfg, side, x, y, shell_on[n], shell_pos[n], shell_vel[n],
                                  shell_bounces[n])
        # 2. the dict the program's act(obs) receives; the enemy only when in sight
        obs_dict: dict[str, Any] = {
            "t": t[n], "max_steps": cfg.max_steps, "dt": 1.0 / 15.0,
            "self": {"x": x, "y": y, "heading": heading[n], "turret": turret[n], "hp": hp[n],
                     "reload": reload[n], "shells_left": shells_left[n], "speed": speed[n]},
            "enemy": ({"x": enemy_pos[n][0], "y": enemy_pos[n][1], "heading": enemy_heading[n],
                       "turret": enemy_turret[n], "hp": enemy_hp[n]} if visible[n] else None),
            "shells": shells, "lidar": lidar[n], "zone_half": zone[n],
            "walls": s.walls[n].int().tolist() if start else None,
        }
        batch.append((n, bool(start), obs_dict))
    return batch


class CodeController(Controller):
    """Runs a validated controller program in a sandboxed worker process.

    A worker that fails to start, crashes or misses ``step_timeout`` is killed, and the tank
    idles from then on (``dead``). Exceptions inside the program's ``act`` only idle that
    arena for that step (counted in ``errors``).

    Args:
        code: Program source defining ``class Controller``.
        name: Name used in logs.
        num_envs: Number of arenas played at once (one program instance per arena).
        step_timeout: Seconds the worker may take to answer one step of all arenas.
        mem_mb: Memory (MB) the program may use on top of what the worker already maps.
    """

    kind = "code"

    def __init__(self, code: str, name: str, num_envs: int, step_timeout: float = 5.0,
                 mem_mb: int = 1024) -> None:
        validate_code(code)
        self.code, self.name, self.num_envs = code, name, num_envs
        self.step_timeout, self.mem_mb = step_timeout, mem_mb
        self.errors = 0
        self.last_error = ""
        self.dead = False
        self._pending = torch.ones(num_envs, dtype=torch.bool)  # arenas that need a new instance
        # Start the worker and wait (up to 30 s) until it has compiled the program.
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=worker_main, args=(child, code, mem_mb), daemon=True)
        self._proc.start()
        if not self._conn.poll(30.0):
            self._kill("worker did not start")
            return
        status, info = self._conn.recv()
        if status != "ready":
            self._kill(f"startup failed: {info}")

    def _kill(self, why: str) -> None:
        """Disable the controller for good and stop its worker."""
        self.dead = True
        self.last_error = why
        logger.warning("code controller %s disabled: %s", self.name, why)
        if self._proc.is_alive():
            self._proc.kill()

    def reset(self, mask: torch.Tensor) -> None:
        """Arenas in ``mask`` start a new episode: they get a new program instance."""
        self._pending |= mask.cpu()

    def act(
        self,
        arena: TankArena,
        side: int,
        obs: torch.Tensor,
        priv: torch.Tensor,
        starts: torch.Tensor,
    ) -> torch.Tensor:
        """One action ``[N, 4]`` per arena from the program (the idle action where it fails)."""
        n = obs.shape[0]
        noop = torch.tensor([IDLE_ACTION] * n, dtype=torch.long, device=obs.device)
        if self.dead:
            return noop
        # 1. arenas that start an episode get a new Controller instance in the worker
        if len(self._pending) != n:
            self._pending = torch.ones(n, dtype=torch.bool)
        fresh = starts.cpu() | self._pending
        self._pending = torch.zeros(n, dtype=torch.bool)
        try:
            # 2. send the obs dicts of all arenas in one message
            if isinstance(arena, BrawlArena):  # Arena v2: full-information seven-tank dict
                batch = build_obs_dicts_v2(arena, side, fresh)
            else:
                batch = build_obs_dicts(arena, side, obs, fresh)
            self._conn.send(("act", batch))
            # 3. wait for the actions; a program that hangs is killed
            if not self._conn.poll(self.step_timeout):
                self._kill(f"step exceeded {self.step_timeout}s")
                return noop
            _, actions, errors, last_error = self._conn.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            self._kill(f"worker crashed: {exc}")
            return noop
        # 4. count the exceptions raised in act() (those arenas got the idle action)
        self.errors += errors
        if last_error:
            self.last_error = last_error
        return torch.tensor(actions, dtype=torch.long, device=obs.device)

    def clone(self, num_envs: int) -> "CodeController":
        """A new controller (and worker) running the same program on ``num_envs`` arenas."""
        return CodeController(self.code, self.name, num_envs, self.step_timeout, self.mem_mb)

    def close(self) -> None:
        """Stop the worker process."""
        if self._proc.is_alive():
            try:
                self._conn.send(("close",))
            except (BrokenPipeError, OSError):
                pass  # the worker already went away
            self._proc.join(timeout=1.0)
            if self._proc.is_alive():
                self._proc.kill()
