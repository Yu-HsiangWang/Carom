"""Batched arena state: all tensors share a leading arena dimension N.

``TankArena`` owns one ``ArenaState``; the physics, sensors and observations read and update
it in place.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass, fields

import torch

from carom.env.config import EnvConfig


@dataclass
class ArenaState:
    """Mutable simulation state for N arenas x 2 tanks x S shell slots per tank.

    Coordinates: x right, y up, angles counter-clockwise from +x; ``walls[n, ix, iy]``
    with ``ix = floor(x)``. ``turret_rel`` is the turret angle relative to the hull.
    """

    walls: torch.Tensor  # bool [N, G, G]
    pos: torch.Tensor  # f32 [N, 2, 2]
    prev_pos: torch.Tensor  # f32 [N, 2, 2]
    heading: torch.Tensor  # f32 [N, 2]
    turret_rel: torch.Tensor  # f32 [N, 2]
    lin_vel: torch.Tensor  # f32 [N, 2]
    yaw_vel: torch.Tensor  # f32 [N, 2]
    hp: torch.Tensor  # i64 [N, 2]
    reload: torch.Tensor  # f32 [N, 2]
    shots: torch.Tensor  # i64 [N, 2]
    shell_pos: torch.Tensor  # f32 [N, 2, S, 2]
    shell_vel: torch.Tensor  # f32 [N, 2, S, 2]
    shell_active: torch.Tensor  # bool [N, 2, S]
    shell_bounces: torch.Tensor  # i64 [N, 2, S]
    shell_age: torch.Tensor  # f32 [N, 2, S]
    shell_unseen: torch.Tensor  # bool [N, 2, S]
    t: torch.Tensor  # i64 [N]
    dyn_scale: torch.Tensor  # f32 [N, 2, 3] (speed, yaw, slew multipliers)
    delay: torch.Tensor  # i64 [N, 2]
    action_hist: torch.Tensor  # i64 [N, 2, max_delay + 1, 4]

    @classmethod
    def allocate(
        cls, n: int, cfg: EnvConfig, device: torch.device | str, n_tanks: int = 2
    ) -> "ArenaState":
        """Zero-initialised state for ``n`` arenas with ``n_tanks`` tanks each (duels: 2)."""
        g, s, k = cfg.grid_size, cfg.max_shells, n_tanks
        dev = torch.device(device)

        def f32(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.float32, device=dev)

        def i64(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.long, device=dev)

        def flag(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.bool, device=dev)

        hist = i64(n, k, cfg.max_delay + 1, 4)
        hist[..., :3] = 1  # "no-op" (stop, no turn, no turret, no fire)
        return cls(
            walls=flag(n, g, g),
            pos=f32(n, k, 2),
            prev_pos=f32(n, k, 2),
            heading=f32(n, k),
            turret_rel=f32(n, k),
            lin_vel=f32(n, k),
            yaw_vel=f32(n, k),
            hp=i64(n, k) + cfg.max_hp,
            reload=f32(n, k),
            shots=i64(n, k),
            shell_pos=f32(n, k, s, 2),
            shell_vel=f32(n, k, s, 2),
            shell_active=flag(n, k, s),
            shell_bounces=i64(n, k, s),
            shell_age=f32(n, k, s),
            shell_unseen=flag(n, k, s),
            t=i64(n),
            dyn_scale=f32(n, k, 3) + 1.0,
            delay=i64(n, k),
            action_hist=hist,
        )

    @property
    def num_envs(self) -> int:
        """Number of arenas N."""
        return int(self.walls.shape[0])

    @property
    def alive(self) -> torch.Tensor:
        """Bool [N, 2]: tank has HP left."""
        return self.hp > 0

    def tensor_fields(self) -> list[str]:
        """Names of all tensor fields (for masked resets and copies)."""
        names = []
        for f in fields(self):
            names.append(f.name)
        return names
