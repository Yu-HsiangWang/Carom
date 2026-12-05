"""Power-ups for Arena v2: the seven item types, their tuning and their batched state.

A weapon (laser, homing missile, fragmentation shell, mine) fills the tank's one weapon slot
and replaces its next trigger pull; rapid fire and triple shot are timed buffs; a shield
absorbs the next hit. ``item_field.py`` drops and picks up power-ups, ``item_weapons.py``
fires and moves the weapons, and ``ItemState`` keeps all of it as tensors over N arenas and
K tanks, like ``ArenaState``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass, fields

import torch

ITEM_NAMES: tuple[str, ...] = ("shield", "rapid", "triple", "laser", "homing", "frag", "mine")
N_ITEM_TYPES = len(ITEM_NAMES)  # type ids 1..7; 0 = none
SHIELD, RAPID, TRIPLE, LASER, HOMING, FRAG, MINE = range(1, N_ITEM_TYPES + 1)
WEAPONS: tuple[int, ...] = (LASER, HOMING, FRAG, MINE)  # held weapon ids (slot value)
FIELD_SLOTS = 3  # power-ups lying on the field at once
MINE_SLOTS = 2  # mines per tank
FRAGMENTS = 12  # fragments per fragmentation shell
LASER_POINTS = 8  # beam start + up to 7 segment ends (6 bounces) kept for rendering


@dataclass(frozen=True)
class ItemConfig:
    """Power-up tuning (seconds, metres)."""

    first_spawn: float = 6.0  # first drop of a match
    spawn_every: tuple[float, float] = (8.0, 12.0)  # uniform range between drops
    lifetime: float = 15.0  # unpicked items vanish
    pickup_radius: float = 0.6  # tank centre to item centre
    buff_time: float = 7.0  # rapid fire, triple shot
    shield_time: float = 20.0
    rapid_volley_cooldown: float = 1.0  # reload after a full volley under rapid fire
    laser_bounces: int = 6
    laser_length: float = 60.0  # a 33 m map crossed there and back
    missile_speed: float = 4.5
    missile_straight: float = 0.5  # seconds before homing starts
    missile_life: float = 8.0
    missile_replan: float = 0.25  # seconds between maze distance-field updates
    spawn_clearance: float = 3.0  # metres from tanks and other items
    frag_speed: float = 4.0
    frag_fuse: float = 1.1  # seconds until the shell bursts (unless it hits a tank first)
    fragment_speed: float = 6.0
    fragment_life: float = 0.6
    mine_arm: float = 1.0  # seconds before a mine can go off
    mine_trigger: float = 0.7  # a living tank this close sets it off
    mine_blast: float = 1.2  # every living tank this close is hit
    mine_life: float = 25.0
    lethal: int = 99  # damage of laser, missile and mine hits (kills through any HP)


@dataclass
class ItemState:
    """Mutable power-up state for N arenas with K tanks each."""

    # Power-ups lying on the field (F = FIELD_SLOTS).
    field_type: torch.Tensor  # i64 [N, F]: 0 empty, else 1..7
    field_pos: torch.Tensor  # f32 [N, F, 2]
    field_age: torch.Tensor  # f32 [N, F]
    spawn_in: torch.Tensor  # f32 [N]: seconds to the next spawn
    # What each tank holds.
    held: torch.Tensor  # i64 [N, K]: 0 or a weapon id
    rapid: torch.Tensor  # f32 [N, K]: seconds left
    triple: torch.Tensor  # f32 [N, K]
    shield: torch.Tensor  # f32 [N, K]
    # Projectiles: one missile and one fragmentation shell per tank, their fragments, mines.
    missile_on: torch.Tensor  # bool [N, K]
    missile_pos: torch.Tensor  # f32 [N, K, 2]
    missile_vel: torch.Tensor  # f32 [N, K, 2]
    missile_age: torch.Tensor  # f32 [N, K]
    missile_target: torch.Tensor  # i64 [N, K]: tank the missile chases (-1: none yet)
    missile_field: torch.Tensor  # f32 [N, K, G, G]: maze distance to the target's cell
    missile_plan_age: torch.Tensor  # f32 [N, K]: seconds since the field was computed
    frag_on: torch.Tensor  # bool [N, K]
    frag_pos: torch.Tensor  # f32 [N, K, 2]
    frag_vel: torch.Tensor  # f32 [N, K, 2]
    frag_age: torch.Tensor  # f32 [N, K]
    bits_on: torch.Tensor  # bool [N, K, 12]: fragments
    bits_pos: torch.Tensor  # f32 [N, K, 12, 2]
    bits_vel: torch.Tensor  # f32 [N, K, 12, 2]
    bits_age: torch.Tensor  # f32 [N, K, 12]
    mine_on: torch.Tensor  # bool [N, K, M]
    mine_pos: torch.Tensor  # f32 [N, K, M, 2]
    mine_age: torch.Tensor  # f32 [N, K, M]
    # The last laser beam of each tank, for drawing.
    laser_path: torch.Tensor  # f32 [N, K, 8, 2]: last beam, for rendering
    laser_points: torch.Tensor  # i64 [N, K]: points used in laser_path (0: no beam)
    laser_ttl: torch.Tensor  # f32 [N, K]: seconds the beam stays drawn

    @classmethod
    def allocate(cls, n: int, k: int, device: torch.device | str,
                 icfg: ItemConfig | None = None, grid: int = 33) -> "ItemState":
        """Empty state for ``n`` arenas of ``k`` tanks on ``grid`` x ``grid`` maps; the first
        power-up spawns after ``icfg.first_spawn`` seconds."""
        icfg = icfg or ItemConfig()
        dev = torch.device(device)

        def f32(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.float32, device=dev)

        def i64(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.long, device=dev)

        def flag(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.bool, device=dev)

        f, m, b = FIELD_SLOTS, MINE_SLOTS, FRAGMENTS
        return cls(
            field_type=i64(n, f), field_pos=f32(n, f, 2), field_age=f32(n, f),
            spawn_in=f32(n) + icfg.first_spawn,
            held=i64(n, k), rapid=f32(n, k), triple=f32(n, k), shield=f32(n, k),
            missile_on=flag(n, k), missile_pos=f32(n, k, 2), missile_vel=f32(n, k, 2),
            missile_age=f32(n, k), missile_target=i64(n, k) - 1,
            missile_field=f32(n, k, grid, grid), missile_plan_age=f32(n, k),
            frag_on=flag(n, k), frag_pos=f32(n, k, 2), frag_vel=f32(n, k, 2), frag_age=f32(n, k),
            bits_on=flag(n, k, b), bits_pos=f32(n, k, b, 2), bits_vel=f32(n, k, b, 2),
            bits_age=f32(n, k, b),
            mine_on=flag(n, k, m), mine_pos=f32(n, k, m, 2), mine_age=f32(n, k, m),
            laser_path=f32(n, k, LASER_POINTS, 2), laser_points=i64(n, k), laser_ttl=f32(n, k),
        )

    def reset_(self, idx: torch.Tensor, icfg: ItemConfig | None = None) -> None:
        """Clear arenas ``idx`` (a new match)."""
        icfg = icfg or ItemConfig()
        for f in fields(self):
            getattr(self, f.name)[idx] = 0
        self.spawn_in[idx] = icfg.first_spawn
        self.missile_target[idx] = -1

    def clear_tank_(self, mask: torch.Tensor) -> None:
        """Drop what dead tanks ``mask [N, K]`` held: weapon, buffs and shield (their shots
        and mines stay in play)."""
        for name in ("held", "rapid", "triple", "shield"):
            getattr(self, name).masked_fill_(mask, 0)
