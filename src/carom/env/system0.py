"""System 0 dodge: a shield over the drive and turn keys of every tank in every arena.

Like the web dodge reflex (``env/reflex.py``; a shield as in Alshiekh et al. 2018), it replaces
a controller's drive and turn only when they would get the tank hit, but it runs for all arenas
at once on the training GPU and tries richer escapes. Each control step:

1. trace every hazard of every arena over the look-ahead (``system0_hazards.py``);
2. plan only for the tanks some hazard can reach in time, each against only those hazards;
3. roll out the 49 two-phase ``MANEUVERS`` (plus the plan chosen last step) with the arena's
   own tank physics, testing every physics step for hits (other tanks left out, no new shots);
4. press the controller's own (drive, turn) if some safe maneuver starts with them, else the
   first keys of the closest safe maneuver, else (nothing safe) those of the maneuver hit last.

Keeping the chosen plan makes this a receding-horizon planner. With only the nine constant
moves and no plan kept, it chooses exactly what the reflex chooses.
Results: ``docs/evaluation.md``, section 3b.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from carom.env.config import EnvConfig
from carom.env.items import ItemConfig, ItemState
from carom.env.physics import wrap_angle
from carom.env.rehearsal import HORIZON_STEPS, MOVES
from carom.env.state import ArenaState
from carom.env.system0_hazards import (
    Hazards,
    TraceKernels,
    compiled_trace_kernels,
    trace_hazards,
)

Maneuver = tuple[int, int, int, int, int]  # (drive1, turn1, n1 control steps, drive2, turn2)
_DURATIONS = (2, 4, 6, 9)  # control steps of a first phase (0.13-0.6 s)
_REACH_SLACK = 0.5  # metres a tank may gain beyond top speed (wall push-out), as the reflex
# the 3 x 3 cells around a tank, as (dx, dy) offsets
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]


def _library() -> tuple[Maneuver, ...]:
    """The 49 maneuvers (9 + 16 + 16 + 8), first phases of 2-9 control steps. The order
    matters: ``choose`` breaks ties toward the earlier maneuver."""
    library: list[Maneuver] = []
    # the nine (drive, turn) moves held for the whole look-ahead
    for drive, turn in MOVES:
        library.append((drive, turn, 0, drive, turn))
    # turn in place (drive key 1 = none), then drive straight forward (2) or back (0)
    for turn in (0, 2):
        for n in _DURATIONS:
            for drive in (2, 0):
                library.append((1, turn, n, drive, 1))
    # drive while turning, then drive straight
    for drive in (2, 0):
        for turn in (0, 2):
            for n in _DURATIONS:
                library.append((drive, turn, n, drive, 1))
    # stand still, then drive straight
    for n in _DURATIONS:
        for drive in (2, 0):
            library.append((1, 1, n, drive, 1))
    return tuple(library)


MANEUVERS: tuple[Maneuver, ...] = _library()


def shift_plans(plans: torch.Tensor) -> torch.Tensor:
    """Advance plans ``[..., 5]`` by one control step: ``n1`` drops by one, and a plan whose
    first phase ends this step becomes the constant plan (drive2, turn2, 0, drive2, turn2)."""
    d1, t1, n1, d2, t2 = plans.unbind(-1)
    still_first = n1 > 1  # the first phase lasts beyond this step
    return torch.stack([torch.where(still_first, d1, d2), torch.where(still_first, t1, t2),
                        (n1 - 1) * still_first.long(), d2, t2], dim=-1)


def _cell_is_wall(flat: torch.Tensor, env: torch.Tensor, g: int, x: torch.Tensor,
                  y: torch.Tensor) -> torch.Tensor:
    """``physics.cell_is_wall`` where row r looks up the walls of arena ``env[r]``: ``flat`` is
    every arena's ``g x g`` grid flattened to ``[N, g * g]``; ``x, y`` lead with the R rows."""
    ix, iy = torch.floor(x).long(), torch.floor(y).long()
    outside = (ix < 0) | (ix >= g) | (iy < 0) | (iy >= g)
    idx = ix.clamp(0, g - 1) * g + iy.clamp(0, g - 1)
    return flat[env.view(-1, *([1] * (idx.dim() - 1))), idx] | outside


def _push_out(pos: torch.Tensor, prev: torch.Tensor, flat: torch.Tensor, env: torch.Tensor,
              offsets: torch.Tensor, g: int, r: float) -> torch.Tensor:
    """``physics._push_out_of_walls`` for positions ``[R, P, 2]``: three passes, each pushing
    every tank (radius ``r``) out of the wall cell it overlaps most."""
    for _ in range(3):
        # 1. the 3 x 3 cells around each tank, and which of them are walls
        cells = torch.floor(pos).unsqueeze(-2) + offsets  # [R, P, 9, 2]
        is_wall = _cell_is_wall(flat, env, g, cells[..., 0] + 0.5, cells[..., 1] + 0.5)
        # 2. overlap depth with each wall cell: r minus the distance from the tank's centre to
        #    the cell's nearest point (-1 for open cells)
        nearest = torch.maximum(cells, torch.minimum(pos.unsqueeze(-2), cells + 1))
        gap = pos.unsqueeze(-2) - nearest
        dist = gap.norm(dim=-1)
        depth = torch.where(is_wall, r - dist, torch.full_like(dist, -1.0))
        # 3. push straight out of the deepest overlap; a centre inside the wall (no direction
        #    to push along) goes back to where it was before the step
        max_depth, deepest = depth.max(dim=-1)
        inside = max_depth > 0
        gap_sel = gap.gather(-2, deepest[..., None, None].expand(*deepest.shape, 1, 2)).squeeze(-2)
        dist_sel = dist.gather(-1, deepest.unsqueeze(-1)).squeeze(-1)
        push = (gap_sel / dist_sel.clamp(min=1e-6).unsqueeze(-1)
                * max_depth.clamp(min=0).unsqueeze(-1))
        new = torch.where(inside.unsqueeze(-1), pos + push, pos)
        pos = torch.where((inside & (dist_sel <= 1e-6)).unsqueeze(-1), prev, new)
    return pos


def tank_step(pos: torch.Tensor, heading: torch.Tensor, lin_vel: torch.Tensor,
              yaw_vel: torch.Tensor, target_v: torch.Tensor, target_w: torch.Tensor,
              acc_v: torch.Tensor, acc_w: torch.Tensor, flat: torch.Tensor, env: torch.Tensor,
              offsets: torch.Tensor, dt: float, r: float, g: int) -> tuple[torch.Tensor, ...]:
    """One physics step of R planned tanks x P plans ``[R, P]``, each tank alone in its arena:
    the drive and turn part of ``physics.apply_actions``, ``physics.integrate``, then the
    arena's two collision passes (walls only). ``acc_v, acc_w`` are the largest changes of
    speed and yaw rate in one step; ``flat, env`` the flat wall grids [N, g * g] and each row's
    arena; ``r`` the tank radius. Returns the new position, heading, speed and yaw rate."""
    # 1. accelerate toward the target speed and yaw rate, at most acc_v and acc_w per step
    lin_vel = lin_vel + (target_v - lin_vel).clamp(-acc_v, acc_v)
    yaw_vel = yaw_vel + (target_w - yaw_vel).clamp(-acc_w, acc_w)
    # 2. drive along the current heading, then turn
    prev = pos
    step = lin_vel * dt
    pos = pos + torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1) * step.unsqueeze(-1)
    heading = wrap_angle(heading + yaw_vel * dt)
    # 3. push out of the walls, twice (the arena resolves collisions twice per physics step)
    for _ in range(2):
        pos = _push_out(pos, prev, flat, env, offsets, g, r)
    return pos, heading, lin_vel, yaw_vel


def hit_step(centre: torch.Tensor, start: torch.Tensor, seg: torch.Tensor,
             allowed: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Which plans ``[R, P]`` a hazard hits in one physics step (``physics._segment_hits``): the
    tank centre after the step ``centre [R, P, 2]`` comes within ``radius [R, 1, J]`` of a
    hazard's segment ``start [R, J, 2]`` to ``start + seg`` that is ``allowed [R, J]`` (live
    and able to hit this tank)."""
    start, seg = start.unsqueeze(1), seg.unsqueeze(1)  # [R, 1, J, 2]
    centre = centre.unsqueeze(2)  # [R, P, 1, 2]
    # u: where along the segment the point nearest the centre lies (0 = start, 1 = end)
    u = ((centre - start) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)
    closest = start + u.clamp(0.0, 1.0).unsqueeze(-1) * seg
    return (((centre - closest).norm(dim=-1) < radius) & allowed.unsqueeze(1)).any(-1)


@dataclass(frozen=True)
class Kernels:
    """The per-physics-step functions System 0 loops over; ``compiled_kernels`` fuses each into
    a few GPU kernels (the eager ones are the reference the tests check)."""

    tank: Callable[..., tuple[torch.Tensor, ...]] = tank_step
    hit: Callable[..., torch.Tensor] = hit_step
    trace: TraceKernels = field(default_factory=TraceKernels)


def compiled_kernels() -> Kernels:
    """``Kernels`` through ``torch.compile`` (dynamic shapes: the planned tanks vary)."""
    return Kernels(torch.compile(tank_step, dynamic=True), torch.compile(hit_step, dynamic=True),
                   compiled_trace_kernels())


@torch.no_grad()
def simulate_paths(state: ArenaState, cfg: EnvConfig, env: torch.Tensor, tank: torch.Tensor,
                   plans: torch.Tensor, substeps: int, kernels: Kernels | None = None
                   ) -> torch.Tensor:
    """Roll out plans with the tank physics, each planned tank alone in its arena's walls.

    Args:
        state, cfg: Arena state (N arenas) and configuration.
        env, tank: Row r plans for tank ``tank[r]`` of arena ``env[r]``, both [R].
        plans: Maneuvers (drive1, turn1, n1, drive2, turn2) of each row, [R, P, 5].
        substeps: Physics steps to roll out.
        kernels: Per-step functions (default: eager).

    Returns:
        Tank positions after each physics step, [substeps, R, P, 2].
    """
    kern = kernels or Kernels()
    num_rows, num_plans = plans.shape[:2]
    dev = plans.device
    # 1. one copy of the tank's state per plan
    pos = state.pos[env, tank].unsqueeze(1).expand(num_rows, num_plans, 2).clone()
    heading = state.heading[env, tank].unsqueeze(1).expand(num_rows, num_plans).clone()
    lin_vel = state.lin_vel[env, tank].unsqueeze(1).expand(num_rows, num_plans).clone()
    yaw_vel = state.yaw_vel[env, tank].unsqueeze(1).expand(num_rows, num_plans).clone()
    scale = state.dyn_scale[env, tank]  # the tank's speed and yaw multipliers
    speed_scale = scale[:, :1].expand(num_rows, num_plans)
    yaw_scale = scale[:, 1:2].expand(num_rows, num_plans)
    # 2. the keys at every physics step: (drive1, turn1) for n1 control steps, then (drive2, turn2)
    d1, t1, n1, d2, t2 = plans.unbind(-1)
    first_phase = (torch.arange(substeps, device=dev) // cfg.action_repeat)[:, None, None] < n1
    drive, turn = torch.where(first_phase, d1, d2), torch.where(first_phase, t1, t2)  # [H, R, P]
    # 3. the speed and yaw rate those keys ask for, and the acceleration limits (apply_actions)
    target_v = torch.where(drive == 2, cfg.max_speed * speed_scale, torch.zeros_like(speed_scale))
    target_v = torch.where(drive == 0, -cfg.reverse_frac * cfg.max_speed * speed_scale, target_v)
    target_w = (1 - turn).float() * cfg.max_yaw_rate * yaw_scale
    acc_v, acc_w = cfg.lin_accel * speed_scale * cfg.dt, cfg.yaw_accel * yaw_scale * cfg.dt
    g = state.walls.shape[-1]
    flat = state.walls.reshape(state.walls.shape[0], g * g)
    offsets = torch.tensor(_OFFSETS, dtype=pos.dtype, device=dev)
    # 4. step the physics, keeping the position after every step
    out = []
    for h in range(substeps):
        pos, heading, lin_vel, yaw_vel = kern.tank(
            pos, heading, lin_vel, yaw_vel, target_v[h], target_w[h], acc_v, acc_w, flat, env,
            offsets, cfg.dt, cfg.tank_radius, g)
        out.append(pos)
    return torch.stack(out)


@torch.no_grad()
def hazards_in_reach(hz: Hazards, state: ArenaState, cfg: EnvConfig,
                     slack: float = _REACH_SLACK, chunk: int = 11) -> torch.Tensor:
    """Which hazards ``hz`` may hit which tanks within the look-ahead: a cheap filter before
    planning. Hazard j is in reach of tank k when, in some physics step, it is live, may hit
    tank k, and passes within the distance tank k could drive by then (plus the hazard's radius
    and ``slack`` metres). ``chunk`` physics steps at a time bound the memory of the
    [steps, N, K, J] distances.

    Returns:
        Bool [N, K, J] (N arenas, K tanks, J hazards): hazard j may hit tank k.
    """
    n, k = state.pos.shape[:2]
    num_steps = hz.start.shape[0]
    # the fastest each tank can move: its top speed, or its current speed if that is higher
    speed = torch.maximum(state.lin_vel.abs(), cfg.max_speed * state.dyn_scale[..., 0])
    t = torch.arange(1, num_steps + 1, dtype=torch.float32, device=speed.device) * cfg.dt
    centre = state.pos[None, :, :, None]  # [1, N, K, 1, 2]
    tanks = torch.arange(k, device=speed.device)
    others = (hz.owner[:, None, :] != tanks[None, :, None])[None]  # [1, N, K, J]: not its own
    near = torch.zeros(n, k, hz.owner.shape[1], dtype=torch.bool, device=speed.device)
    for step0 in range(0, num_steps, chunk):
        window = slice(step0, step0 + chunk)
        # 1. how far each tank could be from its centre by the end of each step
        reach = (speed[None, :, :, None] * t[window, None, None, None] + hz.radius[None, :, None]
                 + slack)
        # 2. distance from each tank's centre to each hazard's segment in each step
        start = hz.start[window].unsqueeze(2)  # [h, N, 1, J, 2]
        seg = hz.end[window].unsqueeze(2) - start
        u = ((centre - start) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)
        dist = (centre - (start + u.clamp(0.0, 1.0).unsqueeze(-1) * seg)).norm(dim=-1)
        # 3. in reach: a live hazard that may hit the tank comes within reach in some step
        allowed = others | hz.may_hit_owner[window, :, None, :]
        near |= ((dist < reach) & allowed & hz.live[window, :, None, :]).any(0)
    return near


@torch.no_grad()
def first_hits(hz: Hazards, paths: torch.Tensor, env: torch.Tensor, tank: torch.Tensor,
               near: torch.Tensor | None = None, kernels: Kernels | None = None
               ) -> torch.Tensor:
    """First physics step at which each rolled-out plan is hit.

    Args:
        hz: Hazards of every arena (``trace_hazards``).
        paths: Tank positions after each physics step (``simulate_paths``), [H, R, P, 2].
        env, tank: The arena and tank of each row, [R].
        near: Bool [R, J], the hazards that can reach each row's tank (default: all).
        kernels: Per-step functions (default: eager).

    Returns:
        Long [R, P]: the first physics step with a hit, -1 when the plan is never hit.
    """
    kern = kernels or Kernels()
    num_steps, num_rows, num_plans = paths.shape[:3]
    never = torch.full((num_rows, num_plans), -1, dtype=torch.long, device=paths.device)
    num_hazards = hz.owner.shape[1]
    if num_rows == 0 or num_hazards == 0:
        return never
    if near is None:
        near = torch.ones(num_rows, num_hazards, dtype=torch.bool, device=paths.device)
    # 1. gather each row's near hazards to the front, cut at the most any row has (j); a row
    #    with fewer keeps some far ones, which ``allowed`` masks out
    j = int(near.sum(1).max())
    if j == 0:
        return never
    order = torch.argsort((~near).to(torch.uint8), dim=1, stable=True)[:, :j]  # [R, j]
    arena = env.unsqueeze(1)  # [R, 1]
    own = hz.owner[arena, order] == tank.unsqueeze(1)
    radius = hz.radius[arena, order].unsqueeze(1)  # [R, 1, j]
    start = hz.start[:, arena, order]  # [H, R, j, 2]
    seg = hz.end[:, arena, order] - start
    # a hazard counts when near and live, and when not the tank's own unless it may hit its owner
    allowed = (near.gather(1, order) & hz.live[:, arena, order]
               & (~own | hz.may_hit_owner[:, arena, order]))
    # 2. test every physics step, then take the first step with a hit
    hits_per_step = []
    for h in range(num_steps):
        hits_per_step.append(kern.hit(paths[h], start[h], seg[h], allowed[h], radius))
    hits = torch.stack(hits_per_step)  # [H, R, P]
    return torch.where(hits.any(0), hits.to(torch.uint8).argmax(0), never)


def _move_index() -> torch.Tensor:
    """Long [3, 3]: entry [drive, turn] is the index of that move in MOVES."""
    rows = []
    for drive in range(3):
        row = []
        for turn in range(3):
            row.append(MOVES.index((drive, turn)))
        rows.append(row)
    return torch.tensor(rows)


_MOVE_INDEX = _move_index()


def choose(first: torch.Tensor, plans: torch.Tensor, net: torch.Tensor, rep: int
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the (drive, turn) each planned tank presses.

    Keep the controller's keys when some safe plan starts with them; else press the first keys
    of the closest safe plan (the reflex's ``closeness``); else, with nothing safe, those of
    the plan hit at the latest control step. Ties go to the earlier plan.

    Args:
        first: First-hit physics step of each plan, -1 when safe, [R, P].
        plans: The plans (drive1, turn1, n1, drive2, turn2), [R, P, 5].
        net: The controller's own (drive, turn), [R, 2].
        rep: Physics steps per control step.

    Returns:
        keys: The (drive, turn) to press, [R, 2].
        pick: The index of the plan those keys start, [R].
    """
    num_rows, num_plans = first.shape
    # the keys each plan presses first: phase 1's if it lasts a step or more, else phase 2's
    lead = torch.where((plans[..., 2] > 0).unsqueeze(-1), plans[..., :2], plans[..., 3:])
    safe = first < 0
    same = (lead == net.unsqueeze(1)).all(-1)  # the plan starts with the controller's keys
    plan_idx = torch.arange(num_plans, device=first.device).expand(num_rows, num_plans)
    # The reflex's ``closeness`` as one integer, smaller = closer to the controller's keys:
    # drive changed (1000), turn changed (100), key steps (10 each), then the MOVES order (< 9)
    drive_steps = (lead[..., 0] - net[:, :1]).abs()
    turn_steps = (lead[..., 1] - net[:, 1:]).abs()
    order = _MOVE_INDEX.to(first.device)[lead[..., 0], lead[..., 1]]
    close = ((drive_steps > 0).long() * 1000 + (turn_steps > 0).long() * 100
             + (drive_steps + turn_steps) * 10 + order)  # < 2000
    excluded = torch.full_like(plan_idx, 1 << 40)  # above every score below
    # 1. keep: the first safe plan that starts with the controller's keys
    keep = torch.where(safe & same, plan_idx, excluded).argmin(-1)
    # 2. nearest: the closest safe plan
    nearest = torch.where(safe, close * num_plans + plan_idx, excluded).argmin(-1)
    # 3. last: the plan hit at the latest control step, ties to the closest
    last = (-(first // rep) * (2000 * num_plans) + close * num_plans + plan_idx).argmin(-1)
    kept, any_safe = (safe & same).any(-1), safe.any(-1)
    pick = torch.where(kept, keep, torch.where(any_safe, nearest, last))
    first_keys = lead[torch.arange(num_rows, device=first.device), pick]
    keys = torch.where(kept.unsqueeze(-1), net, first_keys)
    return keys, pick


class DodgeShield:
    """System 0's dodge over all arenas: ``shield(state, actions[, items])`` returns the actions
    with (drive, turn) swapped where needed and which tanks changed.

    Args:
        cfg: Arena configuration.
        icfg: Power-up configuration (its hazards count when ``cfg.items`` is on).
        maneuvers: The plan library (default: the 49 ``MANEUVERS``).
        steps: Look-ahead in control steps.
        follow: Keep each tank's chosen plan as a candidate for the next step (``reset``).
        slack: Metres a tank may gain beyond its top speed (``hazards_in_reach``).
        kernels: Per-step functions (``compiled_kernels()`` on a GPU).
    """

    def __init__(self, cfg: EnvConfig, icfg: ItemConfig | None = None,
                 maneuvers: Sequence[Maneuver] = MANEUVERS, steps: int = HORIZON_STEPS,
                 follow: bool = True, slack: float = _REACH_SLACK,
                 kernels: Kernels | None = None) -> None:
        self.cfg, self.icfg = cfg, icfg or ItemConfig()
        self.lib = torch.tensor(list(maneuvers), dtype=torch.long)  # [P, 5]
        self.steps, self.follow, self.slack = steps, follow, slack
        self.kernels = kernels or Kernels()
        # each tank's kept plan [N, K, 5] and whether it has one [N, K], sized at the first call
        self.plan = torch.zeros(0, 0, 5, dtype=torch.long)
        self.has_plan = torch.zeros(0, 0, dtype=torch.bool)

    def reset(self, mask: torch.Tensor) -> None:
        """Forget the plans of arenas ``mask [N]`` (a new match started there)."""
        if self.has_plan.numel():
            self.has_plan[mask.to(self.has_plan.device)] = False

    @torch.no_grad()
    def __call__(self, state: ArenaState, actions: torch.Tensor, items: ItemState | None = None,
                 only: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Shield one control step of every arena.

        Args:
            state: Arena state (N arenas, K tanks).
            actions: Long [N, K, 4] (drive, turn, turret, fire) from the controller (not changed).
            items: Power-up state (used when ``cfg.items`` is on).
            only: Bool [N, K], the tanks to shield (default: every tank).

        Returns:
            The new actions, and bool [N, K]: the tanks whose keys were replaced.
        """
        n, k = actions.shape[:2]
        dev = actions.device
        if self.has_plan.shape != (n, k) or self.has_plan.device != dev:
            self.plan = torch.zeros(n, k, 5, dtype=torch.long, device=dev)
            self.has_plan = torch.zeros(n, k, dtype=torch.bool, device=dev)
        out, changed = actions.clone(), torch.zeros(n, k, dtype=torch.bool, device=dev)
        substeps = self.steps * self.cfg.action_repeat
        # 1. trace every hazard of every arena over the look-ahead
        hz = trace_hazards(state, self.cfg, substeps, items if self.cfg.items else None,
                           self.icfg, self.kernels.trace)
        # 2. plan only for living tanks some hazard can reach; the others drop their plans
        near = hazards_in_reach(hz, state, self.cfg, self.slack)
        threatened = near.any(-1) & state.alive
        if only is not None:
            threatened &= only.to(dev)
        self.has_plan &= threatened
        env, tank = threatened.nonzero(as_tuple=True)
        if len(env) == 0:
            return out, changed
        # 3. the candidates: the library, plus the plan kept from last step (without one, the
        #    controller's keys held for the whole look-ahead)
        net = actions[env, tank, :2]
        if self.lib.device != dev:
            self.lib = self.lib.to(dev)
        plans = self.lib.expand(len(env), -1, -1)
        if self.follow:
            hold = torch.cat([net, torch.zeros_like(net[:, :1]), net], dim=-1)
            kept = torch.where(self.has_plan[env, tank].unsqueeze(-1), self.plan[env, tank], hold)
            plans = torch.cat([plans, kept.unsqueeze(1)], dim=1)
        # 4. roll out every candidate and find its first hit
        paths = simulate_paths(state, self.cfg, env, tank, plans, substeps, self.kernels)
        first = first_hits(hz, paths, env, tank, near[env, tank], self.kernels)
        # 5. choose the keys and write them into the actions
        keys, pick = choose(first, plans, net, self.cfg.action_repeat)
        out[env, tank, :2] = keys
        changed[env, tank] = (keys != net).any(-1)
        # 6. keep the chosen plan, one control step on, for the next call
        if self.follow:
            chosen = plans[torch.arange(len(env), device=dev), pick]
            self.plan[env, tank] = shift_plans(chosen)
            self.has_plan[env, tank] = True
        return out, changed
