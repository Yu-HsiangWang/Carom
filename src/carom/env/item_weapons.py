"""Power-up weapons for Arena v2: laser, homing missile, fragmentation shell and mine, plus how
rapid fire and triple shot change the trigger.

Damage comes back as ``[N, shooter, target]`` float matrices (a fragment deals 1; laser,
missile and mine deal ``icfg.lethal``) that ``BrawlArena`` adds to the shell hits, so shields
and kill credit work the same for every weapon.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch

from carom.env.config import EnvConfig
from carom.env.items import FRAG, HOMING, LASER, LASER_POINTS, MINE, ItemConfig, ItemState
from carom.env.physics import _MUZZLE_GAP, cell_is_wall
from carom.env.state import ArenaState

_LASER_STEP = 0.05  # metres between wall samples along a beam
_NEAR = 1.5  # a missile steers straight at a target this close
_LASER_TTL = 0.3  # seconds a beam stays drawn
_INF = 1e4  # "infinite" distance or age


def _unit(angle: torch.Tensor) -> torch.Tensor:
    """Unit vectors ``[..., 2]`` at ``angle``."""
    return torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)


def trigger_buffs(it: ItemState, fire: torch.Tensor) -> torch.Tensor:
    """Triple shot turns every trigger pull into a three-shell fan."""
    return torch.where((it.triple > 0) & (fire > 0), torch.full_like(fire, 3), fire)


def buffs_after_fire(it: ItemState, s: ArenaState, shots_before: torch.Tensor, cfg: EnvConfig,
                     icfg: ItemConfig) -> None:
    """Shorter reloads for tanks that just fired under rapid fire or triple shot."""
    fired = s.shots > shots_before
    # Rapid fire scales every reload so that a full volley reloads in rapid_volley_cooldown.
    scale = icfg.rapid_volley_cooldown / cfg.volley_cooldown
    s.reload.copy_(torch.where(fired & (it.rapid > 0), s.reload * scale, s.reload))
    # Triple shot: the three-shell fan reloads like a single shell.
    capped = torch.minimum(s.reload, torch.full_like(s.reload, cfg.reload_time))
    s.reload.copy_(torch.where(fired & (it.triple > 0), capped, s.reload))


def use_weapons(it: ItemState, s: ArenaState, fire: torch.Tensor, cfg: EnvConfig,
                icfg: ItemConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Tanks that pull the trigger while holding a weapon use it instead of firing shells.

    Args:
        it: Power-up state; weapons are spent and launched in place.
        s: Arena state; reloads restart in place.
        fire: Trigger ``[N, K]`` (volley size, 0 = no shot).
        cfg: Environment rules.
        icfg: Power-up tuning.

    Returns:
        The trigger with those pulls removed, and the laser damage ``[N, shooter, target]``.
    """
    n, k = s.pos.shape[:2]
    dmg = torch.zeros(n, k, k, device=s.pos.device)
    # 1. who uses a weapon: alive and reloaded, holding one, trigger pulled
    want = (fire > 0) & (it.held > 0) & s.alive & (s.reload <= 0)
    if not bool(want.any()):
        return fire, dmg
    # 2. nothing comes out of a barrel inside a wall (the pull is used up all the same)
    direction = _unit(s.heading + s.turret_rel)
    muzzle = s.pos + (cfg.tank_radius + _MUZZLE_GAP) * direction
    use = want & ~cell_is_wall(s.walls, muzzle[..., 0], muzzle[..., 1])
    # 3. the laser hits at once
    laser = use & (it.held == LASER)
    if bool(laser.any()):
        dmg += _fire_lasers(it, s, laser, muzzle, direction, cfg, icfg)
    # 4. a missile or fragmentation shell leaves the muzzle (one of each in flight per tank;
    #    the weapon is kept while the last one flies); a mine is dropped behind the tank
    missile = use & (it.held == HOMING) & ~it.missile_on
    frag = use & (it.held == FRAG) & ~it.frag_on
    mine = use & (it.held == MINE)
    it.missile_on |= missile
    it.missile_pos.copy_(torch.where(missile.unsqueeze(-1), muzzle, it.missile_pos))
    it.missile_vel.copy_(torch.where(missile.unsqueeze(-1), icfg.missile_speed * direction,
                                     it.missile_vel))
    it.missile_age.masked_fill_(missile, 0.0)
    it.missile_target.masked_fill_(missile, -1)
    it.missile_plan_age.masked_fill_(missile, _INF)  # plan a route on the first homing step
    it.frag_on |= frag
    it.frag_pos.copy_(torch.where(frag.unsqueeze(-1), muzzle, it.frag_pos))
    it.frag_vel.copy_(torch.where(frag.unsqueeze(-1), icfg.frag_speed * direction, it.frag_vel))
    it.frag_age.masked_fill_(frag, 0.0)
    if bool(mine.any()):
        _drop_mines(it, s, mine, cfg)
    # 5. a used weapon is spent and the tank reloads
    used = laser | missile | frag | mine
    it.held.masked_fill_(used, 0)
    s.reload.copy_(torch.where(used, torch.full_like(s.reload, cfg.reload_time), s.reload))
    return torch.where(want, torch.zeros_like(fire), fire), dmg


def _drop_mines(it: ItemState, s: ArenaState, mine: torch.Tensor, cfg: EnvConfig) -> None:
    """A mine goes just behind the hull (or under the tank against a wall), into a free slot
    or replacing the tank's oldest mine."""
    behind = s.pos - (cfg.tank_radius + 0.25) * _unit(s.heading)
    blocked = cell_is_wall(s.walls, behind[..., 0], behind[..., 1])
    spot = torch.where(blocked.unsqueeze(-1), s.pos, behind)
    age = torch.where(it.mine_on, it.mine_age, torch.full_like(it.mine_age, _INF))
    slot = age.argmax(-1)  # a free slot (age inf) first, else the oldest mine
    onehot = torch.nn.functional.one_hot(slot, it.mine_on.shape[-1]).bool() & mine.unsqueeze(-1)
    it.mine_on |= onehot
    it.mine_pos.copy_(torch.where(onehot.unsqueeze(-1), spot.unsqueeze(2), it.mine_pos))
    it.mine_age.masked_fill_(onehot, 0.0)


def _segment_to_wall(walls: torch.Tensor, start: torch.Tensor, v: torch.Tensor,
                     left: torch.Tensor, ts: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample each beam segment every ``_LASER_STEP`` metres: it ends just before the first
    sample inside a wall, or where the beam's length runs out.

    Args:
        walls: Wall grid of each beam's arena ``[R, G, G]``.
        start: Segment start points ``[R, 2]``.
        v: Unit beam directions ``[R, 2]``.
        left: Beam length left ``[R]``.
        ts: Distances of the samples along a segment ``[T]``.

    Returns:
        The segment lengths ``[R]``, whether a wall stops each segment, and the first sample
        inside that wall ``[R, 2]`` (where the beam reflects).
    """
    pts = start.unsqueeze(1) + ts.view(1, -1, 1) * v.unsqueeze(1)
    wall = cell_is_wall(walls, pts[..., 0], pts[..., 1]) & (ts.view(1, -1) <= left.view(-1, 1))
    has_wall = wall.any(1)
    first = wall.float().argmax(1)
    seg_len = torch.where(has_wall, ts[first] - _LASER_STEP, left).clamp(min=0.0)
    inside = pts[torch.arange(len(start), device=start.device), first]
    return seg_len, has_wall, inside


def _ray_circle_hits(centres: torch.Tensor, start: torch.Tensor, v: torch.Tensor,
                     seg_len: torch.Tensor, r: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Beam segments against tank circles of radius ``r`` (centres ``[R, K, 2]``): where each
    segment enters each circle ``[R, K]``, and whether it does so within the segment.

    ``along`` is the centre's distance along the beam, ``perp2`` its squared distance from the
    beam line, ``entry`` where the beam enters the circle.
    """
    rel = centres - start.unsqueeze(1)
    along = (rel * v.unsqueeze(1)).sum(-1)
    perp2 = (rel * rel).sum(-1) - along**2
    entry = along - torch.sqrt((r * r - perp2).clamp(min=0.0))
    return entry, (perp2 < r * r) & (along > 0) & (entry <= seg_len.unsqueeze(1))


def _reflect(walls: torch.Tensor, v: torch.Tensor, inside: torch.Tensor, end: torch.Tensor
             ) -> torch.Tensor:
    """Beam directions ``v [R, 2]`` reflected off the wall sample ``inside`` past the segment
    end ``end`` with the shells' axis rule: flip the axis whose one-axis move enters the wall
    (both at a corner, where neither does)."""
    wx = cell_is_wall(walls, inside[:, 0], end[:, 1])
    wy = cell_is_wall(walls, end[:, 0], inside[:, 1])
    corner = ~wx & ~wy
    return v * torch.stack([1.0 - 2.0 * (wx | corner).float(), 1.0 - 2.0 * (wy | corner).float()],
                           dim=-1)


def _fire_lasers(it: ItemState, s: ArenaState, laser: torch.Tensor, muzzle: torch.Tensor,
                 direction: torch.Tensor, cfg: EnvConfig, icfg: ItemConfig) -> torch.Tensor:
    """Instant beams that reflect off walls up to ``laser_bounces`` times; each kills the
    first living tank it touches (its owner only after a bounce). Paths are kept for drawing.

    Args:
        laser: Bool ``[N, K]``: tanks firing a laser now.
        muzzle: Beam start points ``[N, K, 2]``.
        direction: Unit beam directions ``[N, K, 2]``.

    Returns:
        Laser damage ``[N, shooter, target]``.
    """
    # One row per beam.
    n_idx, t_idx = laser.nonzero(as_tuple=True)
    dev = s.pos.device
    count, k = len(n_idx), s.pos.shape[1]
    rows = torch.arange(count, device=dev)
    walls, centres, alive = s.walls[n_idx], s.pos[n_idx], s.alive[n_idx]
    start, v = muzzle[n_idx, t_idx], direction[n_idx, t_idx]  # segment start, unit direction
    left = torch.full((count,), icfg.laser_length, device=dev)  # beam length left
    target = torch.full((count,), -1, dtype=torch.long, device=dev)
    active = torch.ones(count, dtype=torch.bool, device=dev)
    path = torch.zeros(count, LASER_POINTS, 2, device=dev)
    path[:, 0] = start
    points = torch.ones(count, dtype=torch.long, device=dev)
    ts = _LASER_STEP * torch.arange(1, math.ceil(icfg.laser_length / _LASER_STEP) + 1, device=dev)
    r = cfg.tank_radius
    own = torch.arange(k, device=dev).view(1, k) == t_idx.view(-1, 1)
    for seg in range(icfg.laser_bounces + 1):
        # 1. sample the segment every _LASER_STEP metres: it ends just before the first wall
        seg_len, has_wall, inside = _segment_to_wall(walls, start, v, left, ts)
        # 2. ray against the circles of the living tanks (the owner's only after a bounce)
        entry, hit = _ray_circle_hits(centres, start, v, seg_len, r)
        hit = hit & alive
        if seg == 0:
            hit &= ~own
        hit &= active.unsqueeze(1)
        # 3. the nearest tank hit stops the beam
        entry = torch.where(hit, entry, torch.full_like(entry, _INF))
        best = entry.argmin(1)
        got = hit.any(1)
        target = torch.where(got, best, target)
        # 4. keep the end point of this segment for drawing
        end_len = torch.where(got, entry[rows, best].clamp(min=0.0), seg_len)
        end = start + end_len.unsqueeze(-1) * v
        slot = points.clamp(max=LASER_POINTS - 1)
        path[rows, slot] = torch.where(active.unsqueeze(-1), end, path[rows, slot])
        points = points + active.long()
        # 5. reflect off the wall with the shells' axis rule and go on with the length left
        v = _reflect(walls, v, inside, end)
        left = left - seg_len
        start = end
        active &= ~got & has_wall
        if not bool(active.any()):
            break
    it.laser_path[n_idx, t_idx] = path
    it.laser_points[n_idx, t_idx] = points.clamp(max=LASER_POINTS)
    it.laser_ttl[n_idx, t_idx] = _LASER_TTL
    dmg = torch.zeros(s.pos.shape[0], k, k, device=dev)
    hit_rows = target >= 0
    dmg.index_put_((n_idx[hit_rows], t_idx[hit_rows], target[hit_rows]),
                   torch.full((int(hit_rows.sum()),), float(icfg.lethal), device=dev),
                   accumulate=True)
    return dmg


def _bounce_move(pos: torch.Tensor, vel: torch.Tensor, walls: torch.Tensor, dt: float
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shell-style motion for ``pos/vel [N, ...]``: reflect off wall cells (axis rule).
    Returns new position, new velocity, and whether a wall was hit this step."""
    new = pos + vel * dt
    in_wall = cell_is_wall(walls, new[..., 0], new[..., 1])
    wx = cell_is_wall(walls, new[..., 0], pos[..., 1])
    wy = cell_is_wall(walls, pos[..., 0], new[..., 1])
    corner = ~wx & ~wy
    flip = torch.stack([(in_wall & (wx | corner)).float(), (in_wall & (wy | corner)).float()], -1)
    return torch.where(in_wall.unsqueeze(-1), pos, new), vel * (1.0 - 2.0 * flip), in_wall


def _first_hit(prev: torch.Tensor, new: torch.Tensor, tanks: torch.Tensor, ok: torch.Tensor,
               r: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Segments ``[N, A, B, 2]`` against tank centres ``[N, K, 2]`` where ``ok [N, A, B, K]``:
    the first tank each segment touches and whether there is one."""
    n, k = tanks.shape[:2]
    seg = (new - prev).unsqueeze(3)
    c = tanks.view(n, 1, 1, k, 2)
    # Closest point to each centre on each segment: prev + u * seg, u clamped to [0, 1].
    u = (((c - prev.unsqueeze(3)) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)).clamp(0, 1)
    close = (c - (prev.unsqueeze(3) + u.unsqueeze(-1) * seg)).norm(dim=-1) < r
    hit = close & ok
    u = torch.where(hit, u, torch.full_like(u, 2.0))
    return u.argmin(-1), hit.any(-1)


def _distance_field(walls: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """Maze (4-neighbour) distance from cell ``start [M, 2]`` to every cell, ``[M, G, G]``.

    A breadth-first search done as repeated relaxation: each sweep lowers every free cell to
    1 + its smallest neighbour distance where that is shorter, until nothing changes (checked
    every 8 sweeps) or after 3 * G sweeps. Walls and unreached cells keep ``_INF``.
    """
    m, g, _ = walls.shape
    dist = torch.full((m, g, g), _INF, device=walls.device)
    dist[torch.arange(m, device=walls.device), start[:, 0], start[:, 1]] = 0.0
    free = ~walls
    for i in range(3 * g):
        pad = torch.nn.functional.pad(dist, (1, 1, 1, 1), value=_INF)
        nearest = torch.minimum(torch.minimum(pad[:, :-2, 1:-1], pad[:, 2:, 1:-1]),
                                torch.minimum(pad[:, 1:-1, :-2], pad[:, 1:-1, 2:])) + 1.0
        new = torch.where(free, torch.minimum(dist, nearest), torch.full_like(dist, _INF))
        if i % 8 == 7 and torch.equal(new, dist):
            break
        dist = new
    return dist


def _steer_missiles(it: ItemState, s: ArenaState, homing: torch.Tensor, icfg: ItemConfig,
                    dt: float) -> None:
    """Point homing missiles at the next cell on the maze path to the nearest living tank."""
    # One row per homing missile.
    n_idx, o_idx = homing.nonzero(as_tuple=True)
    dev = s.pos.device
    m = len(n_idx)
    rows = torch.arange(m, device=dev)
    pos = it.missile_pos[n_idx, o_idx]
    # 1. target: the nearest living tank (the owner too)
    d = torch.where(s.alive[n_idx], (s.pos[n_idx] - pos.unsqueeze(1)).norm(dim=-1),
                    torch.full((m, s.pos.shape[1]), _INF, device=dev))
    target = d.argmin(1)
    has_target = d.min(1).values < _INF
    # 2. a new maze distance field to the target's cell when the target changed or the
    #    field is ``missile_replan`` seconds old
    it.missile_plan_age[n_idx, o_idx] += dt
    stale = it.missile_plan_age[n_idx, o_idx] >= icfg.missile_replan
    replan = (target != it.missile_target[n_idx, o_idx]) | stale
    replan &= has_target
    g = s.walls.shape[-1]
    target_pos = s.pos[n_idx, target]
    if bool(replan.any()):
        r = replan.nonzero().squeeze(1)
        cell = target_pos[r].floor().long().clamp(0, g - 1)
        it.missile_field[n_idx[r], o_idx[r]] = _distance_field(s.walls[n_idx[r]], cell)
        it.missile_plan_age[n_idx[r], o_idx[r]] = 0.0
    it.missile_target[n_idx, o_idx] = torch.where(has_target, target,
                                                  it.missile_target[n_idx, o_idx])
    # 3. aim at the centre of the neighbouring cell with the smallest maze distance (the
    #    missile's own cell if no neighbour is reachable), or straight at a target within _NEAR
    field = it.missile_field[n_idx, o_idx]  # [M, G, G]
    cell = pos.floor().long().clamp(0, g - 1)
    best_dist = torch.full((m,), _INF, device=dev)
    best = cell.float() + 0.5
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = (cell[:, 0] + dx).clamp(0, g - 1), (cell[:, 1] + dy).clamp(0, g - 1)
        neighbour_dist = field[rows, nx, ny]
        better = neighbour_dist < best_dist
        best_dist = torch.where(better, neighbour_dist, best_dist)
        best = torch.where(better.unsqueeze(-1), torch.stack([nx, ny], -1).float() + 0.5, best)
    near = (target_pos - pos).norm(dim=-1) < _NEAR
    aim = torch.where(near.unsqueeze(-1), target_pos, best)
    # 4. full speed towards the aim point; without a target the missile flies on
    way = aim - pos
    way = way / way.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    vel = torch.where(has_target.unsqueeze(-1), icfg.missile_speed * way,
                      it.missile_vel[n_idx, o_idx])
    it.missile_vel[n_idx, o_idx] = vel


def _step_missiles(it: ItemState, s: ArenaState, cfg: EnvConfig, icfg: ItemConfig, dt: float,
                   dmg: torch.Tensor) -> None:
    """Missiles fly straight for ``missile_straight`` seconds, then home in; they bounce off
    walls and kill the first tank they touch (their owner only once homing)."""
    on = it.missile_on
    if not bool(on.any()):
        return
    it.missile_age.add_(dt * on.float())
    homing = on & (it.missile_age >= icfg.missile_straight)
    if bool(homing.any()):
        _steer_missiles(it, s, homing, icfg, dt)
    prev = it.missile_pos.clone()
    pos, vel, _ = _bounce_move(prev, it.missile_vel, s.walls, dt)
    k = s.pos.shape[1]
    own = torch.eye(k, dtype=torch.bool, device=s.pos.device).view(1, k, 1, k)
    ok = s.alive.view(-1, 1, 1, k) & on.unsqueeze(-1).unsqueeze(-1) & (
        ~own | homing.view(-1, k, 1, 1))
    tgt, hit = _first_hit(prev.unsqueeze(2), pos.unsqueeze(2), s.pos, ok, cfg.tank_radius)
    tgt, hit = tgt.squeeze(2), hit.squeeze(2)
    _credit(dmg, hit, tgt, float(icfg.lethal))
    it.missile_pos.copy_(pos)
    it.missile_vel.copy_(vel)
    it.missile_on &= ~hit & (it.missile_age <= icfg.missile_life)


def _credit(dmg: torch.Tensor, hit: torch.Tensor, tgt: torch.Tensor, amount: float) -> None:
    """``dmg[n, owner, tgt] += amount`` wherever ``hit [N, K, ...]``."""
    idx = hit.nonzero(as_tuple=True)
    if len(idx[0]):
        dmg.index_put_((idx[0], idx[1], tgt[idx]),
                       torch.full((len(idx[0]),), amount, device=dmg.device), accumulate=True)


def _step_frags(it: ItemState, s: ArenaState, cfg: EnvConfig, icfg: ItemConfig, dt: float,
                dmg: torch.Tensor) -> None:
    """Fragmentation shells bounce off walls and deal 1 to a tank they touch (not their
    owner); on a hit or when the fuse runs out they burst into ``FRAGMENTS`` fragments, which
    fly straight, deal 1 to any tank they touch (their owner too) and stop at walls."""
    on = it.frag_on
    if bool(on.any()):
        # 1. move the shells and credit their hits
        it.frag_age.add_(dt * on.float())
        prev = it.frag_pos.clone()
        pos, vel, _ = _bounce_move(prev, it.frag_vel, s.walls, dt)
        k = s.pos.shape[1]
        own = torch.eye(k, dtype=torch.bool, device=s.pos.device).view(1, k, 1, k)
        ok = s.alive.view(-1, 1, 1, k) & on.view(-1, k, 1, 1) & ~own
        tgt, hit = _first_hit(prev.unsqueeze(2), pos.unsqueeze(2), s.pos, ok, cfg.tank_radius)
        tgt, hit = tgt.squeeze(2), hit.squeeze(2)
        _credit(dmg, hit, tgt, 1.0)
        it.frag_pos.copy_(pos)
        it.frag_vel.copy_(vel)
        # 2. burst: fragments evenly spaced around the circle, the ring turned by a random
        #    offset (drawn from torch's global generator)
        burst = on & (hit | (it.frag_age >= icfg.frag_fuse))
        if bool(burst.any()):
            n_frag = it.bits_on.shape[-1]
            offset = torch.rand(burst.shape, device=s.pos.device) * (2 * math.pi / n_frag)
            ang = offset.unsqueeze(-1) + torch.arange(n_frag, device=s.pos.device) * (
                2 * math.pi / n_frag)
            b = burst.unsqueeze(-1)
            it.bits_on |= b
            it.bits_pos.copy_(torch.where(b.unsqueeze(-1), it.frag_pos.unsqueeze(2), it.bits_pos))
            it.bits_vel.copy_(torch.where(b.unsqueeze(-1), icfg.fragment_speed * _unit(ang),
                                          it.bits_vel))
            it.bits_age.masked_fill_(b, 0.0)
            it.frag_on &= ~burst
    # 3. move the fragments: each ends at a hit, at a wall or after ``fragment_life`` seconds
    bits = it.bits_on
    if not bool(bits.any()):
        return
    it.bits_age.add_(dt * bits.float())
    prev = it.bits_pos.clone()
    pos, _, wall = _bounce_move(prev, it.bits_vel, s.walls, dt)
    k = s.pos.shape[1]
    ok = s.alive.view(-1, 1, 1, k) & bits.unsqueeze(-1)
    tgt, hit = _first_hit(prev, pos, s.pos, ok, cfg.tank_radius)
    _credit(dmg, hit, tgt, 1.0)
    it.bits_pos.copy_(pos)
    it.bits_on &= ~hit & ~wall & (it.bits_age <= icfg.fragment_life)


def _step_mines(it: ItemState, s: ArenaState, icfg: ItemConfig, dt: float,
                dmg: torch.Tensor) -> None:
    """An armed mine goes off when a living tank comes within ``mine_trigger``, killing every
    living tank within ``mine_blast`` (its owner too); unused mines expire."""
    on = it.mine_on
    if not bool(on.any()):
        return
    it.mine_age.add_(dt * on.float())
    armed = on & (it.mine_age >= icfg.mine_arm)
    k = s.pos.shape[1]
    d = (it.mine_pos.unsqueeze(3) - s.pos.view(-1, 1, 1, k, 2)).norm(dim=-1)  # [N, K, M, K]
    alive = s.alive.view(-1, 1, 1, k)
    fired = armed & ((d <= icfg.mine_trigger) & alive).any(-1)
    if bool(fired.any()):
        blast = fired.unsqueeze(-1) & (d <= icfg.mine_blast) & alive
        dmg.add_(float(icfg.lethal) * blast.sum(2).float())
    it.mine_on &= ~fired & (it.mine_age <= icfg.mine_life)


def step_weapons(it: ItemState, s: ArenaState, cfg: EnvConfig, icfg: ItemConfig,
                 dt: float) -> torch.Tensor:
    """One physics step of missiles, fragmentation shells, fragments and mines; returns
    their damage ``[N, shooter, target]``."""
    n, k = s.pos.shape[:2]
    dmg = torch.zeros(n, k, k, device=s.pos.device)
    _step_missiles(it, s, cfg, icfg, dt, dmg)
    _step_frags(it, s, cfg, icfg, dt, dmg)
    _step_mines(it, s, icfg, dt, dmg)
    return dmg
