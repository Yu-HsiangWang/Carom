"""Power-ups on the field (Arena v2): spawning, expiry, pickup, and the buff timers.

Called once per control step after the tanks have moved. A power-up appears on a random free
cell at least ``spawn_clearance`` metres from every living tank and every other power-up, and
vanishes after ``lifetime`` seconds. A living tank whose centre comes within
``pickup_radius`` takes it (the nearest one, if several): weapons fill the tank's weapon slot
(replacing what it held), rapid fire and triple shot start their timers, a shield arms.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math

import torch

from carom.env.items import RAPID, SHIELD, TRIPLE, WEAPONS, ItemConfig, ItemState
from carom.env.state import ArenaState

_CANDIDATES = 48  # random cells considered per drop


def _timers(it: ItemState, dt: float) -> None:
    """Count down buffs, shields and laser drawing; an expired beam is no longer drawn."""
    for t in (it.rapid, it.triple, it.shield, it.laser_ttl):
        t.sub_(dt).clamp_(min=0.0)
    it.laser_points.masked_fill_(it.laser_ttl <= 0, 0)


def _spawn(it: ItemState, s: ArenaState, icfg: ItemConfig, gen: torch.Generator | None) -> None:
    """New power-ups where the spawn clock ran out and a field slot is free."""
    dev = s.pos.device
    free_slot = it.field_type == 0
    due = (it.spawn_in <= 0) & free_slot.any(1)
    # 1. every clock that ran out restarts at a random interval (with or without a drop)
    lo, hi = icfg.spawn_every
    reset = it.spawn_in <= 0
    it.spawn_in.copy_(torch.where(reset, lo + (hi - lo) * torch.rand(
        it.spawn_in.shape, generator=gen, device=dev), it.spawn_in))
    if not bool(due.any()):
        return
    # 2. random candidate cells; the first free one at least ``spawn_clearance`` from every
    #    living tank and power-up, else the free one farthest from them
    idx = due.nonzero().squeeze(1)
    walls = s.walls[idx]
    m, g, _ = walls.shape
    flat = walls.reshape(m, g * g)
    scores = torch.rand(m, g * g, generator=gen, device=dev).masked_fill(flat, -1)
    cand = scores.topk(_CANDIDATES, dim=1).indices
    centre = torch.stack([(cand // g).float() + 0.5, (cand % g).float() + 0.5], dim=-1)
    blockers = torch.cat([s.pos[idx], it.field_pos[idx]], dim=1)  # [m, K + F, 2]
    live = torch.cat([s.alive[idx], it.field_type[idx] > 0], dim=1)
    d = torch.cdist(centre, blockers)
    d = torch.where(live.unsqueeze(1), d, torch.full_like(d, math.inf)).amin(-1)
    ok = ~flat.gather(1, cand) & (d >= icfg.spawn_clearance)
    far = torch.where(~flat.gather(1, cand), d, torch.full_like(d, -1.0))
    pick = torch.where(ok.any(1), ok.float().argmax(1), far.argmax(1))
    pos = centre[torch.arange(m, device=dev), pick]
    # 3. a random type (1..7) in the first free field slot
    slot = free_slot[idx].float().argmax(1)
    kind = torch.randint(1, 8, (m,), generator=gen, device=dev)
    it.field_type[idx, slot] = kind
    it.field_pos[idx, slot] = pos
    it.field_age[idx, slot] = 0.0


def _pickup(it: ItemState, s: ArenaState, icfg: ItemConfig) -> torch.Tensor:
    """The nearest living tank within reach takes each power-up; returns how many power-ups
    each tank took, ``[N, K]`` (float)."""
    picks = torch.zeros_like(s.pos[..., 0])
    d = (it.field_pos.unsqueeze(2) - s.pos.unsqueeze(1)).norm(dim=-1)  # [N, F, K]
    reach = (d <= icfg.pickup_radius) & s.alive.unsqueeze(1) & (it.field_type > 0).unsqueeze(-1)
    if not bool(reach.any()):
        return picks
    d = torch.where(reach, d, torch.full_like(d, math.inf))
    taker = d.argmin(-1)  # [N, F]
    taken = reach.any(-1)
    weapons = torch.tensor(WEAPONS, device=s.pos.device)
    # One field slot at a time: a buff or shield starts its timer, a weapon replaces the
    # held one, and the slot empties.
    for f in range(it.field_type.shape[1]):
        got = taken[:, f]
        if not bool(got.any()):
            continue
        n = got.nonzero().squeeze(1)
        who, typ = taker[n, f], it.field_type[n, f]
        it.shield[n, who] = torch.where(typ == SHIELD, icfg.shield_time, it.shield[n, who])
        it.rapid[n, who] = torch.where(typ == RAPID, icfg.buff_time, it.rapid[n, who])
        it.triple[n, who] = torch.where(typ == TRIPLE, icfg.buff_time, it.triple[n, who])
        is_weapon = (typ.unsqueeze(-1) == weapons).any(-1)
        it.held[n, who] = torch.where(is_weapon, typ, it.held[n, who])
        it.field_type[n, f] = 0
        picks.index_put_((n, who), torch.ones_like(n, dtype=picks.dtype), accumulate=True)
    return picks


def tick_field(it: ItemState, s: ArenaState, icfg: ItemConfig, dt: float,
               gen: torch.Generator | None) -> torch.Tensor:
    """One control step of ``dt`` seconds: timers, expiry, spawns, then pickups. Returns the
    power-ups each tank picked up this step, ``[N, K]``."""
    _timers(it, dt)
    it.spawn_in.sub_(dt)
    it.field_age.add_(dt * (it.field_type > 0).float())
    it.field_type.masked_fill_(it.field_age > icfg.lifetime, 0)
    _spawn(it, s, icfg, gen)
    return _pickup(it, s, icfg)
