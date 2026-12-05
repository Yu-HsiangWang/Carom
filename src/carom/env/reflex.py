"""Dodge reflex: a runtime shield over any controller's drive and turn keys.

A shield in the sense of Alshiekh et al. (2018), "Safe Reinforcement Learning via
Shielding": it sits between a controller and the arena and replaces an action only when that
action is unsafe. Safety comes from the dodge rehearsal (``env/rehearsal.py``): the nine
constant (drive, turn) moves held for ~1.5 s against the shells in flight. When the tank's own
choice is hit and some move is safe, the reflex presses the safe move closest to the choice;
when every move is hit, the one hit last, which buys time for a later tick to find a way out.
Turret and fire are never touched. Run every control step, this is a receding-horizon dodge
that can switch keys mid-dodge.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections.abc import Collection, Iterable, Sequence

import torch

from carom.env.rehearsal import MOVES, Rehearsal

# (drive, turn) with drive {0 back, 1 none, 2 forward} and turn {0 left, 1 none, 2 right}
Move = tuple[int, int]


def closeness(move: Move, chosen: Move) -> tuple[bool, bool, int, int]:
    """Sort key, smallest = closest to ``chosen``: keep the drive (only the turn changes), else
    keep the turn, else change both; then fewer key steps; then ``MOVES`` order."""
    (drive, turn), (drive0, turn0) = move, chosen
    return (drive != drive0, turn != turn0, abs(drive - drive0) + abs(turn - turn0),
            MOVES.index(move))


def dodge_move(plan: Rehearsal, chosen: Move) -> Move:
    """The (drive, turn) to press: ``chosen`` when no shell hits it, else the closest safe move,
    else (no move is safe) the move whose first hit comes last, ties to the closest."""
    hit: dict[Move, int | None] = {}  # control step of the first hit (None: never hit)
    for m in plan.moves:
        hit[(m.drive, m.turn)] = m.hit_step
    if hit.get(chosen) is None:
        return chosen

    def closeness_to_chosen(move: Move) -> tuple[bool, bool, int, int]:
        """Sort key: ``closeness`` of ``move`` to the controller's ``chosen`` move."""
        return closeness(move, chosen)

    safe = []
    for move, step in hit.items():
        if step is None:
            safe.append(move)
    if safe:
        return min(safe, key=closeness_to_chosen)
    # nothing is safe: of the moves hit last, the closest
    hit_steps = []
    for step in hit.values():
        if step is not None:
            hit_steps.append(step)
    last = max(hit_steps)
    hit_last = []
    for move, step in hit.items():
        if step == last:
            hit_last.append(move)
    return min(hit_last, key=closeness_to_chosen)


def shield(action: Sequence[int], plan: Rehearsal | None) -> list[int]:
    """``[drive, turn, turret, fire]`` with (drive, turn) replaced by the reflex; ``plan`` is the
    tank's rehearsal (None when no shell can reach it)."""
    keys = []
    for a in action:
        keys.append(int(a))
    if plan is None:
        return keys
    drive, turn = dodge_move(plan, (keys[0], keys[1]))
    return [drive, turn, keys[2], keys[3]]


def shield_actions(acts: torch.Tensor, plans: Iterable[Rehearsal],
                   tanks: Collection[int]) -> tuple[torch.Tensor, list[int]]:
    """Apply the reflex to the rows of ``acts [T, 4]`` (one per tank) of the rehearsed tanks
    listed in ``tanks``; returns the new actions and the tanks whose keys changed (in plan
    order). ``acts`` itself is left unchanged."""
    out, changed = acts.clone(), []
    for plan in plans:
        if plan.tank not in tanks:
            continue
        keys = acts[plan.tank].tolist()
        new = shield(keys, plan)
        if new != keys:
            out[plan.tank] = torch.tensor(new, dtype=acts.dtype, device=acts.device)
            changed.append(plan.tank)
    return out, changed
