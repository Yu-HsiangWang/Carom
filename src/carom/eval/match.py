"""Head-to-head matches between two controllers, with paired, side-swapped arenas.

The match is played in two halves with the same seed, so both halves see the same maps and
spawns: in the first half controller ``a`` drives tank 0, in the second it drives tank 1. This
cancels any advantage of one spawn side. Each arena counts only its first episode.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import dataclass, field
from typing import Any

import torch

from carom.env.arena import TankArena
from carom.env.config import EnvConfig
from carom.eval.controllers import Controller


@dataclass
class MatchResult:
    """Outcome counts and per-game records from ``a``'s point of view."""

    a: str  # controller names
    b: str
    wins_a: int
    wins_b: int
    draws: int
    games: int
    mean_len: float  # mean game length in control steps
    acc_a: float  # hits dealt per shot fired
    acc_b: float
    ricochet_kills: int  # games ended by a shell that had bounced off a wall
    events: list[dict[str, Any]] = field(default_factory=list)  # deaths, with record_events
    episodes: list[dict[str, Any]] = field(default_factory=list)  # one record per game


class _Half:
    """One half of a match: a batch of arenas and their two controllers, with ``a`` driving
    tank ``a_slot``."""

    def __init__(self, a: Controller, b: Controller, a_slot: int, arena: TankArena) -> None:
        self.ctrl = [a, b] if a_slot == 0 else [b, a]  # indexed by tank slot
        self.a_slot = a_slot
        self.arena = arena
        self.obs, self.priv = arena.reset()
        n = arena.num_envs
        self.starts = torch.ones(n, dtype=torch.bool, device=arena.device)  # new episode?
        self.finished = torch.zeros(n, dtype=torch.bool, device=arena.device)  # first game over?

    def step(self) -> tuple[torch.Tensor, Any]:
        """One control step in every arena; returns which arenas finished their first episode
        on this step, and the episode stats of the step."""
        # 1. each controller picks the actions of its tank in every arena
        acts = []
        for k, c in enumerate(self.ctrl):
            acts.append(c.act(self.arena, k, self.obs[:, k], self.priv[:, k], self.starts))
        # 2. step the arenas with both tanks' actions [N, 2, 4]
        step = self.arena.step(torch.stack(acts, dim=1))
        self.obs, self.priv = step.obs, step.priv
        self.starts = step.done
        # 3. arenas whose first episode ends now (later episodes are not counted)
        first_done = step.done & ~self.finished
        self.finished |= step.done
        # 4. controllers forget their memory where a new episode starts
        for c in self.ctrl:
            c.reset(step.done)
        return first_done, step.episode


def _all_finished(halves: list[_Half]) -> bool:
    """True once every arena of every half has finished its first episode."""
    for half in halves:
        if not bool(half.finished.all()):
            return False
    return True


def _step_and_record(half: _Half, names: dict[int, str], episodes: list[dict[str, Any]],
                     events: list[dict[str, Any]]) -> None:
    """One control step of ``half``, recording what happened during first episodes.

    Args:
        half: A half with arenas still in their first episode.
        names: Controller names by role, ``{0: a.name, 1: b.name}``.
        episodes: Gets one record for every game that ends on this step.
        events: Gets the deaths of this step that happened during a first episode.
    """
    # 1. one control step; remember what was already finished or recorded before it
    seen_before = half.finished.clone()
    n_events = len(half.arena.events)
    first_done, stats = half.step()
    # 2. keep the deaths of this step that happened during a first episode
    for event in half.arena.events[n_events:]:
        if not bool(seen_before[event["env"]]):
            events.append(_label_event(event, half.a_slot, names))
    # 3. record every game that just ended
    for i in first_done.nonzero().squeeze(1).tolist():
        episodes.append(_episode_record(stats, i, half.a_slot, names))


def play_matches(
    a: Controller,
    b: Controller,
    maps: torch.Tensor,
    n_games: int,
    cfg: EnvConfig,
    device: str | torch.device,
    seed: int,
    record_events: bool = False,
    dynamics: dict[str, Any] | None = None,
) -> MatchResult:
    """Play ``n_games`` games of ``a`` against ``b``, half with ``a`` as tank 0, half as tank 1.

    Args:
        a, b: The two controllers, built for ``n_games // 2`` arenas; the second half plays
            with clones of both made for the remaining games.
        maps: Map bank [M, G, G]; each game is played on a map drawn from it.
        n_games: Number of games (one per arena).
        cfg: Environment config.
        device: Torch device of the arenas.
        seed: Arena seed, shared by both halves so they play the same maps and spawns.
        record_events: Also record every death (killer, victim, position, cause).
        dynamics: Evaluation-time changes passed to ``TankArena.set_eval_dynamics``.

    Returns:
        MatchResult with totals and one record per game, from ``a``'s point of view.
    """
    n_a = n_games // 2  # games with a as tank 0
    n_b = n_games - n_a  # games with a as tank 1
    # (a's tank slot, games, a's controller, b's controller) for each half; the second half
    # plays with clones of both controllers, made before either half starts
    setups = [(0, n_a, a, b), (1, n_b, a.clone(n_b), b.clone(n_b))]
    halves = []
    for a_slot, n, ctrl_a, ctrl_b in setups:
        if n == 0:
            continue
        arena = TankArena(cfg, maps, n, device, seed=seed, record_events=record_events)
        if dynamics:
            arena.set_eval_dynamics(**dynamics)
        halves.append(_Half(ctrl_a, ctrl_b, a_slot, arena))
    names = {0: a.name, 1: b.name}
    episodes: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    # Step both halves until every arena has finished its first episode.
    while not _all_finished(halves):
        for half in halves:
            if bool(half.finished.all()):
                continue
            _step_and_record(half, names, episodes, events)
    return _summarize(a.name, b.name, episodes, events)


def _who(slot: int, a_slot: int, names: dict[int, str]) -> str:
    """Name of the controller that drives tank ``slot``."""
    return names[0] if slot == a_slot else names[1]


def _role(slot: int, a_slot: int) -> str:
    """``"a"`` or ``"b"``: the role of the controller that drives tank ``slot``."""
    return "a" if slot == a_slot else "b"


def _label_event(e: dict[str, Any], a_slot: int, names: dict[int, str]) -> dict[str, Any]:
    """A death event with tank slots replaced by controller roles and names."""
    out = dict(e)
    out["victim_role"] = _role(e["victim"], a_slot)
    out["killer_role"] = _role(e["killer"], a_slot)
    out["victim"] = _who(e["victim"], a_slot, names)
    out["killer"] = _who(e["killer"], a_slot, names)
    out["a_slot"] = a_slot
    return out


def _episode_record(ep: Any, i: int, a_slot: int, names: dict[int, str]) -> dict[str, Any]:
    """The game that just ended in arena ``i`` (``ep``: the step's episode stats), from
    ``a``'s point of view."""
    winner = int(ep.winner[i])  # winning tank slot, -1 for a draw
    b_slot = 1 - a_slot
    # a's result: 1 for a win, 1/2 for a draw, 0 for a loss
    if winner < 0:
        result_a = 0.5
    elif winner == a_slot:
        result_a = 1.0
    else:
        result_a = 0.0
    return {
        "env": i,
        "winner": "draw" if winner < 0 else _who(winner, a_slot, names),
        "result_a": result_a,
        "a_slot": a_slot,
        "length": int(ep.length[i]),
        "map_idx": int(ep.map_idx[i]),
        "shots_a": int(ep.shots[i, a_slot]),
        "shots_b": int(ep.shots[i, b_slot]),
        "dealt_a": int(ep.dealt[i, a_slot]),
        "dealt_b": int(ep.dealt[i, b_slot]),
        "self_hits_a": int(ep.self_hits[i, a_slot]),
        "self_hits_b": int(ep.self_hits[i, b_slot]),
        "ricochet_kill": bool(ep.ricochet_kill[i]),
        "unseen_kill": bool(ep.unseen_kill[i]),
    }


def _summarize(a: str, b: str, episodes: list[dict], events: list[dict]) -> MatchResult:
    """Totals over the per-game records."""
    wins_a = 0
    wins_b = 0
    ricochet_kills = 0
    lengths = []  # one entry per game
    shots_a = []
    shots_b = []
    dealt_a = []
    dealt_b = []
    for e in episodes:
        if e["result_a"] == 1.0:
            wins_a += 1
        if e["result_a"] == 0.0:
            wins_b += 1
        if e["ricochet_kill"]:
            ricochet_kills += 1
        lengths.append(e["length"])
        shots_a.append(e["shots_a"])
        shots_b.append(e["shots_b"])
        dealt_a.append(e["dealt_a"])
        dealt_b.append(e["dealt_b"])
    draws = len(episodes) - wins_a - wins_b
    return MatchResult(
        a=a, b=b, wins_a=wins_a, wins_b=wins_b, draws=draws, games=len(episodes),
        mean_len=sum(lengths) / max(1, len(episodes)),
        acc_a=sum(dealt_a) / max(1, sum(shots_a)),
        acc_b=sum(dealt_b) / max(1, sum(shots_b)),
        ricochet_kills=ricochet_kills,
        events=events, episodes=episodes,
    )
