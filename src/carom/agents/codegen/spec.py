"""The task every LLM receives (one shared spec, like a PROMPT_template.md), the three
prompt designs compared in the prompt-engineering study, and a minimal example bot.
Every string here is the exact text sent in the recorded experiments."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

# System prompt of every request.
SYSTEM = (
    "You are an expert game-AI engineer. You write fast, robust, pure-Python controllers "
    "for real-time games. Reply with exactly one ```python code block containing the full "
    "program, plus any short notes outside the block."
)

# Classic duel rules and the program interface; every prompt design starts with it.
TASK_SPEC = """\
# Task: write a controller for a 1v1 robot-tank duel

## The game
- Arena: 16 m x 16 m. `walls[ix][iy] == 1` marks a 1 m x 1 m wall cell covering
  x in [ix, ix+1), y in [iy, iy+1). The border is walls. x points right, y points up.
- Angles are radians, counter-clockwise from +x.
- Your tank is a circle of radius 0.35 m with treads (hull heading) and a turret that
  rotates independently relative to the hull.
- Hull: forward up to 2.0 m/s, reverse up to 1.0 m/s, turn rate up to 2.5 rad/s
  (acceleration-limited: 4 m/s^2 and 10 rad/s^2).
- Turret: rotates at 3.0 rad/s.
- Shells: 6 m/s along the turret direction; they bounce off a wall once and vanish on the
  second wall hit or after 2.5 s. At most 3 of your shells in flight; 0.5 s reload.
- A shell hit removes 1 HP. Tanks have 3 HP. Your own shell CAN hit you after it bounced.
- Safe zone: after 40 s a centred square shrinks from 16 m to 4 m wide at 60 s; outside it
  you lose 1 HP every 2 s.
- Episode: 60 s, 15 decisions per second (900 steps). Last tank alive wins; else a draw.
- You see the enemy only when the straight line between tank centres crosses no wall.
- Your opponents are unknown: hand-written bots and learned (RL) agents.

## Interface
Define `class Controller` with `__init__(self)` and `act(self, obs) -> dict`.
One instance plays one episode. `act` is called every step and must be fast (< 2 ms).

`obs` is a dict:
- `t` (int step), `max_steps` (900), `dt` (1/15 s)
- `self`: {`x`, `y`, `heading`, `turret` (world angle), `hp`, `reload` (seconds left),
  `shells_left` (int), `speed` (m/s, negative = reversing)}
- `enemy`: None if not in line of sight, else {`x`, `y`, `heading`, `turret`, `hp`}
- `shells`: list of {`x`, `y`, `vx`, `vy`, `own` (bool), `bounces_left` (0 or 1)}
  within 8 m of you
- `lidar`: 32 distances in metres (max 10), beam k at `heading + 2*pi*k/32`; walls and
  tanks stop beams
- `zone_half`: current half-width of the safe square centred at (8, 8)
- `walls`: the 16x16 grid, given ONLY at the first step of an episode (keep a copy)

Return a dict: `drive` in {-1, 0, 1} (back/stop/forward), `turn` in {-1, 0, 1}
(+1 = counter-clockwise), `turret` in {-1, 0, 1} (+1 = counter-clockwise),
`fire` (bool). Invalid values are treated as 0 / False.

## Rules for the code
- Pure Python 3. Only `import math` and `import random` are allowed.
- No file, network, or system access; no `eval`/`exec`; no double-underscore attributes.
- Exceptions in `act` count as doing nothing that step.
"""

# Tactical hints added by the p2 prompt design.
TACTICS = """\
## Hints
- Lead your shots: aim where the enemy will be when the shell arrives.
- Bank shots exist, but your own ricochets can kill you; check the bounce path.
- Use the wall grid: breadth-first search gives shortest paths around walls.
- Remember where you last saw the enemy; it moves at most 2 m/s.
- Dodge shells: move perpendicular to an incoming shell's velocity.
- Get inside the safe zone before it shrinks onto you.
"""

# A valid but weak program, shown by the p3 (few-shot) prompt design.
EXAMPLE_CONTROLLER = '''\
import math

FIRE_TOL = 0.12


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Controller:
    def __init__(self):
        self.walls = None
        self.last_seen = None

    def act(self, obs):
        me = obs["self"]
        if obs.get("walls") is not None:
            self.walls = obs["walls"]
        enemy = obs["enemy"]
        if enemy is not None:
            self.last_seen = (enemy["x"], enemy["y"])
        target = self.last_seen or (8.0, 8.0)
        dx, dy = target[0] - me["x"], target[1] - me["y"]
        bearing = math.atan2(dy, dx)
        aim_err = wrap(bearing - me["turret"])
        turret = 1 if aim_err > 0.05 else (-1 if aim_err < -0.05 else 0)
        hull_err = wrap(bearing - me["heading"])
        turn = 1 if hull_err > 0.2 else (-1 if hull_err < -0.2 else 0)
        blocked = obs["lidar"][0] < 1.0
        if blocked:
            turn, drive = 1, 0
        else:
            drive = 1 if abs(hull_err) < 0.8 and math.hypot(dx, dy) > 3.0 else 0
        fire = enemy is not None and abs(aim_err) < FIRE_TOL and me["reload"] <= 0
        return {"drive": drive, "turn": turn, "turret": turret, "fire": fire}
'''

# The three prompt designs: minimal, tactics + plan-first (chain of thought), few-shot.
PROMPTS: dict[str, str] = {
    "p1_minimal": TASK_SPEC + "\nWrite the strongest controller you can.\n",
    "p2_tactics_cot": TASK_SPEC + "\n" + TACTICS + (
        "\nBefore coding, think through a plan: list the behaviours you will implement and "
        "how they interact, as a comment block at the top of the code (under 200 words). "
        "Then write the strongest controller you can.\n"),
    "p3_fewshot": TASK_SPEC + (
        "\n## Example\nThis minimal controller is valid but weak:\n```python\n"
        + EXAMPLE_CONTROLLER + "```\nWrite a much stronger controller.\n"),
}


# ---------------------------------------------------------------- Arena rules (showcase)
ARENA_SPEC = """\
# Task: write a controller for a robot-tank duel (Arena rules)

## The game
- Arena: 16 m x 16 m. `walls[ix][iy] == 1` marks a 1 m x 1 m wall cell covering
  x in [ix, ix+1), y in [iy, iy+1). The border is walls. x points right, y points up.
- Angles are radians, counter-clockwise from +x.
- Your tank is a circle of radius 0.35 m with treads (hull heading) and a turret that
  rotates independently relative to the hull. Tanks are pushed out of walls.
- Hull: forward up to 2.0 m/s, reverse up to 1.0 m/s, turn rate up to 2.5 rad/s
  (acceleration-limited: 4 m/s^2 and 10 rad/s^2). Turret: 3.0 rad/s.
- Firing: `fire` = k shells at once (k = 0..5), in a fan 6 degrees apart centred on the
  turret direction. Reload: 0.5 s after 1 shell, plus 0.625 s per extra shell (3.0 s after
  a full volley of 5). At most 10 of your shells in flight; a volley is cut to free slots.
- Shells: points moving at 6 m/s. Physics runs at 30 Hz, 2 substeps per decision. Each
  substep a shell moves v*dt (dt = 1/30 s). If the new point is inside a wall cell, the
  velocity component that carried it in flips (x if moving in x alone enters a wall, y if
  moving in y alone does, both at a corner) and the shell stays at its old point for that
  substep. A shell can bounce 5 times: it vanishes on the 6th wall contact or after 5 s.
- A shell hits a tank when its path segment passes within 0.35 m of the tank centre:
  -1 HP. Tanks have 3 HP. Your own shell CAN hit you once it has bounced.
- Safe zone (duels): after 40 s a centred square shrinks from 16 m to 4 m wide at 60 s;
  outside it you lose 1 HP every 2 s. In the free-for-all showcase there is no zone
  (`zone_half` stays 8) and destroyed tanks respawn after 5 s.
- Episode: 60 s, 15 decisions per second (900 steps). Last tank alive wins; else a draw.
- You have full information: you always see the enemy and every shell in the arena.
- Opponents: hand-written bots, learned (RL) agents, and programs written by other LLMs.

## Interface
Define `class Controller` with `__init__(self)` and `act(self, obs) -> dict`.
One instance plays one episode. `act` is called every step; keep it under about 10 ms.

`obs` is a dict:
- `t` (int step), `max_steps` (900), `dt` (1/15 s)
- `self`: {`x`, `y`, `heading`, `turret` (world angle), `hp`, `reload` (seconds left),
  `shells_left` (int), `speed` (m/s, negative = reversing)}
- `enemy`: {`x`, `y`, `heading`, `turret`, `hp`} (always present)
- `shells`: list of {`x`, `y`, `vx`, `vy`, `own` (bool), `bounces_left` (0..5)}, every
  shell in the arena
- `lidar`: 32 distances in metres (max 10), beam k at `heading + 2*pi*k/32`
- `zone_half`: current half-width of the safe square centred at (8, 8)
- `walls`: the 16x16 grid, given ONLY at the first step of an episode (keep a copy)

Return a dict: `drive` in {-1, 0, 1} (back/stop/forward), `turn` in {-1, 0, 1}
(+1 = counter-clockwise), `turret` in {-1, 0, 1} (+1 = counter-clockwise),
`fire` (int 0..5, the number of shells; 0 holds fire). Invalid values count as 0.

## Rules for the code
- Pure Python 3. Only `import math` and `import random` are allowed.
- No file, network, or system access; no `eval`/`exec`; no double-underscore attributes.
- Exceptions in `act` count as doing nothing that step.
"""

# How the strongest LLM-written programs work: the tactics part of the Arena prompt.
ARENA_TACTICS = """\
## How the strongest programs work (from a 50-round tournament of LLM-written tanks)
1. Plan: navigate with breadth-first search on the wall grid, and aim with lead. Consider
   bank shots: half of the winner's kills were ricochets.
2. Rehearse before acting: for each of about 9-18 candidate actions (drive x turn), simulate
   your own tank and every shell forward about 1.2 s with the exact physics above, wall
   reflections included. Discard actions that get you hit; among the safe ones, pick the
   one closest to the plan.
3. Volleys trade accuracy for coverage: a 5-shell fan is hard to dodge at medium range but
   locks your gun for 3 s; single shots reload in 0.5 s.
4. Check where your own shells will travel: after a bounce they can come back to you.
"""

ARENA_PROMPTS: dict[str, str] = {
    "p4_simulate": ARENA_SPEC + "\n" + ARENA_TACTICS + (
        "\nBefore coding, plan the program in a short comment block at the top of the code "
        "(under 150 words). Then write the strongest controller you can in under about 800 "
        "lines: compact, well-named functions, no dead code.\n"),
}
