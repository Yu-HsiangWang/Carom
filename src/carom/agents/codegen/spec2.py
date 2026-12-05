# ruff: noqa: E501  (the prompt text stays byte-identical to what the models received)
"""Task prompt for LLM-written controllers under Arena v2 rules (plan/2026-11-30-arena-v2.md).

Every number is read from ``arena2_config()`` and ``ItemConfig()``, so the prompt cannot drift
from the simulator. Showcase and evaluation matches run without dynamics randomisation.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from carom.env.config import arena2_config
from carom.env.items import ItemConfig
from carom.env.physics import _MUZZLE_GAP


def arena2_prompt(match_seconds: float = 180.0) -> str:
    """The full task description for one program."""
    c, i = arena2_config(), ItemConfig()  # game rules and power-up settings
    hz = c.physics_hz / c.action_repeat  # decisions per second
    reload_full = c.volley_cooldown  # reload time after a full volley
    muzzle = c.tank_radius + _MUZZLE_GAP  # where shells appear, from the tank centre
    return f"""\
# Task: write a tank controller for a seven-tank deathmatch (TankLeague Arena)

Your program drives one tank in a {match_seconds:.0f}-second free-for-all against six other tanks
(reinforcement-learning agents and programs written by other models). Every kill scores
{c.kill_points:+.0f} point for the tank that dealt the most damage to the victim in that step; a
tank killed by its own weapons scores {c.self_kill_points:+.0f}. Dead tanks respawn after
{c.respawn_steps / hz:.0f} s at a free cell at least {c.spawn_min_dist:.0f} m from every living
tank. Most points at the end wins. Everyone sees everything (no fog of war).

## World
- Map: {c.grid_size} x {c.grid_size} cells of 1 m. `walls[ix][iy] == 1` marks a wall cell covering
  x in [ix, ix+1), y in [iy, iy+1). x points right, y up; the border is walls. Maps are mazes
  with 3 m corridors, loops, and a few open plazas; a new map every match.
- Angles are radians, counter-clockwise from +x.
- You decide {hz:.0f} times per second (`obs["dt"]` = {1 / hz:.4f} s); physics runs at
  {c.physics_hz} Hz, so each decision is applied for {c.action_repeat} physics steps. Physics is
  exact and deterministic (no randomisation).

## Tanks
- Circles of radius {c.tank_radius} m with {c.max_hp} HP.
- Drive: forward up to {c.max_speed} m/s, reverse up to {c.reverse_frac * c.max_speed:.2f} m/s, speed
  changes at most {c.lin_accel:.0f} m/s^2 (full speed in {c.max_speed / c.lin_accel:.2f} s). The hull
  turns up to {c.max_yaw_rate} rad/s, turn rate changes at most {c.yaw_accel:.0f} rad/s^2.
- The turret turns relative to the hull at {c.turret_slew} rad/s; `turret` in obs is its world
  angle. Tanks are pushed out of walls and apart from each other.

## Shells
- `fire = n` (1..{c.volley_max}) fires n shells at once in a fan {c.volley_spread_deg:.0f} degrees
  apart, centred on the turret, from {muzzle:.2f} m ahead of the tank centre (no shot if that point
  is inside a wall). You need `reload == 0`. Reload: {c.reload_time} s after 1 shell, rising
  linearly to {reload_full} s after a full {c.volley_max}-shell volley. At most {c.max_shells} of
  your shells in flight.
- Shells fly at {c.shell_speed} m/s, bounce off walls up to {c.shell_max_bounces} times (the velocity
  component across the wall flips; at an outside corner both flip) and vanish after
  {c.shell_lifetime} s.
- A shell deals 1 damage to the first tank its path passes within {c.tank_radius} m of. Your own
  shells can hit you after at least one bounce.

## Power-ups (`obs["items"]`)
Up to {3} on the map: the first at {i.first_spawn:.0f} s, then one every {i.spawn_every[0]:.0f}-{i.spawn_every[1]:.0f} s,
each gone after {i.lifetime:.0f} s. Drive over one (centre within {i.pickup_radius} m) to take it.
- `shield`: absorbs all damage you take in one step, then breaks; lasts {i.shield_time:.0f} s.
- `rapid`: for {i.buff_time:.0f} s your reloads take a third as long.
- `triple`: for {i.buff_time:.0f} s every trigger pull fires a 3-shell fan and reloads in at most
  {c.reload_time} s.
- Weapons fill one slot (taking another replaces it). Your next trigger pull with `reload == 0`
  uses the weapon instead of shells and sets reload to {c.reload_time} s:
  - `laser`: an instant beam from the muzzle along the turret, reflecting off walls up to
    {i.laser_bounces} times ({i.laser_length:.0f} m in total). It destroys the first tank it touches,
    including you after a bounce.
  - `homing`: a missile at {i.missile_speed} m/s, straight for {i.missile_straight} s, then steering
    along the shortest maze path (4-neighbour cells, replanned every {i.missile_replan} s) toward the
    living tank nearest to it in a straight line, which can be you. It destroys the tank it
    touches, bounces off walls, and lives {i.missile_life:.0f} s. One of yours in flight at a time.
  - `frag`: a shell at {i.frag_speed} m/s that bounces off walls and bursts after {i.frag_fuse} s (or
    on hitting another tank, which takes 1 damage) into {12} fragments evenly spread in all
    directions at {i.fragment_speed} m/s. Fragments live {i.fragment_life} s, stop at walls, and
    deal 1 damage to any tank they touch, you included. One of yours in flight at a time.
  - `mine`: dropped {c.tank_radius + 0.25:.2f} m behind your hull. It arms after {i.mine_arm:.0f} s;
    then any tank within {i.mine_trigger} m sets it off and every tank within {i.mine_blast} m is
    destroyed, you included. Lasts {i.mine_life:.0f} s; up to 2 of yours (a third replaces the
    oldest).
- When you die you lose your weapon and buffs; your shots and mines stay and still score for you.

## `act(self, obs)` receives a dict
- `t` (step), `max_steps`, `dt`
- `self`: {{`id`, `x`, `y`, `heading`, `turret`, `hp`, `alive`, `speed` (m/s, negative =
  reversing), `respawn_in` (s), `points`, `weapon` (None, "laser", "homing", "frag", "mine"),
  `rapid`, `triple`, `shield` (seconds left), `reload` (s), `shells_left`}}
- `tanks`: the six others, each like `self` without `reload`/`shells_left`
- `shells`: [{{`x`, `y`, `vx`, `vy`, `owner` (tank id), `bounces_left`}}]
- `missiles`: [{{`x`, `y`, `vx`, `vy`, `owner`, `target` (tank id it is chasing, -1 at launch)}}]
- `frags`: [{{`x`, `y`, `vx`, `vy`, `owner`, `fuse_left`}}]; `fragments`: [{{`x`, `y`, `vx`, `vy`,
  `owner`, `life_left`}}]
- `mines`: [{{`x`, `y`, `owner`, `armed`}}]
- `items`: [{{`type` ("shield", "rapid", "triple", "laser", "homing", "frag", "mine"), `x`, `y`,
  `time_left`}}]
- `scores`: points of tanks 0..6
- `walls`: the grid, given ONLY at the first step of a match (keep a copy). `act` is also called
  while you are dead (do whatever; it is ignored).

Return a dict: `drive` in {{-1, 0, 1}} (back/stop/forward), `turn` in {{-1, 0, 1}} (+1 =
counter-clockwise), `turret` in {{-1, 0, 1}} (+1 = counter-clockwise), `fire` (int 0..{c.volley_max};
0 holds fire). Invalid values count as 0.

## Rules for the code
- Pure Python 3 in one file defining `class Controller` with `act(self, obs)`. A fresh instance
  drives your tank for each match; keep state on `self`.
- Only `import math` and `import random`. No file, network or system access; no `eval`, `exec`,
  `getattr`, `setattr`; no double-underscore attributes.
- Speed matters: seven tanks share one CPU core in real time, so `act` must average under 5 ms
  and never take more than 30 ms. Precompute what you can from `walls` once per match.
- An exception in `act` counts as doing nothing that step.

## What wins
- Survive: before every decision, simulate the shells, fragments and missiles that can reach you
  about 1.5 s ahead against your candidate moves (drive x turn, possibly changing mid-way) with
  the exact rules above, and never choose a move that gets you hit if a safe one exists. Keep
  clear of armed mines, laser holders' lines and your own bouncing shots.
- Kill: lead moving targets, use bank shots (half of one tournament winner's kills were ricochets),
  fire fans at tanks that cannot dodge them, and pick targets well: the leader, the weakest,
  a tank already busy dodging someone else, or whoever just respawned near you.
- Use power-ups: race for them, deny them, and use each weapon where it is deadliest.
"""


ARENA2_INSTRUCTIONS = (
    "\nWrite the strongest, most robust controller you can. Length is up to you: a strong "
    "program written for this kind of game ran about 2,500 lines. Start with a comment block "
    "(under 200 words) describing the design, then the code. Reply with the complete program in "
    "one ```python block.\n"
)
