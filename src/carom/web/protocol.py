"""Messages from the browser, and how a person's keys become a tank action.

In Play the browser sends an ``input`` message 15 times a second and on every key change; any
viewer may send an ``overlay`` message to switch the dodge rehearsal overlay. ``parse_message``
validates both, and ``human_action`` maps a person's input to the four discrete action heads the
agents choose from, so people and agents play the same game.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import json
import math
from dataclasses import dataclass

MAX_MESSAGE_BYTES = 1024  # longer messages are refused before JSON parsing


@dataclass(frozen=True)
class HumanInput:
    """One client input frame: drive/turn in {-1, 0, 1}, aim angle (world, rad), fire."""

    drive: int = 0  # +1 forward, -1 back
    turn: int = 0  # +1 left (counter-clockwise), -1 right
    aim: float | None = None  # None: no mouse position yet, so the turret holds
    fire: bool = False


@dataclass(frozen=True)
class OverlayRequest:
    """Client switch for overlays the server computes (the dodge rehearsal)."""

    rehearse: bool


def _decode(message: str) -> dict:
    """Parse a raw message into a JSON object; raises ``ValueError`` if it isn't one."""
    if len(message) > MAX_MESSAGE_BYTES:
        raise ValueError("message too large")
    try:
        decoded = json.loads(message)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise ValueError("expected a JSON object")
    return decoded


def parse_message(message: str) -> HumanInput | OverlayRequest:
    """Validate any client message (an input frame or an overlay switch); raises
    ``ValueError`` on anything malformed."""
    fields = _decode(message)
    if fields.get("type") == "overlay":
        flag = fields.get("rehearse")
        if not isinstance(flag, bool):
            raise ValueError("rehearse must be true or false")
        return OverlayRequest(flag)
    return _input_frame(fields)


def _input_frame(data: dict) -> HumanInput:
    """The ``HumanInput`` of a decoded input message; raises ``ValueError`` on a bad field."""
    if data.get("type") != "input":
        raise ValueError("expected an input message")
    drive, turn = data.get("drive", 0), data.get("turn", 0)
    if drive not in (-1, 0, 1) or turn not in (-1, 0, 1):
        raise ValueError("drive and turn must be -1, 0, or 1")
    aim = data.get("aim")
    if aim is not None and (not isinstance(aim, int | float) or not math.isfinite(aim)):
        raise ValueError("aim must be a finite number or null")
    return HumanInput(int(drive), int(turn), None if aim is None else float(aim),
                      bool(data.get("fire", False)))


def aim_to_turret_action(
    aim: float, heading: float, turret_rel: float, deadband: float = 0.05
) -> int:
    """Turret head action that turns the turret toward the mouse.

    Args:
        aim: Target angle in the world frame (rad).
        heading: The tank's heading (rad).
        turret_rel: The turret's angle relative to the hull (rad).
        deadband: Hold the turret when it is within this many radians of the target.

    Returns:
        0 to turn left (counter-clockwise), 1 to hold, 2 to turn right.
    """
    # Signed angle from where the turret points to the target, wrapped to [-pi, pi].
    diff = math.remainder(aim - (heading + turret_rel), 2 * math.pi)
    if diff > deadband:
        return 0
    if diff < -deadband:
        return 2
    return 1


def human_action(inp: HumanInput, heading: float, turret_rel: float) -> list[int]:
    """Map a person's input to the agents' discrete action space (same capabilities).

    Args:
        inp: The latest input frame from the browser.
        heading: Heading of the person's tank (rad).
        turret_rel: Its turret angle relative to the hull (rad).

    Returns:
        ``[drive, turn, turret, fire]``: drive {0 back, 1 stop, 2 forward}, turn and turret
        {0 left, 1 none, 2 right}, fire {0, 1}.
    """
    drive = {-1: 0, 0: 1, 1: 2}[inp.drive]
    turn = {1: 0, 0: 1, -1: 2}[inp.turn]  # the client sends +1 for a left turn
    turret = 1 if inp.aim is None else aim_to_turret_action(inp.aim, heading, turret_rel)
    return [drive, turn, turret, int(inp.fire)]
