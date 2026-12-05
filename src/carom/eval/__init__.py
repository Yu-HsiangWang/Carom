"""Evaluation: controllers, matches, tournaments, exploitability, generalization."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from carom.eval.controllers import (
    Controller,
    NetController,
    ScriptedController,
    make_controller,
)
from carom.eval.match import MatchResult, play_matches

__all__ = [
    "Controller",
    "MatchResult",
    "NetController",
    "ScriptedController",
    "make_controller",
    "play_matches",
]
