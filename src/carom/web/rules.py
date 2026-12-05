"""Which rule set a web match runs under, and what the client needs to know about it.

Classic rules for networks trained under them (their observation size needs them), Arena v2
(power-ups, seven-tank brawls on 33 m mazes) when an Arena v2 agent plays, Arena v1 rules
otherwise. Agents that need different rule sets can't share a match.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from dataclasses import replace
from typing import Any

from carom.env.config import EnvConfig, arena_config
from carom.web.brawl_common import ARENA2_WEB
from carom.web.model_cache import ARENA2, ModelCache

RULE_NAMES = {"arena": "Arena", "classic": "classic", ARENA2: "Arena v2"}


def game_config(cache: ModelCache, ids: list[str], base: EnvConfig) -> EnvConfig:
    """The rule set for a match between ``ids``; raises ``ValueError`` (a message for the
    viewer) when they need different ones. An Arena v2 match lasts three duel lengths of
    ``base`` (3:00 by default)."""
    # rule set -> display names of the agents that need it (each agent once)
    need: dict[str, list[str]] = {}
    seen: list[str] = []
    for entry_id in ids:
        if entry_id in seen:
            continue
        seen.append(entry_id)
        rule = cache.rules(entry_id)
        if rule not in need:
            need[rule] = []
        need[rule].append(cache.entries[entry_id].get("label") or entry_id)
    # An Arena v2 agent needs a lineup of Arena v2 agents only.
    if ARENA2 in need:
        need.pop(ARENA2)
        others = []
        for names in need.values():
            others.extend(names)
        if others:
            raise ValueError(f"{', '.join(others)} can't play the Arena v2 rules (power-ups, "
                             "seven-tank brawls): pick only Arena v2 tanks for this match")
        return replace(ARENA2_WEB, max_steps=3 * base.max_steps)
    # Agents that can play any rule set leave the choice to the others.
    need.pop("any", None)
    if len(need) > 1:
        clauses = []
        for rule, names in sorted(need.items()):
            verb = "plays" if len(names) == 1 else "play"
            clauses.append(f"{', '.join(names)} {verb} the {RULE_NAMES.get(rule, rule)} rules")
        raise ValueError(f"{'; '.join(clauses)}: agents with different rules can't share a match")
    return base if set(need) == {"classic"} else arena_config(base)


def rules_payload(cfg: EnvConfig) -> dict[str, Any]:
    """What the client needs to draw the arena and shell paths and to label the match."""
    if cfg.items:
        rule_set = ARENA2
    elif cfg.volley_max > 1:
        rule_set = "arena"
    else:
        rule_set = "classic"
    payload = {"rules": rule_set, "bounces": cfg.shell_max_bounces, "physics_hz": cfg.physics_hz,
               "action_repeat": cfg.action_repeat, "shell_life": cfg.shell_lifetime,
               "grid": cfg.grid_size, "max_hp": cfg.max_hp}
    if cfg.items:
        # seconds = control steps x physics steps per control step / physics steps per second
        payload["respawn_s"] = round(cfg.respawn_steps * cfg.action_repeat / cfg.physics_hz, 1)
    return payload


def setup_error(exc: KeyError | ValueError) -> str:
    """What to tell the viewer when a match can't be set up."""
    return f"unknown agent {exc}" if isinstance(exc, KeyError) else str(exc)
