"""The action a tank sends when it should do nothing.

Every controller outputs four heads: drive, turn, turret and fire. On the first three, index 1
holds still; on the fire head, 0 does not shoot. That holds under classic rules and both Arena
rule sets, so dead tanks, idle shooters in drills, sandbox fallbacks and empty seats all send it.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

IDLE_ACTION: tuple[int, int, int, int] = (1, 1, 1, 0)
