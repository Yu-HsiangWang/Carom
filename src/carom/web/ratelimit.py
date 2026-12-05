"""Per-client token bucket for new game sessions."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from collections import defaultdict


class TokenBucket:
    """Allows ``rate_per_min`` new sessions per client per minute (burst = rate)."""

    def __init__(self, rate_per_min: int) -> None:
        self.capacity = float(rate_per_min)  # a new client starts with a full bucket
        self.refill = rate_per_min / 60.0  # tokens regained per second
        self._tokens: dict[str, float] = defaultdict(self._full_bucket)
        self._last: dict[str, float] = {}  # when each client last asked (s)

    def _full_bucket(self) -> float:
        """Starting tokens of a client seen for the first time."""
        return self.capacity

    def allow(self, key: str, now: float) -> bool:
        """Consume a token for ``key`` if available."""
        # Refill for the time since the last request, up to the capacity.
        last = self._last.get(key, now)
        tokens = min(self.capacity, self._tokens[key] + (now - last) * self.refill)
        self._last[key] = now
        # Each new session costs one token; with less than one left, refuse.
        if tokens < 1.0:
            self._tokens[key] = tokens
            return False
        self._tokens[key] = tokens - 1.0
        return True
