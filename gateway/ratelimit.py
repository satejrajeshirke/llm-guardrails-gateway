"""Per-client token-bucket rate limiter."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class TokenBucketLimiter:
    """Each client gets `capacity` requests that refill at `refill_per_s`.

    Allows short bursts while enforcing a long-run average rate.
    """

    def __init__(self, capacity: int = 20, refill_per_s: float = 0.5, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = capacity
        self.refill_per_s = refill_per_s
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}  # client -> (tokens, last_ts)
        self._lock = threading.Lock()

    def acquire(self, client: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(client, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_s)
            if tokens >= 1:
                self._buckets[client] = (tokens - 1, now)
                return True, 0.0
            self._buckets[client] = (tokens, now)
            return False, round((1 - tokens) / self.refill_per_s, 2)
