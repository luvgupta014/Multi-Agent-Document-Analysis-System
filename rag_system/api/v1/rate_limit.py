"""An in-memory rate limiter whose memory stays bounded.

Each client gets a token bucket: it holds up to ``per_minute`` tokens, each request takes
one, and tokens flow back at ``per_minute / 60`` per second. A client that waits a minute
has a full bucket again, which is the same as never having been seen, so its entry can be
dropped. Entries are kept in least-recently-seen order, which makes both clean-ups cheap:

- entries untouched for a full minute are dropped (their buckets are full anyway);
- if more than ``max_clients`` are tracked, the least recently seen is dropped. That client
  starts again with a full bucket, so the cap trades a little accuracy under attack for a
  hard memory limit.

The limiter lives in one process. With several API processes, each one counts on its own.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    """At most ``per_minute`` requests per minute per key; 0 turns limiting off."""

    def __init__(
        self,
        per_minute: int,
        max_clients: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if per_minute < 0:
            raise ValueError("per_minute must be 0 or more")
        if max_clients < 1:
            raise ValueError("max_clients must be at least 1")
        self.per_minute = per_minute
        self.max_clients = max_clients
        self._refill_per_second = per_minute / 60.0
        self._clock = clock
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str) -> float | None:
        """Count one request for ``key``.

        Returns None if it is allowed, otherwise the seconds until the next one would be.
        """
        if self.per_minute == 0:
            return None
        with self._lock:
            now = self._clock()
            self._forget_full_buckets(now)
            bucket = self._buckets.pop(key, None)
            if bucket is None:
                bucket = _Bucket(tokens=float(self.per_minute), updated=now)
            else:
                elapsed = now - bucket.updated
                bucket.tokens = min(
                    float(self.per_minute), bucket.tokens + elapsed * self._refill_per_second
                )
                bucket.updated = now
            self._buckets[key] = bucket  # now the most recently seen
            while len(self._buckets) > self.max_clients:
                self._buckets.popitem(last=False)

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return None
            return (1.0 - bucket.tokens) / self._refill_per_second

    def _forget_full_buckets(self, now: float) -> None:
        while self._buckets:
            oldest = next(iter(self._buckets.values()))
            if now - oldest.updated < 60.0:
                return
            self._buckets.popitem(last=False)

    def __len__(self) -> int:
        """How many clients are tracked right now."""
        with self._lock:
            return len(self._buckets)
