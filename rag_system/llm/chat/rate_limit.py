"""Client-side rate limits: at most N calls to a provider in any 60 seconds.

Free tiers count requests per minute (RPM) and answer HTTP 429 above the limit. Waiting a
little before sending is better than spending a call on a 429. Every chat model takes a
``rate_limiter`` and calls ``acquire()`` before each request; the models of one provider
share one limiter.

LangChain's ``InMemoryRateLimiter`` starts with an empty bucket, so the first call of a
process waits ``60 / RPM`` seconds (6 s at 10 RPM). This limiter lets the first N calls
through at once and never allows more than N in a 60-second window, which is the rule the
providers apply.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import override

from langchain_core.rate_limiters import BaseRateLimiter
from loguru import logger


class SlidingWindowRateLimiter(BaseRateLimiter):
    """Allows at most ``requests_per_minute`` calls in any 60-second window.

    A call that would be one too many waits until the oldest call in the window is 60
    seconds old. Thread-safe. Limits one process only: two processes with the same key
    each get the full allowance.
    """

    def __init__(
        self,
        requests_per_minute: int,
        *,
        name: str = "chat model",
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be at least 1")
        self.requests_per_minute = requests_per_minute
        self.name = name
        self._window = window_seconds
        self._clock = clock
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def _try_acquire(self) -> float:
        """Record a call and return 0, or return the seconds to wait before trying again."""
        with self._lock:
            now = self._clock()
            while self._calls and now - self._calls[0] >= self._window:
                self._calls.popleft()
            if len(self._calls) < self.requests_per_minute:
                self._calls.append(now)
                return 0.0
            return self._window - (now - self._calls[0])

    def _log_wait(self, seconds: float) -> None:
        logger.info(
            "{} is at its limit of {} requests per minute; waiting {:.1f} s",
            self.name,
            self.requests_per_minute,
            seconds,
        )

    @override
    def acquire(self, *, blocking: bool = True) -> bool:
        while (wait := self._try_acquire()) > 0:
            if not blocking:
                return False
            self._log_wait(wait)
            self._sleep(wait)
        return True

    @override
    async def aacquire(self, *, blocking: bool = True) -> bool:
        while (wait := self._try_acquire()) > 0:
            if not blocking:
                return False
            self._log_wait(wait)
            await self._async_sleep(wait)
        return True


_limiters: dict[tuple[str, int], SlidingWindowRateLimiter] = {}
_limiters_lock = threading.Lock()


def provider_rate_limiter(
    provider: str, requests_per_minute: int
) -> SlidingWindowRateLimiter | None:
    """The process-wide limiter for ``provider``, or None when the limit is 0 (off)."""
    if requests_per_minute <= 0:
        return None
    key = (provider, requests_per_minute)
    with _limiters_lock:
        if key not in _limiters:
            _limiters[key] = SlidingWindowRateLimiter(requests_per_minute, name=provider)
        return _limiters[key]


def reset_rate_limiters() -> None:
    """Forget every provider limiter, so the next calls start with a full allowance (tests)."""
    with _limiters_lock:
        _limiters.clear()
