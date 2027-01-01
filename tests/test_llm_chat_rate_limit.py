"""The per-provider rate limiter: at most N calls in any 60 seconds.

A fake clock and fake sleep functions make the tests instant and exact.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest

from rag_system.llm.chat import (
    FakeChatModel,
    SlidingWindowRateLimiter,
    provider_rate_limiter,
    reset_rate_limiters,
)


class FakeClock:
    """Time that only moves when something sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture(autouse=True)
def _fresh_limiters() -> Iterator[None]:
    reset_rate_limiters()
    yield
    reset_rate_limiters()


def _limiter(clock: FakeClock, per_minute: int) -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter(
        per_minute, clock=clock, sleep=clock.sleep, async_sleep=clock.async_sleep
    )


def test_calls_up_to_the_limit_go_through_at_once(clock: FakeClock) -> None:
    limiter = _limiter(clock, 3)

    assert [limiter.acquire() for _ in range(3)] == [True, True, True]
    assert clock.sleeps == []


def test_one_call_too_many_is_refused_without_blocking(clock: FakeClock) -> None:
    limiter = _limiter(clock, 2)
    limiter.acquire()
    limiter.acquire()

    assert limiter.acquire(blocking=False) is False
    assert clock.sleeps == []


def test_a_blocked_call_waits_until_the_oldest_call_is_a_minute_old(clock: FakeClock) -> None:
    limiter = _limiter(clock, 2)
    limiter.acquire()  # t = 1000
    clock.now += 20
    limiter.acquire()  # t = 1020

    assert limiter.acquire() is True

    assert clock.sleeps == [pytest.approx(40.0)]  # until t = 1060
    # The window now holds the calls at 1020 and 1060.
    assert limiter.acquire(blocking=False) is False
    clock.now += 20
    assert limiter.acquire(blocking=False) is True


def test_the_window_slides(clock: FakeClock) -> None:
    limiter = _limiter(clock, 1)
    limiter.acquire()

    clock.now += 59.9
    assert limiter.acquire(blocking=False) is False
    clock.now += 0.1
    assert limiter.acquire(blocking=False) is True


async def test_async_callers_wait_without_blocking_the_event_loop(clock: FakeClock) -> None:
    limiter = _limiter(clock, 1)

    assert await limiter.aacquire() is True
    assert await limiter.aacquire() is True

    assert clock.sleeps == [pytest.approx(60.0)]
    assert await limiter.aacquire(blocking=False) is False


def test_the_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        SlidingWindowRateLimiter(0)


def test_a_model_waits_for_the_limiter(clock: FakeClock) -> None:
    limiter = _limiter(clock, 1)
    model = FakeChatModel(script=["one", "two"], rate_limiter=limiter)

    model.invoke("a")
    model.invoke("b")

    assert clock.sleeps == [pytest.approx(60.0)]


def test_async_model_calls_use_the_limiter_too(clock: FakeClock) -> None:
    limiter = _limiter(clock, 1)
    model = FakeChatModel(script=["one", "two"], rate_limiter=limiter)

    async def two_calls() -> None:
        await model.ainvoke("a")
        await model.ainvoke("b")

    asyncio.run(two_calls())

    assert clock.sleeps == [pytest.approx(60.0)]


def test_one_limiter_per_provider_and_limit() -> None:
    first = provider_rate_limiter("gemini", 10)

    assert provider_rate_limiter("gemini", 10) is first
    assert provider_rate_limiter("openai_compatible", 10) is not first
    assert provider_rate_limiter("gemini", 0) is None
    assert first is not None
    assert first.requests_per_minute == 10
