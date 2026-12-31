"""API key check, rate limiting, CORS and request limits."""

from __future__ import annotations

import hmac
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr, ValidationError

from rag_system.api.v1 import auth
from rag_system.api.v1.app import create_app
from rag_system.api.v1.rate_limit import RateLimiter
from rag_system.settings import Settings
from rag_system.settings.api import APISettings
from rag_system.settings.security import SecuritySettings

_RESULT = {
    "question": "q",
    "answer": "An answer.",
    "specialist_used": "None",
    "total_time_ms": 1.0,
    "success": True,
    "sources": [],
}


def _manager() -> MagicMock:
    manager = MagicMock()
    manager.answer_question = AsyncMock(return_value=_RESULT)
    return manager


def _client(app: FastAPI, ip: str = "10.0.0.1") -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, client=(ip, 5000))
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def _with_key(**api: Any) -> Settings:
    return Settings(
        security=SecuritySettings(api_key=SecretStr("right-key")), api=APISettings(**api)
    )


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/query", "/query"])
@pytest.mark.parametrize(
    ("headers", "status"),
    [({}, 401), ({"X-API-Key": "wrong-key"}, 401), ({"X-API-Key": "right-key"}, 200)],
)
async def test_query_needs_the_right_key(path: str, headers: dict[str, str], status: int) -> None:
    async with _client(create_app(_with_key(), manager=_manager())) as client:
        response = await client.post(path, json={"question": "hi"}, headers=headers)

    assert response.status_code == status


@pytest.mark.parametrize("path", ["/v1/chat", "/chat"])
async def test_chat_rejects_a_wrong_key(path: str) -> None:
    async with _client(create_app(_with_key(), manager=_manager())) as client:
        response = await client.get(path, params={"q": "hi"}, headers={"X-API-Key": "nope"})

    assert response.status_code == 401


@pytest.mark.parametrize("path", ["/v1/upload", "/upload"])
async def test_upload_rejects_a_missing_key(path: str) -> None:
    async with _client(create_app(_with_key(), manager=_manager())) as client:
        response = await client.post(path, files={"file": ("a.txt", b"hello", "text/plain")})

    assert response.status_code == 401


async def test_health_needs_no_key() -> None:
    async with _client(create_app(_with_key())) as client:
        response = await client.get("/v1/health")

    assert response.status_code == 200


def test_key_comparison_is_constant_time() -> None:
    with patch.object(hmac, "compare_digest", wraps=hmac.compare_digest) as compare:
        assert auth.api_key_matches("right-key", "right-key") is True
        assert auth.api_key_matches("wrong", "right-key") is False

    assert compare.call_count == 2


@pytest.mark.parametrize("provided", [None, "", "right-key ", "RIGHT-KEY", "rïght-key"])
def test_near_misses_do_not_match(provided: str | None) -> None:
    assert auth.api_key_matches(provided, "right-key") is False


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 500.0

    def __call__(self) -> float:
        return self.now


def test_limiter_allows_the_limit_then_blocks() -> None:
    limiter = RateLimiter(per_minute=3, max_clients=10, clock=FakeClock())

    results = [limiter.hit("ip:1") for _ in range(4)]

    assert results[:3] == [None, None, None]
    assert results[3] is not None and results[3] > 0


def test_limiter_refills_over_time() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_minute=60, max_clients=10, clock=clock)
    for _ in range(60):
        limiter.hit("ip:1")
    assert limiter.hit("ip:1") is not None

    clock.now += 1.0  # 60 per minute refills one request per second

    assert limiter.hit("ip:1") is None
    assert limiter.hit("ip:1") is not None


def test_limiter_memory_stays_capped() -> None:
    limiter = RateLimiter(per_minute=5, max_clients=100, clock=FakeClock())

    for number in range(10_000):
        limiter.hit(f"ip:{number}")

    assert len(limiter) == 100


def test_limiter_forgets_clients_whose_bucket_is_full_again() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_minute=5, max_clients=100, clock=clock)
    for number in range(50):
        limiter.hit(f"ip:{number}")

    clock.now += 61  # every bucket has refilled; tracking them changes nothing
    limiter.hit("ip:new")

    assert len(limiter) == 1


def test_limiter_with_zero_limit_allows_everything_and_tracks_nothing() -> None:
    limiter = RateLimiter(per_minute=0, max_clients=10)

    assert all(limiter.hit("ip:1") is None for _ in range(1000))
    assert len(limiter) == 0


async def test_rate_limit_is_per_client_ip_without_auth() -> None:
    app = create_app(Settings(api=APISettings(rate_limit_per_minute=2)), manager=_manager())

    async with _client(app, ip="10.0.0.1") as first, _client(app, ip="10.0.0.2") as second:
        codes = [
            (await first.post("/v1/query", json={"question": "hi"})).status_code for _ in "abc"
        ]
        other = await second.post("/v1/query", json={"question": "hi"})

    assert codes == [200, 200, 429]
    assert other.status_code == 200


async def test_rate_limit_follows_the_api_key_across_ips() -> None:
    app = create_app(_with_key(rate_limit_per_minute=2), manager=_manager())
    key = {"X-API-Key": "right-key"}

    async with _client(app, ip="10.0.0.1") as first, _client(app, ip="10.0.0.2") as second:
        await first.post("/v1/query", json={"question": "hi"}, headers=key)
        await second.post("/v1/query", json={"question": "hi"}, headers=key)
        third = await second.post("/v1/query", json={"question": "hi"}, headers=key)

    assert third.status_code == 429


async def test_wrong_keys_count_against_the_client_ip() -> None:
    # Guessing keys must not get a fresh bucket per guess.
    app = create_app(_with_key(rate_limit_per_minute=3), manager=_manager())

    async with _client(app) as client:
        codes = [
            (
                await client.post(
                    "/v1/query", json={"question": "hi"}, headers={"X-API-Key": f"guess-{n}"}
                )
            ).status_code
            for n in range(5)
        ]

    assert codes == [401, 401, 401, 429, 429]


async def test_rate_limit_zero_turns_limiting_off() -> None:
    app = create_app(Settings(api=APISettings(rate_limit_per_minute=0)), manager=_manager())

    async with _client(app) as client:
        codes = {
            (await client.post("/v1/query", json={"question": "hi"})).status_code for _ in range(70)
        }

    assert codes == {200}


async def test_health_is_never_rate_limited() -> None:
    app = create_app(Settings(api=APISettings(rate_limit_per_minute=1)))

    async with _client(app) as client:
        codes = {(await client.get("/v1/health")).status_code for _ in range(5)}

    assert codes == {200}


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------


async def test_cors_allows_only_configured_origins() -> None:
    settings = Settings(api=APISettings(cors_origins=["https://ui.example"]))

    async with _client(create_app(settings)) as client:
        allowed = await client.get("/v1/health", headers={"Origin": "https://ui.example"})
        denied = await client.get("/v1/health", headers={"Origin": "https://evil.example"})

    assert allowed.headers["access-control-allow-origin"] == "https://ui.example"
    assert "access-control-allow-origin" not in denied.headers


async def test_cors_preflight_allows_the_api_key_header() -> None:
    settings = Settings(api=APISettings(cors_origins=["https://ui.example"]))

    async with _client(create_app(settings)) as client:
        response = await client.options(
            "/v1/query",
            headers={
                "Origin": "https://ui.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-api-key, content-type",
            },
        )

    assert response.status_code == 200
    assert "x-api-key" in response.headers["access-control-allow-headers"].lower()


async def test_no_cross_origin_access_by_default() -> None:
    assert Settings().api.cors_origins == []

    async with _client(create_app(Settings())) as client:
        response = await client.get("/v1/health", headers={"Origin": "https://ui.example"})

    assert "access-control-allow-origin" not in response.headers


def test_cors_origins_drop_a_trailing_slash() -> None:
    settings = APISettings(cors_origins=["https://ui.example/", "http://localhost:3000"])

    assert settings.cors_origins == ["https://ui.example", "http://localhost:3000"]


@pytest.mark.parametrize("bad", ["ui.example", "https://ui.example/app", "ftp://ui.example"])
def test_cors_origins_must_be_scheme_and_host(bad: str) -> None:
    with pytest.raises(ValidationError, match="cors_origins"):
        APISettings(cors_origins=[bad])


def test_cors_origins_can_be_set_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__API__CORS_ORIGINS", '["https://ui.example"]')

    assert Settings().api.cors_origins == ["https://ui.example"]


# ---------------------------------------------------------------------------
# Question limits
# ---------------------------------------------------------------------------


async def test_questions_up_to_the_limit_are_accepted() -> None:
    async with _client(create_app(Settings(), manager=_manager())) as client:
        query = await client.post("/v1/query", json={"question": "x" * 4000})
        chat = await client.get("/v1/chat", params={"q": "x" * 4000})

    assert query.status_code == 200
    assert chat.status_code == 200


async def test_longer_questions_are_rejected() -> None:
    manager = _manager()
    async with _client(create_app(Settings(), manager=manager)) as client:
        query = await client.post("/v1/query", json={"question": "x" * 4001})
        chat = await client.get("/v1/chat", params={"q": "x" * 4001})

    for response in (query, chat):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "question_too_long"
    manager.answer_question.assert_not_called()


async def test_question_limit_comes_from_settings() -> None:
    settings = Settings(api=APISettings(max_question_chars=10))
    async with _client(create_app(settings, manager=_manager())) as client:
        response = await client.post("/v1/query", json={"question": "eleven char"})

    assert response.status_code == 422


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
async def test_blank_questions_are_rejected(question: str) -> None:
    async with _client(create_app(Settings(), manager=_manager())) as client:
        response = await client.post("/v1/query", json={"question": question})

    assert response.status_code == 422
