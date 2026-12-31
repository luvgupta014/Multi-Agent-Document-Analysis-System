"""One JSON error shape and a request ID on every response and log line."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import SecretStr

from rag_system.api.v1.app import api_state, create_app
from rag_system.api.v1.errors import code_for_status
from rag_system.settings import Settings
from rag_system.settings.api import APISettings
from rag_system.settings.observability import ObservabilitySettings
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


def _client(app: FastAPI, *, raise_app_exceptions: bool = True) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def _assert_error_shape(response: httpx.Response, status: int, code: str) -> dict[str, str]:
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "request_id"}
    assert error["code"] == code
    assert error["message"]
    assert error["request_id"] == response.headers["X-Request-ID"]
    return dict(error)


# ---------------------------------------------------------------------------
# Error shape
# ---------------------------------------------------------------------------


async def test_unknown_path_is_a_not_found_error() -> None:
    async with _client(create_app(Settings())) as client:
        response = await client.get("/v1/nope")

    _assert_error_shape(response, 404, "not_found")


async def test_wrong_method_is_a_method_not_allowed_error() -> None:
    async with _client(create_app(Settings())) as client:
        response = await client.delete("/v1/health")

    _assert_error_shape(response, 405, "method_not_allowed")


async def test_invalid_body_is_a_validation_error_naming_the_field() -> None:
    async with _client(create_app(Settings(), manager=_manager())) as client:
        response = await client.post("/v1/query", json={"top_k": 5})

    error = _assert_error_shape(response, 422, "validation_error")
    assert "question" in error["message"]


async def test_validation_errors_do_not_echo_the_input() -> None:
    async with _client(create_app(Settings(), manager=_manager())) as client:
        response = await client.post("/v1/query", json={"question": "hi", "top_k": "sk-secret-99"})

    error = _assert_error_shape(response, 422, "validation_error")
    assert "sk-secret-99" not in response.text
    assert "top_k" in error["message"]


async def test_wrong_api_key_is_an_unauthorized_error() -> None:
    settings = Settings(security=SecuritySettings(api_key=SecretStr("right-key")))
    async with _client(create_app(settings, manager=_manager())) as client:
        response = await client.post(
            "/v1/query", json={"question": "hi"}, headers={"X-API-Key": "wrong-key"}
        )

    _assert_error_shape(response, 401, "unauthorized")
    assert "right-key" not in response.text


async def test_rate_limited_error_says_when_to_retry() -> None:
    settings = Settings(api=APISettings(rate_limit_per_minute=1))
    async with _client(create_app(settings, manager=_manager())) as client:
        await client.post("/v1/query", json={"question": "hi"})
        response = await client.post("/v1/query", json={"question": "hi"})

    _assert_error_shape(response, 429, "rate_limited")
    assert int(response.headers["Retry-After"]) >= 1


async def test_manager_not_ready_is_a_not_ready_error() -> None:
    async with _client(create_app(Settings())) as client:
        response = await client.post("/v1/query", json={"question": "hi"})

    _assert_error_shape(response, 503, "not_ready")


async def test_unexpected_exception_is_an_internal_error_without_details() -> None:
    manager = MagicMock()
    manager.answer_question = AsyncMock(side_effect=RuntimeError("db password is hunter2"))
    app = create_app(Settings(), manager=manager)

    async with _client(app, raise_app_exceptions=False) as client:
        response = await client.post("/v1/query", json={"question": "hi"})

    _assert_error_shape(response, 500, "internal_error")
    assert "hunter2" not in response.text


@pytest.mark.parametrize(
    ("status", "code"),
    [(404, "not_found"), (409, "conflict"), (418, "i_m_a_teapot"), (599, "error")],
)
def test_every_status_has_a_code(status: int, code: str) -> None:
    assert code_for_status(status) == code


async def test_http_errors_from_routes_keep_their_message_but_hide_5xx_details() -> None:
    app = create_app(Settings())

    @app.get("/boom/{kind}")
    async def boom(kind: str) -> None:
        if kind == "conflict":
            raise HTTPException(409, detail="Already exists.")
        if kind == "structured":
            raise HTTPException(400, detail={"field": "x"})
        raise HTTPException(502, detail="upstream said: password=hunter2")

    async with _client(app) as client:
        conflict = await client.get("/boom/conflict")
        structured = await client.get("/boom/structured")
        upstream = await client.get("/boom/upstream")

    assert _assert_error_shape(conflict, 409, "conflict")["message"] == "Already exists."
    assert _assert_error_shape(structured, 400, "bad_request")["message"] == "Bad Request."
    _assert_error_shape(upstream, 502, "bad_gateway")
    assert "hunter2" not in upstream.text


async def test_legacy_paths_use_the_same_error_shape() -> None:
    async with _client(create_app(Settings())) as client:
        response = await client.get("/chat", params={"q": "   "})

    _assert_error_shape(response, 422, "empty_question")


# ---------------------------------------------------------------------------
# Request IDs
# ---------------------------------------------------------------------------


async def test_every_response_carries_a_request_id() -> None:
    app = create_app(Settings(), manager=_manager())
    async with _client(app) as client:
        responses = [
            await client.get("/v1/health"),
            await client.get("/health"),
            await client.get("/v1/nope"),
            await client.get("/v1/chat", params={"q": "hi"}),
            await client.post("/v1/query", json={"question": "hi"}),
        ]

    ids = [response.headers["X-Request-ID"] for response in responses]
    assert all(re.fullmatch(r"[0-9a-f]{32}", rid) for rid in ids)
    assert len(set(ids)) == len(ids)


async def test_a_well_formed_incoming_request_id_is_kept() -> None:
    async with _client(create_app(Settings())) as client:
        response = await client.get("/v1/health", headers={"X-Request-ID": "trace-abc.123_x"})

    assert response.headers["X-Request-ID"] == "trace-abc.123_x"


@pytest.mark.parametrize("bad", ["x" * 65, "has space", "inject\u2028line", ""])
async def test_a_malformed_incoming_request_id_is_replaced(bad: str) -> None:
    async with _client(create_app(Settings())) as client:
        response = await client.get("/v1/health", headers=[(b"X-Request-ID", bad.encode())])

    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Request-ID"])


async def test_request_id_is_bound_to_log_lines() -> None:
    lines: list[str] = []
    sink = logger.add(
        lines.append,
        format="{extra[request_id]}|{message}",
        level="DEBUG",
        filter=lambda record: "request_id" in record["extra"],
    )
    try:
        async with _client(create_app(Settings(), manager=_manager())) as client:
            response = await client.post("/v1/query", json={"question": "hi"})
    finally:
        logger.remove(sink)

    rid = response.headers["X-Request-ID"]
    request_lines = [line for line in lines if line.startswith(f"{rid}|")]
    assert any("/v1/query" in line and "200" in line for line in request_lines)


@pytest.fixture
def restore_loguru() -> Iterator[None]:
    yield
    logger.remove()
    logger.add(sys.stderr)


def test_log_files_show_the_request_id(tmp_path: Path, restore_loguru: None) -> None:
    from fastapi.testclient import TestClient

    settings = Settings(observability=ObservabilitySettings(log_dir=tmp_path))

    # The lifespan sets up logging; patching the LLM keeps it offline.
    app = create_app(settings, manager=_manager())
    with TestClient(app) as client:
        rid = client.get("/v1/health").headers["X-Request-ID"]
        logger.info("outside any request")
    logger.remove()  # flushes the queued file sinks

    text = (tmp_path / "manager_api.log").read_text(encoding="utf-8")
    assert any(rid in line and "/v1/health" in line for line in text.splitlines())
    assert any(" | - | " in line and "outside any request" in line for line in text.splitlines())


async def test_api_state_keeps_the_key_out_of_its_repr() -> None:
    settings = Settings(security=SecuritySettings(api_key=SecretStr("do-not-print")))

    state = api_state(create_app(settings))

    assert "do-not-print" not in repr(state)
