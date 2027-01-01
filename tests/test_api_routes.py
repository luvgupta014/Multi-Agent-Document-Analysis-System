"""Routes live under /v1; the old paths stay as deprecated aliases until Task 16."""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from loguru import logger
from pydantic import SecretStr

from rag_system.api.v1.app import api_state, create_app
from rag_system.llm.base import LLMError
from rag_system.settings import Settings
from rag_system.settings.llm import LLMSettings
from rag_system.settings.observability import ObservabilitySettings

_RESULT = {
    "question": "What is solar energy?",
    "answer": "Solar energy is power from the sun.",
    "specialist_used": "document_retrieval",
    "total_time_ms": 50.0,
    "success": True,
    "sources": [{"id": "s1", "content": "Solar.", "metadata": {}, "similarity": 0.9}],
}


def _manager() -> MagicMock:
    manager = MagicMock()
    manager.answer_question = AsyncMock(return_value=_RESULT)
    return manager


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(Settings(), manager=_manager())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


@pytest.mark.parametrize("prefix", ["/v1", ""])
async def test_query_works_on_both_paths(client: httpx.AsyncClient, prefix: str) -> None:
    response = await client.post(f"{prefix}/query", json={"question": "What is solar energy?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == _RESULT["answer"]
    assert body["sources"] == _RESULT["sources"]
    assert body["session_id"]


@pytest.mark.parametrize("prefix", ["/v1", ""])
async def test_chat_works_on_both_paths(client: httpx.AsyncClient, prefix: str) -> None:
    response = await client.get(f"{prefix}/chat", params={"q": "solar"})

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    events = [
        json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")
    ]
    assert "".join(event.get("token", "") for event in events).strip() == _RESULT["answer"]
    assert events[-1]["done"] is True
    assert events[-1]["session_id"] == response.headers["X-Session-ID"]


@pytest.mark.parametrize("prefix", ["/v1", ""])
async def test_health_works_on_both_paths(client: httpx.AsyncClient, prefix: str) -> None:
    response = await client.get(f"{prefix}/health")

    assert response.json() == {
        "status": "healthy",
        "service": "Manager REST API",
        "version": "1.0.0",
        "manager_ready": True,
    }


async def test_query_passes_top_k_and_session_to_the_manager() -> None:
    manager = _manager()
    app = create_app(Settings(), manager=manager)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        await client.post(
            "/v1/query", json={"question": "hi", "top_k": 7, "session_id": "my-session-1"}
        )

    manager.answer_question.assert_awaited_once_with("hi", top_k=7, session_id="my-session-1")


def test_old_paths_are_marked_deprecated_in_the_openapi_schema() -> None:
    paths = create_app(Settings()).openapi()["paths"]

    for old, method in [("/query", "post"), ("/chat", "get"), ("/upload", "post")]:
        assert paths[old][method].get("deprecated") is True
        assert not paths[f"/v1{old}"][method].get("deprecated", False)


def test_openapi_documents_the_error_shape() -> None:
    schema = create_app(Settings()).openapi()

    responses = schema["paths"]["/v1/query"]["post"]["responses"]
    assert "ErrorResponse" in json.dumps(responses["401"])
    assert "ErrorResponse" in schema["components"]["schemas"]


def test_the_module_level_app_is_built_by_create_app() -> None:
    from rag_system.api.app import app

    # FastAPI 0.168.5+ keeps included routers nested, so look at the schema, not app.routes.
    assert "/v1/query" in app.openapi()["paths"]


# ---------------------------------------------------------------------------
# Lifespan: building the manager
# ---------------------------------------------------------------------------


@pytest.fixture
def restore_loguru() -> Iterator[None]:
    yield
    logger.remove()
    logger.add(sys.stderr)


def _settings(tmp_path: Path, **llm: object) -> Settings:
    return Settings(
        llm=LLMSettings(**llm),  # type: ignore[arg-type]
        observability=ObservabilitySettings(log_dir=tmp_path),
    )


def test_lifespan_builds_the_manager(tmp_path: Path, restore_loguru: None) -> None:
    app = create_app(_settings(tmp_path, gemini_api_key=SecretStr("real-looking-key")))

    with (
        patch("rag_system.api.v1.app.create_llm", return_value=MagicMock()) as factory,
        TestClient(app) as client,
    ):
        assert client.get("/v1/health").json()["manager_ready"] is True
        assert api_state(app).manager is not None

    factory.assert_called_once()


def test_lifespan_leaves_the_manager_unset_with_a_placeholder_key(
    tmp_path: Path, restore_loguru: None
) -> None:
    app = create_app(_settings(tmp_path, gemini_api_key=SecretStr("your_gemini_api_key_here")))

    with TestClient(app) as client:
        assert client.get("/v1/health").json()["manager_ready"] is False


def test_lifespan_leaves_the_manager_unset_when_the_llm_fails(
    tmp_path: Path, restore_loguru: None
) -> None:
    app = create_app(_settings(tmp_path))

    with (
        patch("rag_system.api.v1.app.create_llm", side_effect=LLMError("no key")),
        TestClient(app) as client,
    ):
        response = client.post("/v1/query", json={"question": "hi"})

    assert response.status_code == 503
