"""
Tests for Phase 6 — /chat SSE, API key auth, rate limiting.

Task 4 builds the app with ``create_app(settings)`` and keeps the manager on the app's
state, so these tests give each test its own app instead of patching module globals.
The old paths (/chat, /query, /health) are aliases of the /v1 routes until Task 16.
"""

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from rag_system.api.v1.app import api_state, create_app
from rag_system.api.v1.routes import sse_events
from rag_system.settings import Settings
from rag_system.settings.api import APISettings
from rag_system.settings.security import SecuritySettings

# ---------------------------------------------------------------------------
# Shared answer fixture
# ---------------------------------------------------------------------------

_FAKE_RESULT = {
    "question": "What is solar energy?",
    "answer": "Solar energy is power from the sun.",
    "specialist_used": "document_retrieval",
    "total_time_ms": 50.0,
    "success": True,
    "sources": [
        {
            "id": "s1",
            "content": "Solar text.",
            "metadata": {"filename": "solar.txt", "chunk_index": 0},
            "similarity": 0.9,
        }
    ],
}


def _mock_manager() -> AsyncMock:
    mock_manager = AsyncMock()
    mock_manager.answer_question = AsyncMock(return_value=_FAKE_RESULT)
    return mock_manager


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def app():
    """The app with no auth enabled and no manager."""
    return create_app(Settings())


@pytest.fixture
async def api_client(app):
    async with _client(app) as ac:
        yield ac


@pytest.fixture
def app_with_auth():
    """The app with API_KEY=secret123."""
    return create_app(Settings(security=SecuritySettings(api_key=SecretStr("secret123"))))


@pytest.fixture
async def api_client_with_auth(app_with_auth):
    async with _client(app_with_auth) as ac:
        yield ac


# ===========================================================================
# TestSSEChat
# ===========================================================================


class TestSSEChat:
    async def test_chat_streams_tokens(self, app, api_client):
        """/chat should return a 200 StreamingResponse with SSE events."""
        api_state(app).manager = _mock_manager()

        response = await api_client.get("/chat", params={"q": "What is solar energy?"})

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        # Collect SSE lines
        events = [
            line[5:].strip() for line in response.text.splitlines() if line.startswith("data:")
        ]
        assert len(events) >= 2  # at least some tokens + done

        # Last event must be done=True
        last = json.loads(events[-1])
        assert last.get("done") is True
        assert "specialist_used" in last

    async def test_chat_empty_query_rejected(self, api_client):
        response = await api_client.get("/chat", params={"q": "   "})
        assert response.status_code == 422

    async def test_chat_no_manager(self, app, api_client):
        api_state(app).manager = None
        response = await api_client.get("/chat", params={"q": "hello"})
        assert response.status_code == 503

    async def test_chat_tokens_reconstruct_answer(self, app, api_client):
        """Concatenating token events should reconstruct the full answer."""
        api_state(app).manager = _mock_manager()

        response = await api_client.get("/chat", params={"q": "solar"})

        events = [
            line[5:].strip() for line in response.text.splitlines() if line.startswith("data:")
        ]
        tokens = "".join(
            json.loads(e).get("token", "") for e in events if not json.loads(e).get("done")
        )
        assert "Solar energy" in tokens or "solar" in tokens.lower()


# ===========================================================================
# TestAPIKeyAuth
# ===========================================================================


class TestAPIKeyAuth:
    async def test_no_auth_required_when_key_blank(self, api_client):
        """/health should be accessible without X-API-Key when API_KEY is blank."""
        response = await api_client.get("/health")
        assert response.status_code == 200

    async def test_query_blocked_without_key(self, app_with_auth, api_client_with_auth):
        """POST /query without header returns 401."""
        api_state(app_with_auth).manager = _mock_manager()
        response = await api_client_with_auth.post("/query", json={"question": "hello"})
        assert response.status_code == 401

    async def test_query_accepted_with_correct_key(self, app_with_auth, api_client_with_auth):
        """POST /query with correct X-API-Key returns 200."""
        api_state(app_with_auth).manager = _mock_manager()
        response = await api_client_with_auth.post(
            "/query",
            json={"question": "hello"},
            headers={"X-API-Key": "secret123"},
        )
        assert response.status_code == 200

    async def test_chat_blocked_without_key(self, app_with_auth, api_client_with_auth):
        api_state(app_with_auth).manager = _mock_manager()
        response = await api_client_with_auth.get("/chat", params={"q": "hi"})
        assert response.status_code == 401

    async def test_chat_accepted_with_correct_key(self, app_with_auth, api_client_with_auth):
        api_state(app_with_auth).manager = _mock_manager()
        response = await api_client_with_auth.get(
            "/chat",
            params={"q": "solar energy"},
            headers={"X-API-Key": "secret123"},
        )
        assert response.status_code == 200

    async def test_wrong_key_returns_401(self, app_with_auth, api_client_with_auth):
        api_state(app_with_auth).manager = AsyncMock()
        response = await api_client_with_auth.get(
            "/chat",
            params={"q": "solar"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert response.status_code == 401


# ===========================================================================
# TestRateLimiting
# ===========================================================================


class TestRateLimiting:
    async def test_rate_limit_triggers_at_threshold(self):
        """The request after the per-minute limit gets 429."""
        app = create_app(Settings(api=APISettings(rate_limit_per_minute=3)))
        api_state(app).manager = _mock_manager()

        async with _client(app) as client:
            codes = [
                (await client.post("/query", json={"question": "hi"})).status_code for _ in range(4)
            ]

        assert codes == [200, 200, 200, 429]

    async def test_rate_limit_zero_disables(self):
        """With rate_limit_per_minute == 0, no limiting is applied."""
        app = create_app(Settings(api=APISettings(rate_limit_per_minute=0)))
        api_state(app).manager = _mock_manager()

        async with _client(app) as client:
            for _ in range(5):
                r = await client.post("/query", json={"question": "hi"})
                assert r.status_code == 200


# ===========================================================================
# TestSSEHelpers
# ===========================================================================


class TestSSEHelpers:
    async def test_sse_stream_yields_done_event(self):
        """sse_events should always end with a done=True event."""
        events = []
        async for chunk in sse_events("test question", _mock_manager(), "session-1234"):
            if chunk.startswith("data:"):
                events.append(json.loads(chunk[5:].strip()))

        done_events = [e for e in events if e.get("done")]
        assert len(done_events) == 1
        assert done_events[0]["specialist_used"] == "document_retrieval"
        assert done_events[0]["session_id"] == "session-1234"

    async def test_sse_stream_tokens_non_empty(self):
        """Token events should carry non-empty strings."""
        token_events = []
        async for chunk in sse_events("test", _mock_manager(), "session-1234"):
            if chunk.startswith("data:"):
                payload = json.loads(chunk[5:].strip())
                if "token" in payload:
                    token_events.append(payload["token"])

        assert len(token_events) > 0
        assert all(isinstance(t, str) for t in token_events)
