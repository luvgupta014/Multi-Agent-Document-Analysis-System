"""Per-session conversation memory: the shared-history bug (problem 1) and its fix.

Before Task 4 the API held one `ManagerAgent` with one `ConversationMemory`, so every
user's questions went into every other user's prompts.
"""

from __future__ import annotations

import re

import httpx
import pytest

from rag_system.agents.manager import ManagerAgent
from rag_system.agents.memory import ConversationMemory, SessionMemoryStore
from rag_system.api.v1.app import create_app
from rag_system.llm.base import BaseLLM, LLMConfig
from rag_system.settings import Settings
from rag_system.settings.api import APISettings


class RecordingLLM(BaseLLM):
    """Routes every question to a direct answer and remembers every prompt."""

    def __init__(self) -> None:
        super().__init__(LLMConfig(provider="fake", model_name="fake"))
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "routing assistant" in prompt:
            return '{"action": "direct", "reason": "test"}'
        return "Noted."


def _manager(llm: BaseLLM, settings: Settings | None = None) -> ManagerAgent:
    return ManagerAgent(mcp_url="http://localhost:9999", llm=llm, settings=settings)


@pytest.fixture
def llm() -> RecordingLLM:
    return RecordingLLM()


@pytest.fixture
async def client(llm: RecordingLLM):
    app = create_app(Settings(), manager=_manager(llm))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


# ---------------------------------------------------------------------------
# The bug, through the API
# ---------------------------------------------------------------------------


async def test_one_session_never_sees_another_sessions_history(
    client: httpx.AsyncClient, llm: RecordingLLM
) -> None:
    first = await client.post(
        "/v1/query", json={"question": "My name is Alice.", "session_id": "tab-one-aaaa"}
    )
    assert first.status_code == 200
    llm.prompts.clear()

    second = await client.post(
        "/v1/query", json={"question": "What is my name?", "session_id": "tab-two-bbbb"}
    )

    assert second.status_code == 200
    assert llm.prompts, "the second question reached the LLM"
    assert all("Alice" not in prompt for prompt in llm.prompts)


async def test_the_same_session_keeps_its_history(
    client: httpx.AsyncClient, llm: RecordingLLM
) -> None:
    await client.post(
        "/v1/query", json={"question": "My name is Alice.", "session_id": "tab-one-aaaa"}
    )
    llm.prompts.clear()

    await client.post(
        "/v1/query", json={"question": "What is my name?", "session_id": "tab-one-aaaa"}
    )

    assert any("My name is Alice." in prompt for prompt in llm.prompts)


async def test_server_creates_a_session_id_when_missing_and_returns_it(
    client: httpx.AsyncClient, llm: RecordingLLM
) -> None:
    first = await client.post("/v1/query", json={"question": "My name is Alice."})
    session_id = first.json()["session_id"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{16,64}", session_id)

    llm.prompts.clear()
    again = await client.post(
        "/v1/query", json={"question": "What is my name?", "session_id": session_id}
    )

    assert again.json()["session_id"] == session_id
    assert any("My name is Alice." in prompt for prompt in llm.prompts)


async def test_two_requests_without_a_session_id_get_different_sessions(
    client: httpx.AsyncClient,
) -> None:
    one = await client.post("/v1/query", json={"question": "Hi"})
    two = await client.post("/v1/query", json={"question": "Hi"})

    assert one.json()["session_id"] != two.json()["session_id"]


async def test_chat_stream_returns_the_session_id_and_keeps_sessions_apart(
    client: httpx.AsyncClient, llm: RecordingLLM
) -> None:
    first = await client.get("/v1/chat", params={"q": "My name is Alice."})
    session_id = first.headers["X-Session-ID"]
    assert f'"session_id": "{session_id}"' in first.text  # also in the final event

    llm.prompts.clear()
    await client.get("/v1/chat", params={"q": "What is my name?", "session_id": "other-tab-1"})
    assert all("Alice" not in prompt for prompt in llm.prompts)

    llm.prompts.clear()
    await client.get("/v1/chat", params={"q": "What is my name?", "session_id": session_id})
    assert any("My name is Alice." in prompt for prompt in llm.prompts)


@pytest.mark.parametrize("bad", ["short", "has space in it", "x" * 65, "line\nbreak-123"])
async def test_malformed_session_ids_are_rejected(client: httpx.AsyncClient, bad: str) -> None:
    query = await client.post("/v1/query", json={"question": "Hi", "session_id": bad})
    chat = await client.get("/v1/chat", params={"q": "Hi", "session_id": bad})

    assert query.status_code == 422
    assert chat.status_code == 422
    assert query.json()["error"]["code"] == "validation_error"


async def test_legacy_query_path_also_uses_sessions(
    client: httpx.AsyncClient, llm: RecordingLLM
) -> None:
    await client.post(
        "/query", json={"question": "My name is Alice.", "session_id": "tab-one-aaaa"}
    )
    llm.prompts.clear()

    await client.post("/query", json={"question": "What is my name?", "session_id": "tab-two-bbbb"})

    assert all("Alice" not in prompt for prompt in llm.prompts)


# ---------------------------------------------------------------------------
# ManagerAgent: session_id is optional
# ---------------------------------------------------------------------------


async def test_manager_keeps_sessions_apart(llm: RecordingLLM) -> None:
    manager = _manager(llm)

    await manager.answer_question("My name is Alice.", session_id="session-a")
    llm.prompts.clear()
    await manager.answer_question("What is my name?", session_id="session-b")

    assert all("Alice" not in prompt for prompt in llm.prompts)
    assert len(manager.memory) == 0  # the default memory is untouched


async def test_manager_without_session_id_uses_one_shared_memory(llm: RecordingLLM) -> None:
    # Legacy callers (run_manager.py's REPL) pass no session_id and keep today's behavior.
    manager = _manager(llm)

    await manager.answer_question("My name is Alice.")
    llm.prompts.clear()
    await manager.answer_question("What is my name?")

    assert any("My name is Alice." in prompt for prompt in llm.prompts)
    assert len(manager.memory) == 4


def test_manager_session_limits_come_from_settings(llm: RecordingLLM) -> None:
    settings = Settings(api=APISettings(max_sessions=7, session_idle_minutes=3))

    store = _manager(llm, settings).sessions

    assert store.max_sessions == 7
    assert store.idle_timeout_seconds == 180


# ---------------------------------------------------------------------------
# SessionMemoryStore: capped and expiring
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_store_returns_the_same_memory_for_the_same_session() -> None:
    store = SessionMemoryStore(max_turns=3)

    memory = store.get("session-a")
    memory.add("user", "hello")

    assert store.get("session-a") is memory
    assert isinstance(memory, ConversationMemory)
    assert memory.max_turns == 3
    assert store.get("session-b") is not memory


def test_store_never_holds_more_than_max_sessions() -> None:
    store = SessionMemoryStore(max_sessions=3)

    for number in range(10):
        store.get(f"session-{number}")

    assert len(store) == 3
    assert "session-9" in store
    assert "session-0" not in store


def test_store_evicts_the_least_recently_used_session() -> None:
    store = SessionMemoryStore(max_sessions=2)
    store.get("old")
    store.get("newer")
    store.get("old")  # used again, so "newer" is now the least recent

    store.get("newest")

    assert "old" in store
    assert "newer" not in store


def test_store_forgets_idle_sessions() -> None:
    clock = FakeClock()
    store = SessionMemoryStore(idle_timeout_seconds=60, clock=clock)
    store.get("idle").add("user", "secret plan")
    clock.now += 30
    store.get("busy")

    clock.now += 31  # "idle" was last used 61 s ago, "busy" 31 s ago

    assert "idle" not in store
    assert "busy" in store
    assert len(store.get("idle")) == 0  # a fresh, empty memory


def test_using_a_session_resets_its_idle_timer() -> None:
    clock = FakeClock()
    store = SessionMemoryStore(idle_timeout_seconds=60, clock=clock)
    store.get("active")

    for _ in range(5):
        clock.now += 50
        store.get("active")

    assert "active" in store


def test_store_drop_removes_a_session() -> None:
    store = SessionMemoryStore()
    store.get("session-a")

    assert store.drop("session-a") is True
    assert store.drop("session-a") is False
    assert "session-a" not in store


@pytest.mark.parametrize(
    "kwargs", [{"max_sessions": 0}, {"idle_timeout_seconds": 0}, {"max_turns": -1}]
)
def test_store_rejects_nonsense_limits(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SessionMemoryStore(**kwargs)  # type: ignore[arg-type]
