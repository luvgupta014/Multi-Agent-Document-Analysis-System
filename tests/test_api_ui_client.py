"""The Streamlit UI keeps the server's session ID per browser tab and sends it back.

`AppTest` runs `ui/app.py` in-process, and `requests.get` is replaced with a fake
server, so no API has to run.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

UI_SCRIPT = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")


class FakeStream:
    """Enough of `requests.Response` for the UI's streaming loop."""

    def __init__(self, status: int, headers: dict[str, str], lines: list[str], body: Any = None):
        self.status_code = status
        self.ok = status < 400
        self.headers = headers
        self._lines = lines
        self._body = body
        self.text = json.dumps(body) if body is not None else ""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def iter_lines(self, decode_unicode: bool = False) -> Iterator[str]:
        yield from self._lines

    def json(self) -> Any:
        return self._body


class FakeServer:
    """Answers /v1/chat and hands out one session ID, like the real API."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeStream:
        self.calls.append({"url": url, **kwargs})
        session_id = kwargs["params"].get("session_id") or f"server-made-{len(self.calls):04d}"
        done: dict[str, Any] = {
            "done": True,
            "specialist_used": "None",
            "sources": [],
            "session_id": session_id,
        }
        return FakeStream(
            200,
            {"X-Session-ID": session_id, "X-Request-ID": "a" * 32},
            ['data: {"token": "Hello "}', "", f"data: {json.dumps(done)}"],
        )


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    monkeypatch.setenv("API_BASE_URL", "http://api.test")
    fake = FakeServer()
    with patch("requests.get", side_effect=fake.get):
        yield fake


def _ask(app: AppTest, question: str) -> None:
    app.chat_input[0].set_value(question).run()


def test_the_first_question_has_no_session_and_the_server_one_is_kept(server: FakeServer) -> None:
    app = AppTest.from_file(UI_SCRIPT, default_timeout=30).run()

    _ask(app, "My name is Alice.")

    assert server.calls[0]["url"] == "http://api.test/v1/chat"
    assert "session_id" not in server.calls[0]["params"]
    assert app.session_state["session_id"] == "server-made-0001"
    assert "Hello" in app.chat_message[-1].markdown[0].value


def test_follow_up_questions_send_the_session_id(server: FakeServer) -> None:
    app = AppTest.from_file(UI_SCRIPT, default_timeout=30).run()

    _ask(app, "My name is Alice.")
    _ask(app, "What is my name?")

    assert server.calls[1]["params"] == {"q": "What is my name?", "session_id": "server-made-0001"}


def test_two_tabs_get_two_sessions(server: FakeServer) -> None:
    first_tab = AppTest.from_file(UI_SCRIPT, default_timeout=30).run()
    second_tab = AppTest.from_file(UI_SCRIPT, default_timeout=30).run()

    _ask(first_tab, "My name is Alice.")
    _ask(second_tab, "What is my name?")

    assert first_tab.session_state["session_id"] != second_tab.session_state["session_id"]
    assert "session_id" not in server.calls[1]["params"]


def test_clearing_the_conversation_starts_a_new_session(server: FakeServer) -> None:
    app = AppTest.from_file(UI_SCRIPT, default_timeout=30).run()
    _ask(app, "My name is Alice.")

    app.button(key="clear_conversation").click().run()
    _ask(app, "What is my name?")

    assert app.session_state["session_id"] == "server-made-0002"
    assert "session_id" not in server.calls[1]["params"]


def test_api_errors_show_the_message_and_request_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_BASE_URL", "http://api.test")
    error = {
        "error": {
            "code": "question_too_long",
            "message": "The question has 4,001 characters; the limit is 4,000.",
            "request_id": "f" * 32,
        }
    }
    response = FakeStream(422, {"X-Request-ID": "f" * 32}, [], body=error)

    with patch("requests.get", return_value=response):
        app = AppTest.from_file(UI_SCRIPT, default_timeout=30).run()
        _ask(app, "x" * 4001)

    shown = " ".join(item.value for item in app.error)
    assert "the limit is 4,000" in shown
    assert "f" * 32 in shown
