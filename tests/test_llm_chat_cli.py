"""`rag llm ping`: one short prompt per role, showing which model answered."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.exceptions import ModelRateLimitError
from typer.testing import CliRunner

from rag_system.cli import app
from rag_system.llm.chat import (
    FakeChatModel,
    GeminiInvalidKeyError,
    ModelSpec,
    build_chat_model,
    factory,
)
from rag_system.settings.llm import LLMSettings

ANSI = re.compile(r"\x1b\[[0-9;]*m")
runner = CliRunner()


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, FakeChatModel]]:
    """Replace the models named in the returned dict ("fake:NAME") with scripted fakes."""
    models: dict[str, FakeChatModel] = {}
    real_build = build_chat_model

    def build(spec: ModelSpec, llm: LLMSettings) -> Any:
        return models.get(str(spec)) or real_build(spec, llm)

    monkeypatch.setattr(factory, "build_chat_model", build)
    yield models


def _ping(*args: str, **env: str) -> tuple[int, str]:
    result = runner.invoke(app, ["llm", "ping", *args], env=env)
    return result.exit_code, ANSI.sub("", result.output)


def test_ping_is_no_longer_a_stub() -> None:
    code, output = _ping("--help")

    assert code == 0
    assert "planned in Task" not in output


def test_ping_shows_the_answer_and_the_model() -> None:
    code, output = _ping(RAG__LLM__AGENT_MODEL="fake:demo", RAG__LLM__FALLBACK_MODELS="none")

    assert code == 0, output
    assert "agent, rewriter, judge" in output  # three roles, one chain, one request
    assert "fake:demo" in output
    assert "ok" in output
    assert "Fake reply from demo." in output
    assert output.count("Fake reply from demo.") == 1


def test_ping_shows_the_fallback_answering(scripted: dict[str, FakeChatModel]) -> None:
    scripted["fake:primary"] = FakeChatModel(
        model_name="primary",
        script=[GeminiInvalidKeyError("Gemini rejected the API key (400 API_KEY_INVALID)")],
    )

    code, output = _ping(
        RAG__LLM__AGENT_MODEL="fake:primary", RAG__LLM__FALLBACK_MODELS="fake:backup"
    )

    assert code == 0, output
    assert re.search(r"fake:primary\s+failed", output)
    assert "GeminiInvalidKeyError" in output
    assert re.search(r"fake:backup\s+ok", output)
    assert "answered by fake:backup (fallback 1)" in output


def test_ping_fails_when_no_model_answers(scripted: dict[str, FakeChatModel]) -> None:
    scripted["fake:primary"] = FakeChatModel(script=[ModelRateLimitError("429 quota")])
    scripted["fake:backup"] = FakeChatModel(script=[ModelRateLimitError("429 again")])

    code, output = _ping(
        RAG__LLM__AGENT_MODEL="fake:primary", RAG__LLM__FALLBACK_MODELS="fake:backup"
    )

    assert code == 1
    assert "no model answered" in output
    assert "Traceback" not in output


def test_ping_lists_models_skipped_for_a_missing_key() -> None:
    code, output = _ping(RAG__LLM__FALLBACK_MODELS="fake:backup")

    assert code == 0, output
    assert re.search(r"gemini:gemini-3\.5-flash-lite\s+skipped", output)
    assert "GEMINI_API_KEY" in output
    assert "answered by fake:backup" in output


def test_ping_without_any_usable_model_explains_what_to_set() -> None:
    code, output = _ping()

    assert code == 1
    assert "GEMINI_API_KEY" in output
    assert "GROQ_API_KEY" in output
    assert "Traceback" not in output


def test_ping_reports_invalid_settings_without_a_traceback() -> None:
    code, output = _ping(RAG__LLM__AGENT_MODEL="gpt-5.5")

    assert code == 1
    assert "llm.agent_model" in output
    assert "Traceback" not in output


def test_ping_one_role(scripted: dict[str, FakeChatModel]) -> None:
    code, output = _ping(
        "--role",
        "judge",
        RAG__LLM__AGENT_MODEL="fake:agent",
        RAG__LLM__JUDGE_MODEL="fake:judge",
        RAG__LLM__FALLBACK_MODELS="none",
    )

    assert code == 0, output
    assert "judge" in output
    assert "fake:judge" in output
    assert "fake:agent" not in output


def test_ping_roles_with_different_models_are_pinged_separately() -> None:
    code, output = _ping(
        RAG__LLM__AGENT_MODEL="fake:agent",
        RAG__LLM__REWRITER_MODEL="fake:small",
        RAG__LLM__FALLBACK_MODELS="none",
    )

    assert code == 0, output
    assert "agent, judge" in output
    assert "rewriter" in output
    assert "Fake reply from agent." in output
    assert "Fake reply from small." in output


def test_ping_sends_the_given_prompt(scripted: dict[str, FakeChatModel]) -> None:
    scripted["fake:demo"] = FakeChatModel(model_name="demo", script=["hello back"])

    code, output = _ping(
        "--prompt",
        "Say hello",
        RAG__LLM__AGENT_MODEL="fake:demo",
        RAG__LLM__FALLBACK_MODELS="none",
    )

    assert code == 0, output
    assert scripted["fake:demo"].calls[0].messages[-1].content == "Say hello"
    assert "hello back" in output
