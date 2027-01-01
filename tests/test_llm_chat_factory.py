"""`create_chat_model(settings, role)`: provider selection, roles, fallbacks and keys.

These tests only build models; none of them sends a request.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import ValidationError

from rag_system.llm.chat import (
    FALLBACK_ERRORS,
    ChatModelConfigError,
    FakeChatModel,
    ModelSpec,
    build_chain,
    chain_specs,
    create_chat_model,
    reset_rate_limiters,
)
from rag_system.llm.chat.gemini import GeminiChatModel
from rag_system.llm.chat.ollama import OllamaChatModel
from rag_system.settings import Settings
from rag_system.settings.llm import LLMSettings

GEMINI_KEY = "fake-gemini-key"
GROQ_KEY = "fake-groq-key"


@pytest.fixture(autouse=True)
def _fresh_limiters() -> Iterator[None]:
    reset_rate_limiters()
    yield
    reset_rate_limiters()


def _settings(**llm: Any) -> Settings:
    return Settings(llm=LLMSettings(**llm))


def _keys(**llm: Any) -> Settings:
    return _settings(gemini_api_key=GEMINI_KEY, openai_compatible_api_key=GROQ_KEY, **llm)


def test_default_agent_is_a_stable_gemini_model_with_a_groq_fallback() -> None:
    specs = chain_specs(LLMSettings(), "agent")

    assert specs == [
        ModelSpec("gemini", "gemini-3.5-flash-lite"),
        ModelSpec("openai_compatible", "openai/gpt-oss-120b"),
    ]
    assert "preview" not in specs[0].model


def test_default_chain_wraps_the_models_in_fallbacks() -> None:
    model = create_chat_model(_keys(), "agent")

    assert isinstance(model, RunnableWithFallbacks)
    assert isinstance(model.runnable, GeminiChatModel)
    assert [type(m) for m in model.fallbacks] == [ChatOpenAI]
    assert model.exceptions_to_handle == FALLBACK_ERRORS


def test_gemini_model_gets_key_timeout_retries_and_limiter() -> None:
    chain = build_chain(_keys(request_timeout_seconds=12, max_retries=2), "agent")
    _, gemini = chain.links[0]

    assert isinstance(gemini, GeminiChatModel)
    assert gemini.model == "gemini-3.5-flash-lite"
    assert gemini.google_api_key is not None
    assert gemini.google_api_key.get_secret_value() == GEMINI_KEY
    assert gemini.timeout == 12
    # Google counts attempts, not retries: 2 retries are 3 attempts.
    assert gemini.max_retries == 3
    assert gemini.max_output_tokens == 2048
    # Google's default: newer Gemini models warn on every call if a temperature is set.
    assert gemini.temperature is None
    assert gemini.rate_limiter is not None
    assert gemini.metadata is not None
    assert gemini.metadata["rag_provider"] == "gemini"
    assert gemini.metadata["rag_model"] == "gemini-3.5-flash-lite"


def test_openai_compatible_model_defaults_to_groq() -> None:
    chain = build_chain(_keys(request_timeout_seconds=12, max_retries=2), "agent")
    spec, groq = chain.links[1]

    assert spec == ModelSpec("openai_compatible", "openai/gpt-oss-120b")
    assert isinstance(groq, ChatOpenAI)
    assert groq.model_name == "openai/gpt-oss-120b"
    assert groq.openai_api_base == "https://api.groq.com/openai/v1"
    assert groq.openai_api_key is not None
    assert groq.openai_api_key.get_secret_value() == GROQ_KEY  # type: ignore[union-attr]
    assert groq.request_timeout == 12
    assert groq.max_retries == 2
    assert groq.max_tokens == 2048
    assert groq.use_responses_api is False
    assert groq.rate_limiter is not None


def test_openai_compatible_base_url_is_configurable() -> None:
    settings = _settings(
        agent_model="openai_compatible:gpt-5.5-mini",
        fallback_models="none",
        openai_compatible_base_url="https://api.openai.com/v1",
        openai_compatible_api_key="sk-test",
    )

    model = create_chat_model(settings, "agent")

    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == "https://api.openai.com/v1"


def test_ollama_model_keeps_the_tag_after_the_colon() -> None:
    settings = _settings(
        agent_model="ollama:llama3.2:3b",
        fallback_models="none",
        ollama_base_url="http://gpu-box:11434",
        request_timeout_seconds=45,
    )

    model = create_chat_model(settings, "agent")

    assert isinstance(model, OllamaChatModel)
    assert isinstance(model, ChatOllama)
    assert model.model == "llama3.2:3b"
    assert model.base_url == "http://gpu-box:11434"
    assert model.num_predict == 2048
    assert model.client_kwargs == {"timeout": 45}
    # Ollama has no limit by default (0 requests per minute).
    assert model.rate_limiter is None


def test_fake_provider_needs_no_key() -> None:
    model = create_chat_model(_settings(agent_model="fake:demo", fallback_models="none"))

    assert isinstance(model, FakeChatModel)
    assert model.model_name == "demo"
    assert model.invoke("hi").content == "Fake reply from demo."


def test_no_fallback_gives_the_plain_model() -> None:
    model = create_chat_model(_keys(fallback_models="none"), "agent")

    assert isinstance(model, GeminiChatModel)


def test_rewriter_and_judge_default_to_the_agent_model() -> None:
    llm = LLMSettings(agent_model="fake:agent", fallback_models="fake:backup")

    assert chain_specs(llm, "rewriter") == chain_specs(llm, "agent")
    assert chain_specs(llm, "judge") == chain_specs(llm, "agent")


def test_each_role_can_use_its_own_model() -> None:
    llm = LLMSettings(
        agent_model="fake:agent",
        rewriter_model="fake:small",
        judge_model="openai_compatible:openai/gpt-oss-120b",
        fallback_models="fake:backup",
    )

    assert chain_specs(llm, "rewriter") == [ModelSpec("fake", "small"), ModelSpec("fake", "backup")]
    assert chain_specs(llm, "judge")[0] == ModelSpec("openai_compatible", "openai/gpt-oss-120b")


def test_a_fallback_equal_to_the_primary_is_dropped() -> None:
    llm = LLMSettings(agent_model="fake:a", fallback_models="fake:b, fake:a, fake:b, fake:c")

    assert [str(spec) for spec in chain_specs(llm, "agent")] == ["fake:a", "fake:b", "fake:c"]


def test_a_model_without_a_key_is_skipped_and_the_rest_still_work() -> None:
    chain = build_chain(_settings(openai_compatible_api_key=GROQ_KEY), "agent")

    assert [str(spec) for spec, _ in chain.links] == ["openai_compatible:openai/gpt-oss-120b"]
    assert [(str(s.spec), s.reason) for s in chain.skipped] == [
        ("gemini:gemini-3.5-flash-lite", "no API key: set GEMINI_API_KEY")
    ]
    assert isinstance(chain.model, ChatOpenAI)


def test_create_chat_model_warns_about_skipped_models() -> None:
    lines: list[str] = []
    handler = logger.add(lines.append, level="WARNING", format="{message}")
    try:
        create_chat_model(_settings(gemini_api_key=GEMINI_KEY), "agent")
    finally:
        logger.remove(handler)

    assert any("openai_compatible:openai/gpt-oss-120b" in line for line in lines)
    assert any("GROQ_API_KEY" in line for line in lines)


def test_no_usable_model_is_a_clear_error() -> None:
    with pytest.raises(ChatModelConfigError) as caught:
        create_chat_model(_settings(), "judge")

    message = str(caught.value)
    assert "judge" in message
    assert "GEMINI_API_KEY" in message
    assert "GROQ_API_KEY" in message
    assert "fake:" in message  # says how to run without any key


def test_model_reprs_hide_the_keys() -> None:
    chain = build_chain(_keys(), "agent")

    for _, model in chain.links:
        assert GEMINI_KEY not in repr(model)
        assert GROQ_KEY not in repr(model)


def test_roles_share_one_rate_limiter_per_provider() -> None:
    settings = _keys(rewriter_model="gemini:gemini-3.1-flash-lite")

    agent = build_chain(settings, "agent")
    rewriter = build_chain(settings, "rewriter")

    agent_gemini = agent.links[0][1]
    rewriter_gemini = rewriter.links[0][1]
    assert agent_gemini.rate_limiter is not None
    assert agent_gemini.rate_limiter is rewriter_gemini.rate_limiter
    assert agent.links[1][1].rate_limiter is not agent_gemini.rate_limiter


def test_a_zero_limit_turns_the_limiter_off() -> None:
    chain = build_chain(_keys(gemini_requests_per_minute=0), "agent")

    assert chain.links[0][1].rate_limiter is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("agent_model", "gemini-3.5-flash-lite"),
        ("agent_model", "gemni:gemini-3.5-flash-lite"),
        ("agent_model", "gemini:"),
        ("judge_model", "openai:gpt-5.5"),
        ("fallback_models", "fake:ok, nonsense"),
    ],
)
def test_bad_model_specs_are_rejected(field: str, value: str) -> None:
    with pytest.raises(ValidationError, match=field):
        LLMSettings.model_validate({field: value})


def test_bad_model_spec_from_the_environment_names_the_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG__LLM__AGENT_MODEL", "gpt-5.5")

    with pytest.raises(ValidationError, match="agent_model"):
        Settings()


def test_fallback_models_can_be_turned_off_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG__LLM__FALLBACK_MODELS", "none")

    assert chain_specs(Settings().llm, "agent") == [ModelSpec("gemini", "gemini-3.5-flash-lite")]


def test_groq_key_is_read_from_its_usual_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)

    key = Settings().llm.openai_compatible_api_key
    assert key is not None
    assert key.get_secret_value() == GROQ_KEY
