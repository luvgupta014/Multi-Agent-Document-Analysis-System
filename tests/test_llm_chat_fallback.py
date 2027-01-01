"""Fallback: which failures move a request to the next model, and which don't.

Real provider classes meet fake HTTP servers (`httpx2.MockTransport`, the HTTP library the
OpenAI SDK uses) or patched SDK calls, so no request leaves the machine.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import httpx2
import ollama
import pytest
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelInvalidRequestError,
    ModelRateLimitError,
)
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleInvalidRequestError
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import SecretStr

from rag_system.llm.chat import (
    FakeChatModel,
    GeminiInvalidKeyError,
    is_fallback_error,
    tool_calls,
    with_fallbacks,
)
from rag_system.llm.chat.gemini import GeminiChatModel
from rag_system.llm.chat.ollama import OllamaChatModel

GROQ_URL = "https://api.groq.com/openai/v1"
BAD_KEY_MESSAGE = (
    "Error calling model 'gemini-3.5-flash-lite' (INVALID_ARGUMENT): 400 INVALID_ARGUMENT. "
    "{'error': {'code': 400, 'message': 'API key not valid. Please pass a valid API key.', "
    "'status': 'INVALID_ARGUMENT', 'details': [{'reason': 'API_KEY_INVALID'}]}}"
)


def _groq(handler: Callable[[httpx2.Request], httpx2.Response]) -> ChatOpenAI:
    """A real ChatOpenAI whose HTTP requests go to `handler` instead of the network."""
    return ChatOpenAI(
        model="openai/gpt-oss-120b",
        api_key=SecretStr("test-key"),
        base_url=GROQ_URL,
        max_retries=0,
        use_responses_api=False,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )


def _status(code: int, requests: list[str]) -> Callable[[httpx2.Request], httpx2.Response]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(str(request.url))
        return httpx2.Response(code, json={"error": {"message": f"status {code}"}})

    return handler


def _completion(request: httpx2.Request) -> httpx2.Response:
    body = json.loads(request.content)
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "pong from groq"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
        },
    )


def _gemini() -> GeminiChatModel:
    return GeminiChatModel(model="gemini-3.5-flash-lite", api_key=SecretStr("broken"), retries=1)


def test_a_429_falls_back_to_the_next_model() -> None:
    requests: list[str] = []
    backup = FakeChatModel(script=["answer from the fallback"])
    model = with_fallbacks(_groq(_status(429, requests)), [backup])

    reply = model.invoke("hi")

    assert reply.content == "answer from the fallback"
    assert requests == [f"{GROQ_URL}/chat/completions"]
    assert len(backup.calls) == 1


@pytest.mark.parametrize("code", [500, 502, 503])
def test_server_errors_fall_back(code: int) -> None:
    model = with_fallbacks(_groq(_status(code, [])), [FakeChatModel(script=["ok"])])

    assert model.invoke("hi").content == "ok"


def test_a_timeout_falls_back() -> None:
    def too_slow(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timed out", request=request)

    model = with_fallbacks(_groq(too_slow), [FakeChatModel(script=["ok"])])

    assert model.invoke("hi").content == "ok"


def test_a_rejected_key_falls_back() -> None:
    model = with_fallbacks(_groq(_status(401, [])), [FakeChatModel(script=["ok"])])

    assert model.invoke("hi").content == "ok"


def test_the_fallback_can_be_a_real_provider_too() -> None:
    primary = FakeChatModel(script=[ModelRateLimitError("429 from the fake")])
    model = with_fallbacks(primary, [_groq(_completion)])

    reply = model.invoke("hi")

    assert reply.content == "pong from groq"
    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 9


def test_a_bad_request_does_not_fall_back() -> None:
    backup = FakeChatModel(script=["never used"])
    model = with_fallbacks(_groq(_status(400, [])), [backup])

    with pytest.raises(ModelInvalidRequestError):
        model.invoke("hi")
    assert backup.calls == []


def test_every_model_failing_raises_the_first_models_error() -> None:
    # RunnableWithFallbacks re-raises the primary's error; the UsageTracker has the rest.
    model = with_fallbacks(
        FakeChatModel(script=[ModelRateLimitError("first")]),
        [FakeChatModel(script=[ModelAPIError("second")])],
    )

    with pytest.raises(ModelRateLimitError, match="first"):
        model.invoke("hi")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ModelRateLimitError("429"), True),
        (ModelAPIError("503"), True),
        (ModelAuthenticationError("401"), True),
        (GeminiInvalidKeyError("bad key"), True),
        (TimeoutError("slow"), True),
        (ConnectionError("Ollama is not running"), True),
        (httpx.ReadTimeout("slow"), True),
        (ModelInvalidRequestError("400"), False),
        (ContextOverflowError("too long"), False),
        (ValueError("a bug"), False),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, BaseException) else str(value),
)
def test_which_errors_trigger_a_fallback(error: BaseException, expected: bool) -> None:
    assert is_fallback_error(error) is expected


def test_gemini_reports_a_bad_key_as_an_authentication_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Gemini answers a bad key with 400 INVALID_ARGUMENT, not 401 (checked 2027-01-01).
    def bad_key(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise GoogleInvalidRequestError(BAD_KEY_MESSAGE)

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", bad_key)

    with pytest.raises(GeminiInvalidKeyError) as caught:
        _gemini().invoke("hi")

    assert isinstance(caught.value, ModelAuthenticationError)
    assert isinstance(caught.value.__cause__, GoogleInvalidRequestError)
    assert "API_KEY_INVALID" in str(caught.value)


def test_a_broken_gemini_key_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_key(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise GoogleInvalidRequestError(BAD_KEY_MESSAGE)

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", bad_key)
    model = with_fallbacks(_gemini(), [FakeChatModel(script=["the fallback answered"])])

    assert model.invoke("hi").content == "the fallback answered"


async def test_a_broken_gemini_key_falls_back_in_async_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def bad_key(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise GoogleInvalidRequestError(BAD_KEY_MESSAGE)

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_agenerate", bad_key)
    model = with_fallbacks(_gemini(), [FakeChatModel(script=["async fallback"])])

    reply = await model.ainvoke("hi")

    assert reply.content == "async fallback"


def test_other_gemini_bad_requests_stay_bad_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_schema(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise GoogleInvalidRequestError("400 INVALID_ARGUMENT: bad function declaration")

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", bad_schema)
    backup = FakeChatModel(script=["never used"])

    with pytest.raises(GoogleInvalidRequestError):
        with_fallbacks(_gemini(), [backup]).invoke("hi")
    assert backup.calls == []


def test_gemini_stream_errors_are_classified_too(monkeypatch: pytest.MonkeyPatch) -> None:
    def bad_key(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise GoogleInvalidRequestError(BAD_KEY_MESSAGE)
        yield  # a generator, like the real _stream

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_stream", bad_key)

    with pytest.raises(GeminiInvalidKeyError):
        list(_gemini().stream("hi"))


@pytest.mark.parametrize(("status", "expected"), [(429, ModelRateLimitError), (503, ModelAPIError)])
def test_ollama_server_errors_become_standard_errors(
    monkeypatch: pytest.MonkeyPatch, status: int, expected: type[Exception]
) -> None:
    def failing(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ollama.ResponseError("model failed to load", status)

    monkeypatch.setattr(ChatOllama, "_generate", failing)

    with pytest.raises(expected):
        OllamaChatModel(model="llama3.2").invoke("hi")


async def test_ollama_async_and_streaming_calls_are_classified_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_stream(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ollama.ResponseError("out of memory", 500)
        yield

    async def failing_agenerate(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ollama.ResponseError("out of memory", 500)

    async def failing_astream(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ollama.ResponseError("out of memory", 500)
        yield

    monkeypatch.setattr(ChatOllama, "_stream", failing_stream)
    monkeypatch.setattr(ChatOllama, "_agenerate", failing_agenerate)
    monkeypatch.setattr(ChatOllama, "_astream", failing_astream)
    model = OllamaChatModel(model="llama3.2")

    with pytest.raises(ModelAPIError):
        list(model.stream("hi"))
    with pytest.raises(ModelAPIError):
        await model.ainvoke("hi")
    with pytest.raises(ModelAPIError):
        async for _ in model.astream("hi"):
            pass


async def test_gemini_async_streams_are_classified_too(monkeypatch: pytest.MonkeyPatch) -> None:
    async def bad_key(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise GoogleInvalidRequestError(BAD_KEY_MESSAGE)
        yield

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_astream", bad_key)

    with pytest.raises(GeminiInvalidKeyError):
        async for _ in _gemini().astream("hi"):
            pass


def test_ollama_not_found_is_not_a_fallback_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ollama.ResponseError("model 'llama9' not found", 404)

    monkeypatch.setattr(ChatOllama, "_generate", missing)

    with pytest.raises(ollama.ResponseError):
        with_fallbacks(OllamaChatModel(model="llama9"), [FakeChatModel()]).invoke("hi")


def test_ollama_not_running_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def not_running(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("Failed to connect to Ollama.")

    monkeypatch.setattr(ChatOllama, "_generate", not_running)
    model = with_fallbacks(OllamaChatModel(model="llama3.2"), [FakeChatModel(script=["ok"])])

    assert model.invoke("hi").content == "ok"


@tool
def search_documents(query: str) -> str:
    """Search the uploaded documents."""
    return query


def test_bind_tools_reaches_every_model_in_the_chain() -> None:
    primary = FakeChatModel(script=[ModelRateLimitError("429")])
    backup = FakeChatModel(script=[tool_calls(("search_documents", {"query": "solar"}))])
    model = with_fallbacks(primary, [backup])

    reply = model.bind_tools([search_documents]).invoke("How cheap is solar?")

    assert isinstance(reply, AIMessage)
    assert reply.tool_calls[0]["name"] == "search_documents"
    assert primary.calls[0].tool_names == ["search_documents"]
    assert backup.calls[0].tool_names == ["search_documents"]


def test_no_fallbacks_returns_the_model_itself() -> None:
    primary = FakeChatModel()

    assert with_fallbacks(primary, []) is primary


def test_a_failing_model_is_logged_with_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from rag_system.llm.chat import ModelSpec, build_chain, build_chat_model, factory
    from rag_system.settings import Settings
    from rag_system.settings.llm import LLMSettings

    real_build = build_chat_model

    def build(spec: ModelSpec, llm: LLMSettings) -> Any:
        if str(spec) == "fake:primary":
            return FakeChatModel(script=[ModelRateLimitError("429 quota exceeded")])
        return real_build(spec, llm)

    monkeypatch.setattr(factory, "build_chat_model", build)
    settings = Settings(llm=LLMSettings(agent_model="fake:primary", fallback_models="fake:backup"))
    chain = build_chain(settings, "agent")

    lines: list[str] = []
    handler = logger.add(lines.append, level="WARNING", format="{message}")
    try:
        reply = chain.model.invoke("hi")
    finally:
        logger.remove(handler)

    assert reply.content == "Fake reply from backup."
    assert any("fake:primary" in line and "ModelRateLimitError" in line for line in lines)
