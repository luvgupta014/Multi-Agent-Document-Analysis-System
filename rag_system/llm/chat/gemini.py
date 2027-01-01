"""Gemini through ``langchain-google-genai``, with a bad key reported as an auth error.

``langchain-google-genai`` 4.x runs on Google's current ``google-genai`` SDK and already
turns Gemini's HTTP errors into the standard LangChain classes (429 into
``ModelRateLimitError``, 5xx into ``ModelAPIError``). One case is left: Gemini answers a
bad API key with ``400 INVALID_ARGUMENT`` and the reason ``API_KEY_INVALID``, which becomes
an invalid-request error. ``GeminiChatModel`` raises ``GeminiInvalidKeyError`` instead, so a
broken or revoked key moves the request to the fallback model like a 401 would.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any, override

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.exceptions import ModelInvalidRequestError
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI

from rag_system.llm.chat.errors import GeminiInvalidKeyError

BAD_KEY_MARKERS = ("API_KEY_INVALID", "API key not valid")


@contextmanager
def _bad_key_is_an_auth_error() -> Iterator[None]:
    try:
        yield
    except ModelInvalidRequestError as exc:
        if any(marker in str(exc) for marker in BAD_KEY_MARKERS):
            raise GeminiInvalidKeyError(
                "Gemini rejected the API key (400 API_KEY_INVALID). Check GEMINI_API_KEY."
            ) from exc
        raise


class GeminiChatModel(ChatGoogleGenerativeAI):
    """``ChatGoogleGenerativeAI`` that raises ``GeminiInvalidKeyError`` for a bad key."""

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        with _bad_key_is_an_auth_error():
            return super()._generate(messages, stop, run_manager, **kwargs)

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        with _bad_key_is_an_auth_error():
            return await super()._agenerate(messages, stop, run_manager, **kwargs)

    @override
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        with _bad_key_is_an_auth_error():
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    @override
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        with _bad_key_is_an_auth_error():
            async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
                yield chunk
