"""Local models through ``langchain-ollama``, with server errors in the standard classes.

``langchain-ollama`` passes the Ollama client's ``ollama.ResponseError`` through unchanged,
whatever its HTTP status. ``OllamaChatModel`` turns 429 into ``ModelRateLimitError`` and 5xx
(for example a model that failed to load) into ``ModelAPIError``, so the fallback rule is
the same as for the hosted providers. A model that isn't pulled (404) stays an error.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any, override

import ollama
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.exceptions import ModelAPIError, ModelRateLimitError
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_ollama import ChatOllama


@contextmanager
def _standard_errors() -> Iterator[None]:
    try:
        yield
    except ollama.ResponseError as exc:
        if exc.status_code == 429:
            raise ModelRateLimitError(f"Ollama (429): {exc.error}") from exc
        if exc.status_code >= 500:
            raise ModelAPIError(f"Ollama ({exc.status_code}): {exc.error}") from exc
        raise


class OllamaChatModel(ChatOllama):
    """``ChatOllama`` that raises the standard LangChain errors for 429 and 5xx."""

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        with _standard_errors():
            return super()._generate(messages, stop, run_manager, **kwargs)

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        with _standard_errors():
            return await super()._agenerate(messages, stop, run_manager, **kwargs)

    @override
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        with _standard_errors():
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    @override
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        with _standard_errors():
            async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
                yield chunk
