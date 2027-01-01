"""Token usage and cost per model call, read from the responses.

Providers report how many tokens each call used, and LangChain puts the numbers in
``AIMessage.usage_metadata``. ``UsageTracker`` is a callback handler: pass it in the
``config`` of a call and it records every model call, including the ones that failed
before a fallback answered::

    tracker = UsageTracker()
    model.invoke(messages, config={"callbacks": [tracker]})
    tracker.calls  # one ChatCall per model call, in order
    tracker.totals()  # tokens, calls and cost per "provider:model"
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, override
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from rag_system.llm.chat.pricing import estimate_cost
from rag_system.llm.chat.specs import ModelSpec
from rag_system.settings.llm import CHAT_PROVIDERS


@dataclass(frozen=True)
class ChatCall:
    """One call to one model."""

    provider: str
    model: str
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    """Estimated at list price; None if the model has no known price."""
    error: BaseException | None = None
    reply: AIMessage | None = None

    @property
    def label(self) -> str:
        """``"provider:model"``."""
        return f"{self.provider}:{self.model}"

    @property
    def spec(self) -> ModelSpec | None:
        """The model as a spec, or None for a provider this package doesn't build."""
        for known in CHAT_PROVIDERS:
            if self.provider == known:
                return ModelSpec(known, self.model)
        return None


@dataclass
class ModelUsage:
    """Totals for one model."""

    calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def _labels(metadata: dict[str, Any] | None) -> tuple[str, str]:
    """Provider and model: ours (``rag_provider``) first, then LangChain's ``ls_`` ones."""
    metadata = metadata or {}
    provider = metadata.get("rag_provider") or metadata.get("ls_provider") or "unknown"
    model = metadata.get("rag_model") or metadata.get("ls_model_name") or "unknown"
    return str(provider), str(model)


class UsageTracker(BaseCallbackHandler):
    """Records tokens, time, cost and errors of every chat model call it sees."""

    run_inline = True

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._started: dict[UUID, tuple[str, str, float]] = {}
        self._calls: list[ChatCall] = []

    @property
    def calls(self) -> list[ChatCall]:
        """Every call so far, oldest first."""
        with self._lock:
            return list(self._calls)

    @property
    def answered_by(self) -> ChatCall | None:
        """The last call that succeeded."""
        for call in reversed(self.calls):
            if call.error is None:
                return call
        return None

    @property
    def total_cost_usd(self) -> float:
        """Estimated dollars for all calls with a known price."""
        return sum(call.cost_usd or 0.0 for call in self.calls)

    def totals(self) -> dict[str, ModelUsage]:
        """Usage per ``"provider:model"``."""
        totals: dict[str, ModelUsage] = {}
        for call in self.calls:
            usage = totals.setdefault(call.label, ModelUsage())
            usage.calls += 1
            usage.failed_calls += call.error is not None
            usage.input_tokens += call.input_tokens
            usage.output_tokens += call.output_tokens
            usage.cost_usd += call.cost_usd or 0.0
        return totals

    @override
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        provider, model = _labels(metadata)
        with self._lock:
            self._started[run_id] = (provider, model, time.perf_counter())

    def _finish(self, run_id: UUID) -> tuple[str, str, float]:
        with self._lock:
            provider, model, started = self._started.pop(
                run_id, ("unknown", "unknown", time.perf_counter())
            )
            return provider, model, time.perf_counter() - started

    def _record(self, call: ChatCall) -> None:
        with self._lock:
            self._calls.append(call)

    @override
    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        provider, model, seconds = self._finish(run_id)
        generation = response.generations[0][0] if response.generations else None
        message = generation.message if isinstance(generation, ChatGeneration) else None
        reply = message if isinstance(message, AIMessage) else None
        usage = reply.usage_metadata if reply is not None else None
        input_tokens = usage["input_tokens"] if usage else 0
        output_tokens = usage["output_tokens"] if usage else 0
        self._record(
            ChatCall(
                provider=provider,
                model=model,
                seconds=seconds,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=estimate_cost(provider, model, input_tokens, output_tokens),
                reply=reply,
            )
        )

    @override
    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        provider, model, seconds = self._finish(run_id)
        self._record(ChatCall(provider=provider, model=model, seconds=seconds, error=error))
