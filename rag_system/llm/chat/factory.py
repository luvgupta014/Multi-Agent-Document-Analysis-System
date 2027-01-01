"""``create_chat_model(settings, role)``: the role's model, with fallbacks behind it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, override
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from loguru import logger

from rag_system.llm.chat.errors import (
    FALLBACK_ERRORS,
    ChatModelConfigError,
    MissingApiKeyError,
    is_fallback_error,
    short_error,
)
from rag_system.llm.chat.providers import build_chat_model
from rag_system.llm.chat.specs import ChatRole, ModelSpec, chain_specs
from rag_system.settings import Settings, get_settings

type ChatModel = BaseChatModel | RunnableWithFallbacks[LanguageModelInput, AIMessage]
"""What ``create_chat_model`` returns. Both kinds support ``invoke``, ``ainvoke``,
``stream`` and ``bind_tools``; on a chain, ``bind_tools`` binds every model in it."""


def with_fallbacks(primary: BaseChatModel, fallbacks: Sequence[BaseChatModel]) -> ChatModel:
    """``primary``, then each fallback in turn, for the errors in ``FALLBACK_ERRORS``.

    Without fallbacks, ``primary`` itself comes back.
    """
    if not fallbacks:
        return primary
    return primary.with_fallbacks(list(fallbacks), exceptions_to_handle=FALLBACK_ERRORS)


class _FailureLogger(BaseCallbackHandler):
    """Logs each failed call, so a primary that keeps failing doesn't go unnoticed."""

    run_inline = True

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    @override
    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        action = "trying the next model" if is_fallback_error(error) else "not retried"
        logger.warning("Chat model {} failed ({}); {}", self.spec, short_error(error), action)


@dataclass(frozen=True)
class SkippedModel:
    """A model in the chain that can't be used, and why."""

    spec: ModelSpec
    reason: str


@dataclass
class ChatModelChain:
    """A role's usable models in fallback order, and the ones that were skipped."""

    role: ChatRole
    specs: list[ModelSpec]
    links: list[tuple[ModelSpec, BaseChatModel]] = field(default_factory=list)
    skipped: list[SkippedModel] = field(default_factory=list)

    @property
    def model(self) -> ChatModel:
        """The first usable model, with the others as fallbacks."""
        if not self.links:
            raise ChatModelConfigError(self.no_model_message())
        models = [model for _, model in self.links]
        return with_fallbacks(models[0], models[1:])

    def no_model_message(self) -> str:
        """Why no model of the chain can be used, and what to set."""
        reasons = "; ".join(f"{s.spec} has {s.reason}" for s in self.skipped)
        return (
            f"No chat model can be used for the {self.role} role: {reasons}. Set a key in .env, "
            "or pick a model that needs none, such as RAG__LLM__AGENT_MODEL=fake:demo or "
            "ollama:llama3.2."
        )


def build_chain(settings: Settings, role: ChatRole, *, log_errors: bool = True) -> ChatModelChain:
    """Build every model of the role's chain. Models without a key are skipped.

    ``log_errors`` adds a warning log line for each failed call.
    """
    chain = ChatModelChain(role=role, specs=chain_specs(settings.llm, role))
    for spec in chain.specs:
        try:
            model = build_chat_model(spec, settings.llm)
        except MissingApiKeyError as exc:
            chain.skipped.append(SkippedModel(spec, str(exc)))
            continue
        if log_errors:
            model.callbacks = [_FailureLogger(spec)]
        chain.links.append((spec, model))
    return chain


def create_chat_model(settings: Settings | None = None, role: ChatRole = "agent") -> ChatModel:
    """The chat model for ``role``, with the configured fallbacks behind it.

    Raises ``ChatModelConfigError`` when no model in the chain can be used.

    Example::

        model = create_chat_model(get_settings(), "agent")
        reply = model.bind_tools(tools).invoke(messages)
    """
    chain = build_chain(settings or get_settings(), role)
    for skipped in chain.skipped:
        logger.warning(
            "Chat model {} skipped for the {} role: {}", skipped.spec, role, skipped.reason
        )
    return chain.model
