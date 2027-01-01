"""A scripted chat model for tests. It never touches the network.

Give it a script: the replies it returns, in order. A reply is a string, an ``AIMessage``
(for example one with tool calls), or an exception to raise::

    from rag_system.llm.chat import FakeChatModel, tool_calls

    model = FakeChatModel(
        script=[
            tool_calls(("search_documents", {"query": "solar cost"})),  # 1st call
            "Solar costs fell by 90% [1].",  # 2nd call, after the tool result
        ]
    )
    agent = model.bind_tools([search_documents])  # like a real model
    first = agent.invoke(question)  # AIMessage with one tool call
    ...
    model.calls[1].messages  # what the agent sent on the 2nd call (check the prompt)
    model.calls[1].tool_names  # ["search_documents"]

Rules that catch broken tests:

- A call after the last reply raises ``FakeScriptError``. Without a script, the model
  always answers ``"Fake reply from <model_name>."``, which is what the ``fake`` provider
  in the settings does.
- A scripted tool call to a tool that wasn't bound with ``bind_tools()`` raises
  ``FakeScriptError``, because a real model can only call the tools it was given.
- A scripted exception, such as ``ModelRateLimitError("429")``, is raised, so fallback and
  error handling can be tested.

Replies carry ``usage_metadata`` (words counted as tokens, unless the scripted message has
its own) and ``response_metadata["model_name"]``. ``with_structured_output(Schema)`` works
through a scripted tool call named after the schema.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, override
from uuid import uuid4

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.base import LangSmithParams
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolCall
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr, field_validator

# Runtime imports, not TYPE_CHECKING ones: RunnableWithFallbacks reads the return type of
# bind_tools() with typing.get_type_hints(), so Runnable and LanguageModelInput must exist.
__all__ = ["FakeCall", "FakeChatModel", "FakeScriptError", "tool_calls"]

ToolLike = dict[str, Any] | type | Callable[..., Any] | BaseTool


class FakeScriptError(AssertionError):
    """The test's script doesn't fit how the model was called."""


@dataclass(frozen=True)
class FakeCall:
    """One call to the fake model: what it was sent, and which tools were bound."""

    messages: list[BaseMessage]
    tool_names: list[str] = field(default_factory=list)


def tool_calls(*calls: tuple[str, dict[str, Any]], content: str = "") -> AIMessage:
    """A reply that calls tools: ``tool_calls(("search_documents", {"query": "x"}))``.

    Each call gets its own ID, which the tool's ``ToolMessage`` must repeat.
    """
    return AIMessage(
        content=content,
        tool_calls=[
            ToolCall(name=name, args=args, id=f"call_{uuid4().hex[:12]}", type="tool_call")
            for name, args in calls
        ],
    )


def _words(message: BaseMessage) -> int:
    count = len(message.text.split())
    if isinstance(message, AIMessage):
        count += sum(len(str(call["args"]).split()) for call in message.tool_calls)
    return count


def _tool_names(tools: Any) -> list[str]:
    names = []
    for tool in tools or []:
        function = tool.get("function", {}) if isinstance(tool, dict) else {}
        names.append(str(function.get("name") or tool.get("name", "")))
    return names


class FakeChatModel(BaseChatModel):
    """A chat model that replies from a script. See the module docstring."""

    script: list[Any] | None = Field(default=None, exclude=True)
    """Replies in order: strings, ``AIMessage`` objects or exceptions. None: default reply."""

    model_name: str = "fake"
    """Shown in metadata, logs and ``rag llm ping``."""

    _queue: deque[Any] = PrivateAttr(default_factory=deque)
    _calls: list[FakeCall] = PrivateAttr(default_factory=list)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @field_validator("script")
    @classmethod
    def _check_script(cls, script: list[Any] | None) -> list[Any] | None:
        wrong = [
            type(item).__name__
            for item in script or []
            if not isinstance(item, str | AIMessage | BaseException)
        ]
        if wrong:
            # A ValueError, so pydantic reports it as a validation error.
            raise ValueError(f"script items must be str, AIMessage or an exception, not {wrong}")
        return script

    @override
    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._queue = deque(self.script or [])

    @property
    def calls(self) -> list[FakeCall]:
        """Every call so far, oldest first."""
        with self._lock:
            return list(self._calls)

    @property
    @override
    def _llm_type(self) -> str:
        return "fake-scripted-chat-model"

    @property
    @override
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @override
    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "fake"
        params["ls_model_name"] = self.model_name
        return params

    @override
    def bind_tools(
        self,
        tools: Sequence[ToolLike],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tools the way real models do: as OpenAI-format tool schemas."""
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs)

    def _next(self, messages: list[BaseMessage], tool_names: list[str]) -> Any:
        with self._lock:
            self._calls.append(FakeCall(messages=list(messages), tool_names=tool_names))
            if self.script is None:
                return f"Fake reply from {self.model_name}."
            if not self._queue:
                raise FakeScriptError(
                    f"{self.model_name}: the script has no reply left for call "
                    f"{len(self._calls)} (it had {len(self.script)})"
                )
            return self._queue.popleft()

    def _check_tool_calls(self, message: AIMessage, tool_names: list[str]) -> None:
        for call in message.tool_calls:
            if not tool_names:
                raise FakeScriptError(
                    f"the script calls the tool {call['name']!r}, but no tools are bound; "
                    "call bind_tools() first"
                )
            if call["name"] not in tool_names:
                raise FakeScriptError(
                    f"the script calls the tool {call['name']!r}, but the bound tools are "
                    f"{tool_names}"
                )

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_names = _tool_names(kwargs.get("tools"))
        item = self._next(messages, tool_names)
        if isinstance(item, BaseException):
            raise item
        message = AIMessage(content=item) if isinstance(item, str) else item.model_copy(deep=True)
        self._check_tool_calls(message, tool_names)
        if message.usage_metadata is None:
            input_tokens = sum(_words(m) for m in messages)
            output_tokens = _words(message)
            message.usage_metadata = UsageMetadata(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            )
        message.response_metadata = {
            **message.response_metadata,
            "model_name": self.model_name,
            "model_provider": "fake",
        }
        return ChatResult(generations=[ChatGeneration(message=message)])
