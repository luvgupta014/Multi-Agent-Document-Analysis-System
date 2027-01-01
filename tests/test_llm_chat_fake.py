"""The scripted fake chat model that Task 14's agent tests use.

It must behave like a real LangChain chat model: `bind_tools()`, tool calls in the reply,
usage metadata, sync and async calls. It must also fail loudly when a test's script is
wrong, so a broken test can't pass by accident.
"""

from __future__ import annotations

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from rag_system.llm.chat import FakeChatModel, FakeScriptError, tool_calls


@tool
def search_documents(query: str) -> str:
    """Search the uploaded documents."""
    return f"results for {query}"


@tool
def query_database(sql: str) -> str:
    """Run a read-only SQL query."""
    return "rows"


def test_replies_follow_the_script_in_order() -> None:
    model = FakeChatModel(script=["first", "second"])

    assert model.invoke("a").content == "first"
    assert model.invoke("b").content == "second"


def test_running_past_the_script_is_an_error() -> None:
    model = FakeChatModel(script=["only one"])
    model.invoke("a")

    with pytest.raises(FakeScriptError, match="script has no reply left"):
        model.invoke("b")


def test_without_a_script_it_always_gives_the_default_reply() -> None:
    model = FakeChatModel(model_name="demo")

    assert model.invoke("a").content == "Fake reply from demo."
    assert model.invoke("b").content == "Fake reply from demo."


def test_scripted_tool_calls_come_back_as_tool_calls() -> None:
    model = FakeChatModel(
        script=[
            tool_calls(("search_documents", {"query": "solar cost"})),
            "Solar costs fell [1].",
        ]
    )
    agent = model.bind_tools([search_documents, query_database])

    first = agent.invoke([HumanMessage("How cheap is solar?")])
    assert isinstance(first, AIMessage)
    assert [(c["name"], c["args"]) for c in first.tool_calls] == [
        ("search_documents", {"query": "solar cost"})
    ]

    call_id = first.tool_calls[0]["id"]
    assert call_id
    second = agent.invoke(
        [
            HumanMessage("How cheap is solar?"),
            first,
            ToolMessage("Solar fell 90%.", tool_call_id=call_id),
        ]
    )
    assert second.content == "Solar costs fell [1]."
    assert second.tool_calls == []


def test_several_tool_calls_in_one_reply_get_distinct_ids() -> None:
    message = tool_calls(
        ("search_documents", {"query": "f1"}),
        ("query_database", {"sql": "SELECT 1"}),
    )

    ids = [call["id"] for call in message.tool_calls]
    assert len(set(ids)) == 2
    assert all(ids)


def test_calling_a_tool_that_is_not_bound_is_an_error() -> None:
    model = FakeChatModel(script=[tool_calls(("web_search", {"query": "x"}))])
    agent = model.bind_tools([search_documents])

    with pytest.raises(FakeScriptError, match="web_search"):
        agent.invoke("q")


def test_calling_a_tool_without_bind_tools_is_an_error() -> None:
    model = FakeChatModel(script=[tool_calls(("search_documents", {"query": "x"}))])

    with pytest.raises(FakeScriptError, match="bind_tools"):
        model.invoke("q")


def test_every_call_is_recorded_with_its_messages_and_tools() -> None:
    model = FakeChatModel(script=["one", "two"])
    model.invoke([SystemMessage("rules"), HumanMessage("hi")])
    model.bind_tools([search_documents, query_database]).invoke("next")

    assert len(model.calls) == 2
    assert [m.content for m in model.calls[0].messages] == ["rules", "hi"]
    assert model.calls[0].tool_names == []
    assert model.calls[1].tool_names == ["search_documents", "query_database"]
    assert model.calls[1].messages[-1].content == "next"


def test_a_scripted_exception_is_raised() -> None:
    model = FakeChatModel(script=[ModelRateLimitError("429 quota"), "after the error"])

    with pytest.raises(ModelRateLimitError, match="429"):
        model.invoke("a")
    assert model.invoke("b").content == "after the error"


def test_replies_carry_usage_and_model_metadata() -> None:
    model = FakeChatModel(script=["three word reply"], model_name="scripted")

    reply = model.invoke("four words in here")

    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 4
    assert reply.usage_metadata["output_tokens"] == 3
    assert reply.usage_metadata["total_tokens"] == 7
    assert reply.response_metadata["model_name"] == "scripted"
    assert reply.response_metadata["model_provider"] == "fake"


def test_scripted_usage_is_kept() -> None:
    scripted = AIMessage(
        "hi", usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}
    )
    reply = FakeChatModel(script=[scripted]).invoke("x")

    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 100


def test_the_script_item_is_not_shared_between_replies() -> None:
    scripted = AIMessage("hi")
    model = FakeChatModel(script=[scripted, scripted])

    first = model.invoke("x")
    second = model.invoke("y")

    assert first is not scripted
    assert first is not second
    assert scripted.usage_metadata is None


async def test_async_calls_use_the_same_script() -> None:
    model = FakeChatModel(script=[tool_calls(("search_documents", {"query": "q"})), "done"])
    agent = model.bind_tools([search_documents])

    first = await agent.ainvoke("q")
    second = await agent.ainvoke("q")

    assert isinstance(first, AIMessage)
    assert first.tool_calls[0]["name"] == "search_documents"
    assert second.content == "done"


def test_structured_output_works_through_a_scripted_tool_call() -> None:
    class Verdict(BaseModel):
        """Whether the question is allowed."""

        allowed: bool

    model = FakeChatModel(script=[tool_calls(("Verdict", {"allowed": True}))])

    result = model.with_structured_output(Verdict).invoke("Is this fine?")

    assert result == Verdict(allowed=True)
