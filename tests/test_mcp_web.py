"""The web search MCP server (`rag_system/mcp_servers/web.py`), through the v2 in-memory client.

ddgs is replaced with a fake and Tavily with respx, so nothing leaves the machine.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from mcp import Client
from mcp.server import MCPServer
from mcp.types import TextContent
from pydantic import SecretStr

from rag_system.cli import serve_cmd
from rag_system.mcp_servers import web as web_server
from rag_system.settings import Settings
from rag_system.settings.web_search import WebSearchSettings
from rag_system.tools import web
from rag_system.tools.web import TAVILY_SEARCH_URL

DDGS_RESULTS = [
    {"title": "LangGraph releases", "href": "https://github.com/x/releases", "body": "Notes."},
    {"title": "LangGraph docs", "href": "https://docs.example/langgraph", "body": "Docs."},
]


class FakeDDGS:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] | Exception = DDGS_RESULTS
        self.calls: list[dict[str, Any]] = []

    def __call__(self, timeout: int | None = 5, **_: Any) -> FakeDDGS:
        return self

    def text(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append({"query": query, **kwargs})
        if isinstance(self.results, Exception):
            raise self.results
        return self.results


@pytest.fixture
def ddgs(monkeypatch: pytest.MonkeyPatch) -> FakeDDGS:
    fake = FakeDDGS()
    monkeypatch.setattr(web, "DDGS", fake)
    return fake


@pytest.fixture
def no_network() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        yield router


def settings(**fields: Any) -> Settings:
    return Settings(web_search=WebSearchSettings(**fields))


def text_of(result: Any) -> str:
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


async def test_lists_one_read_only_tool(ddgs: FakeDDGS) -> None:
    async with Client(web_server.build_server(settings())) as client:
        tools = (await client.list_tools()).tools

    assert [tool.name for tool in tools] == ["web_search"]
    tool = tools[0]
    assert tool.description is not None
    assert "current" in tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is True


async def test_input_schema_states_the_limits(ddgs: FakeDDGS) -> None:
    async with Client(web_server.build_server(settings(max_results=7))) as client:
        tool = (await client.list_tools()).tools[0]

    schema = tool.input_schema
    assert schema["required"] == ["query"]
    query = schema["properties"]["query"]
    assert query["type"] == "string"
    assert query["maxLength"] == web.MAX_QUERY_CHARS
    assert query["description"]
    max_results = schema["properties"]["max_results"]
    assert max_results["type"] == "integer"
    assert max_results["minimum"] == 1
    assert max_results["maximum"] == 7
    assert max_results["default"] == web.DEFAULT_RESULTS


async def test_output_schema_describes_each_result(ddgs: FakeDDGS) -> None:
    async with Client(web_server.build_server(settings())) as client:
        tool = (await client.list_tools()).tools[0]

    assert tool.output_schema is not None
    result_schema = tool.output_schema["$defs"]["WebResult"]
    assert set(result_schema["properties"]) == {"title", "url", "snippet", "published"}


async def test_call_returns_normalized_results(
    ddgs: FakeDDGS, no_network: respx.MockRouter
) -> None:
    async with Client(web_server.build_server(settings())) as client:
        result = await client.call_tool(
            "web_search", {"query": "latest LangGraph release", "max_results": 2}
        )

    assert result.is_error is False
    assert result.structured_content == {
        "provider": "ddgs",
        "results": [
            {
                "title": "LangGraph releases",
                "url": "https://github.com/x/releases",
                "snippet": "Notes.",
                "published": None,
            },
            {
                "title": "LangGraph docs",
                "url": "https://docs.example/langgraph",
                "snippet": "Docs.",
                "published": None,
            },
        ],
    }
    assert "https://github.com/x/releases" in text_of(result)
    assert ddgs.calls == [{"query": "latest LangGraph release", "max_results": 2}]


async def test_max_results_defaults_to_five(ddgs: FakeDDGS) -> None:
    async with Client(web_server.build_server(settings())) as client:
        await client.call_tool("web_search", {"query": "q"})

    assert ddgs.calls[0]["max_results"] == 5


async def test_tavily_is_used_through_the_server(
    ddgs: FakeDDGS, no_network: respx.MockRouter
) -> None:
    payload = {"results": [{"title": "T", "url": "https://t.example", "content": "c"}]}
    route = no_network.post(TAVILY_SEARCH_URL).mock(return_value=httpx.Response(200, json=payload))

    async with Client(
        web_server.build_server(settings(tavily_api_key=SecretStr("tvly-x")))
    ) as client:
        result = await client.call_tool("web_search", {"query": "q"})

    assert route.call_count == 1
    assert result.structured_content is not None
    assert result.structured_content["provider"] == "tavily"
    assert ddgs.calls == []


async def test_search_failure_is_a_tool_error_the_model_can_read(
    ddgs: FakeDDGS, no_network: respx.MockRouter
) -> None:
    no_network.post(TAVILY_SEARCH_URL).mock(
        return_value=httpx.Response(401, json={"detail": {"error": "Unauthorized"}})
    )

    async with Client(
        web_server.build_server(settings(tavily_api_key=SecretStr("tvly-secret-value")))
    ) as client:
        result = await client.call_tool("web_search", {"query": "q"})

    assert result.is_error is True
    message = text_of(result)
    assert "TAVILY_API_KEY" in message
    assert "tvly-secret-value" not in message
    assert "Traceback" not in message


async def test_blank_query_is_a_tool_error(ddgs: FakeDDGS) -> None:
    async with Client(web_server.build_server(settings())) as client:
        result = await client.call_tool("web_search", {"query": "   "})

    assert result.is_error is True
    assert "query is empty" in text_of(result)
    assert ddgs.calls == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "q", "max_results": 0},
        {"query": "q", "max_results": 4},
        {"query": "x" * 401},
        {"max_results": 2},
    ],
)
async def test_arguments_outside_the_schema_are_tool_errors(
    ddgs: FakeDDGS, arguments: dict[str, Any]
) -> None:
    async with Client(web_server.build_server(settings(max_results=3))) as client:
        result = await client.call_tool("web_search", arguments)

    assert result.is_error is True
    assert ddgs.calls == []


async def test_unexpected_crash_reveals_nothing(ddgs: FakeDDGS) -> None:
    ddgs.results = RuntimeError("internal detail /home/secret/path")

    async with Client(web_server.build_server(settings())) as client:
        result = await client.call_tool("web_search", {"query": "q"})

    assert result.is_error is True
    assert "internal detail" not in text_of(result)


async def test_build_server_reads_settings_by_default(
    monkeypatch: pytest.MonkeyPatch, ddgs: FakeDDGS
) -> None:
    monkeypatch.setenv("RAG__WEB_SEARCH__MAX_RESULTS", "3")

    async with Client(web_server.build_server()) as client:
        tool = (await client.list_tools()).tools[0]

    assert tool.input_schema["properties"]["max_results"]["maximum"] == 3


async def test_server_identifies_itself(ddgs: FakeDDGS) -> None:
    async with Client(web_server.build_server(settings())) as client:
        assert client.server_info is not None
        assert client.server_info.name == "web-search"
        assert client.instructions
        assert "web_search" in client.instructions


async def test_a_cap_below_five_lowers_the_default(ddgs: FakeDDGS) -> None:
    async with Client(web_server.build_server(settings(max_results=2))) as client:
        tool = (await client.list_tools()).tools[0]
        await client.call_tool("web_search", {"query": "q"})

    max_results = tool.input_schema["properties"]["max_results"]
    assert (max_results["default"], max_results["maximum"]) == (2, 2)
    assert ddgs.calls[0]["max_results"] == 2


@pytest.fixture
def run_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_run(self: MCPServer, transport: str = "stdio", **kwargs: Any) -> None:
        calls.append((transport, kwargs))

    monkeypatch.setattr(MCPServer, "run", fake_run)
    return calls


def test_run_stdio(run_calls: list[tuple[str, dict[str, Any]]]) -> None:
    web_server.run()
    assert run_calls == [("stdio", {})]


def test_run_http(run_calls: list[tuple[str, dict[str, Any]]]) -> None:
    web_server.run(transport="http", host="127.0.0.1", port=9012)
    assert run_calls == [("streamable-http", {"host": "127.0.0.1", "port": 9012})]


def test_run_rejects_other_transports(run_calls: list[tuple[str, dict[str, Any]]]) -> None:
    with pytest.raises(ValueError, match="transport"):
        web_server.run(transport="sse")  # type: ignore[arg-type]
    assert run_calls == []


def test_rag_serve_mcp_knows_the_web_server() -> None:
    assert "web" in serve_cmd.available_mcp_servers()
