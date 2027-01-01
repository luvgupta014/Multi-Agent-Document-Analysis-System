"""The SQL MCP server (`rag_system/mcp_servers/sql.py`), through the v2 in-memory client.

Each test seeds its own demo database in a temporary folder.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.types import TextContent

from rag_system.cli import serve_cmd
from rag_system.mcp_servers import sql as sql_server
from rag_system.settings import Settings
from rag_system.settings.sql_tool import SQLToolSettings
from rag_system.tools import sql
from rag_system.tools.sql import MAX_SQL_CHARS, seed_demo_database

TOOLS = ["list_tables", "describe_table", "run_select"]
JOIN = (
    "SELECT m.name, e.run_name FROM experiments e JOIN models m ON m.id = e.model_id ORDER BY e.id"
)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return seed_demo_database(tmp_path / "demo.db").path


def settings(path: Path, **fields: Any) -> Settings:
    return Settings(sql_tool=SQLToolSettings(db_path=path, **fields))


def text_of(result: Any) -> str:
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def test_lists_three_read_only_tools(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        tools = (await client.list_tools()).tools
    assert [tool.name for tool in tools] == TOOLS
    for tool in tools:
        assert tool.description, tool.name
        assert tool.output_schema is not None, tool.name
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.annotations.idempotent_hint is True
        assert tool.annotations.open_world_hint is False


async def test_run_select_schema_states_the_limits(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db, max_rows=80))) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    schema = tools["run_select"].input_schema
    assert schema["required"] == ["sql"]
    assert schema["properties"]["sql"]["maxLength"] == MAX_SQL_CHARS
    assert "SELECT" in schema["properties"]["sql"]["description"]
    limit = schema["properties"]["limit"]
    assert (limit["minimum"], limit["maximum"], limit["default"]) == (1, 80, 50)
    assert tools["describe_table"].input_schema["required"] == ["table"]


async def test_a_cap_below_fifty_lowers_the_default(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db, max_rows=10))) as client:
        tool = next(t for t in (await client.list_tools()).tools if t.name == "run_select")
        result = await client.call_tool("run_select", {"sql": "SELECT 1"})
    limit = tool.input_schema["properties"]["limit"]
    assert (limit["default"], limit["maximum"]) == (10, 10)
    assert result.is_error is False


async def test_descriptions_tell_the_model_the_rules(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db, timeout_seconds=1.5))) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        instructions = client.instructions
    run_select = tools["run_select"].description or ""
    assert "one SELECT" in run_select
    assert "1.5 s" in run_select
    assert "truncated" in run_select
    assert "foreign keys" in (tools["describe_table"].description or "")
    assert instructions is not None
    assert "list_tables" in instructions
    assert "read-only" in instructions.lower()


async def test_list_tables(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool("list_tables", {})
    assert result.is_error is False
    assert result.structured_content == {
        "tables": [{"name": "experiments", "type": "table"}, {"name": "models", "type": "table"}]
    }


async def test_describe_table(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool("describe_table", {"table": "experiments"})
    assert result.is_error is False
    content = result.structured_content
    assert content is not None
    assert content["table"] == "experiments"
    assert content["columns"][0] == {
        "name": "id",
        "type": "INTEGER",
        "not_null": False,
        "primary_key": True,
        "default": None,
    }
    assert content["foreign_keys"] == [
        {"column": "model_id", "references_table": "models", "references_column": "id"}
    ]
    assert len(content["sample_rows"]) == 3


async def test_a_join_succeeds(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool("run_select", {"sql": JOIN})
    assert result.is_error is False
    assert result.structured_content == {
        "columns": ["name", "run_name"],
        "rows": [
            ["churn_v3", "baseline"],
            ["churn_v3", "tuned_lr"],
            ["revenue_forecast", "v1_run"],
        ],
        "row_count": 3,
        "truncated": False,
    }
    assert "revenue_forecast" in text_of(result)


async def test_the_limit_argument(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool("run_select", {"sql": "SELECT * FROM models", "limit": 2})
    assert result.structured_content is not None
    assert result.structured_content["row_count"] == 2
    assert result.structured_content["truncated"] is True


@pytest.mark.parametrize(
    ("sql_text", "message"),
    [
        ("DROP TABLE models", "only SELECT queries are allowed (got DROP)"),
        ("UPDATE models SET name = 'x'", "only SELECT"),
        ("ATTACH DATABASE 'x.db' AS x", "only SELECT"),
        ("PRAGMA query_only = 0", "only SELECT"),
        ("SELECT 1; DROP TABLE models", "one statement"),
        ("SELECT load_extension('evil')", "load_extension() is not allowed"),
    ],
)
async def test_attacks_are_tool_errors_and_change_nothing(
    db: Path, sql_text: str, message: str
) -> None:
    before = fingerprint(db)
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool("run_select", {"sql": sql_text})
        after = await client.call_tool("run_select", {"sql": "SELECT count(*) AS n FROM models"})
    assert result.is_error is True
    assert message in text_of(result)
    assert "Traceback" not in text_of(result)
    assert fingerprint(db) == before
    assert after.structured_content is not None
    assert after.structured_content["rows"] == [[3]]


async def test_a_runaway_query_is_a_tool_error(db: Path) -> None:
    runaway = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT max(n) FROM r"
    async with Client(sql_server.build_server(settings(db, timeout_seconds=0.2))) as client:
        result = await client.call_tool("run_select", {"sql": runaway})
    assert result.is_error is True
    assert "longer than 0.2 s" in text_of(result)


async def test_an_unknown_table_is_a_tool_error(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool("describe_table", {"table": "modelz"})
    assert result.is_error is True
    assert "tables: experiments, models" in text_of(result)


async def test_a_missing_database_is_a_tool_error(tmp_path: Path) -> None:
    missing = tmp_path / "data" / "sample.db"
    async with Client(sql_server.build_server(settings(missing))) as client:
        results = [
            await client.call_tool("list_tables", {}),
            await client.call_tool("describe_table", {"table": "models"}),
            await client.call_tool("run_select", {"sql": "SELECT 1"}),
        ]
    for result in results:
        assert result.is_error is True
        assert "run `rag db seed-demo`" in text_of(result)
    assert not missing.exists()
    assert not missing.parent.exists()


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("run_select", {}),
        ("run_select", {"sql": "SELECT 1", "limit": 0}),
        ("run_select", {"sql": "SELECT 1", "limit": 101}),
        ("run_select", {"sql": "x" * (MAX_SQL_CHARS + 1)}),
        ("describe_table", {}),
    ],
)
async def test_arguments_outside_the_schema_are_tool_errors(
    db: Path, tool: str, arguments: dict[str, Any]
) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool(tool, arguments)
    assert result.is_error is True


async def test_an_unexpected_crash_reveals_nothing(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(self: sql.SQLTool) -> sql.TableList:
        raise RuntimeError("internal detail C:\\secret\\path")

    monkeypatch.setattr(sql.SQLTool, "list_tables", crash)
    async with Client(sql_server.build_server(settings(db))) as client:
        result = await client.call_tool("list_tables", {})
    assert result.is_error is True
    assert "internal detail" not in text_of(result)


async def test_build_server_reads_settings_by_default(
    monkeypatch: pytest.MonkeyPatch, db: Path
) -> None:
    monkeypatch.setenv("RAG__SQL_TOOL__DB_PATH", str(db))
    monkeypatch.setenv("RAG__SQL_TOOL__MAX_ROWS", "7")
    async with Client(sql_server.build_server()) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        result = await client.call_tool("list_tables", {})
    assert tools["run_select"].input_schema["properties"]["limit"]["maximum"] == 7
    assert result.is_error is False


def test_building_the_server_does_not_touch_the_database(tmp_path: Path) -> None:
    missing = tmp_path / "sample.db"
    sql_server.build_server(settings(missing))
    assert not missing.exists()


async def test_server_identifies_itself(db: Path) -> None:
    async with Client(sql_server.build_server(settings(db))) as client:
        assert client.server_info is not None
        assert client.server_info.name == "sql"


@pytest.fixture
def run_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_run(self: MCPServer, transport: str = "stdio", **kwargs: Any) -> None:
        calls.append((transport, kwargs))

    monkeypatch.setattr(MCPServer, "run", fake_run)
    return calls


def test_run_stdio(run_calls: list[tuple[str, dict[str, Any]]]) -> None:
    sql_server.run()
    assert run_calls == [("stdio", {})]


def test_run_http(run_calls: list[tuple[str, dict[str, Any]]]) -> None:
    sql_server.run(transport="http", host="127.0.0.1", port=9011)
    assert run_calls == [("streamable-http", {"host": "127.0.0.1", "port": 9011})]


def test_run_rejects_other_transports(run_calls: list[tuple[str, dict[str, Any]]]) -> None:
    with pytest.raises(ValueError, match="transport"):
        sql_server.run(transport="sse")  # type: ignore[arg-type]
    assert run_calls == []


def test_rag_serve_mcp_knows_the_sql_server() -> None:
    assert "sql" in serve_cmd.available_mcp_servers()
