"""SQL MCP server: three read-only tools over a SQLite database. The logic is in
``rag_system/tools/sql.py``.

Create the demo database first with ``rag db seed-demo``. Then run the server with
``rag serve mcp sql`` (stdio, for desktop clients) or
``rag serve mcp sql --transport http --port 9011`` (Streamable HTTP at ``/mcp``).
Setup for MCP clients is in ``docs/mcp-sql.md``.
"""

# No `from __future__ import annotations` in this module: run_select's row limit comes
# from the settings, so its annotations must be real objects when MCPServer reads them.

from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from rag_system.settings import Settings, get_settings
from rag_system.tools.sql import (
    DEFAULT_LIMIT,
    MAX_SQL_CHARS,
    MAX_TABLE_NAME_CHARS,
    SAMPLE_ROWS,
    QueryResult,
    SQLTool,
    SQLToolError,
    TableDescription,
    TableList,
)

SERVER_NAME = "sql"

LIST_TABLES_DESCRIPTION = (
    "List the tables and views in the SQL database, sorted by name. Call this first to "
    "see which structured data exists, then describe_table for the columns."
)
DESCRIBE_TABLE_DESCRIPTION = (
    "Describe one table or view: its columns (name, declared type, primary key, not null, "
    "default), its foreign keys (use them to write JOINs) and "
    f"{SAMPLE_ROWS} sample rows. Call it before querying a table you haven't seen."
)


def _instructions(settings: Settings) -> str:
    section = settings.sql_tool
    return (
        "Read-only SQL access to a SQLite database of structured data. Call list_tables "
        "first, then describe_table for the tables you need, then run_select with one "
        f"SELECT statement. Nothing can change the data. Each call stops after "
        f"{section.timeout_seconds:g} s and returns at most {section.max_rows} rows."
    )


def _run_select_description(settings: Settings) -> str:
    section = settings.sql_tool
    return (
        "Run one read-only SQL query on the SQLite database and return the columns and "
        "rows. Send exactly one SELECT statement in SQLite syntax; WITH (CTEs), JOIN, "
        "GROUP BY, ORDER BY, UNION and subqueries are fine. INSERT, UPDATE, DELETE, DROP, "
        "CREATE, ATTACH, PRAGMA and several statements are rejected. A query stops after "
        f"{section.timeout_seconds:g} s. At most `limit` rows come back, and `truncated` is "
        "true when more rows matched, so filter or aggregate (COUNT, SUM, AVG, GROUP BY) "
        f"instead of reading whole tables. Text longer than {section.max_cell_chars} "
        "characters is cut."
    )


def _annotations(title: str) -> ToolAnnotations:
    return ToolAnnotations(
        title=title,
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )


def build_server(settings: Settings | None = None) -> MCPServer:
    """The SQL server, ready for ``run()`` or for an in-memory ``mcp.Client``.

    Building it doesn't open the database; each tool call does, read-only.
    """
    settings = settings or get_settings()
    tool = SQLTool(settings.sql_tool)
    cap = settings.sql_tool.max_rows
    default_limit = min(DEFAULT_LIMIT, cap)
    server = MCPServer(SERVER_NAME, instructions=_instructions(settings))

    @server.tool(
        name="list_tables",
        title="List tables",
        description=LIST_TABLES_DESCRIPTION,
        annotations=_annotations("List tables"),
        structured_output=True,
    )
    def list_tables() -> TableList:
        try:
            return tool.list_tables()
        except SQLToolError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="describe_table",
        title="Describe a table",
        description=DESCRIBE_TABLE_DESCRIPTION,
        annotations=_annotations("Describe a table"),
        structured_output=True,
    )
    def describe_table(
        table: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_TABLE_NAME_CHARS,
                description="A table or view name from list_tables, e.g. 'models'.",
            ),
        ],
    ) -> TableDescription:
        try:
            return tool.describe_table(table)
        except SQLToolError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="run_select",
        title="Run a SELECT query",
        description=_run_select_description(settings),
        annotations=_annotations("Run a SELECT query"),
        structured_output=True,
    )
    def run_select(
        sql: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_SQL_CHARS,
                description="One SELECT statement in SQLite syntax, e.g. "
                "'SELECT name, f1 FROM models ORDER BY f1 DESC'.",
            ),
        ],
        limit: Annotated[
            int, Field(ge=1, le=cap, description="Most rows to return.")
        ] = default_limit,
    ) -> QueryResult:
        try:
            return tool.run_select(sql, limit)
        except SQLToolError as exc:
            # An expected failure: the model reads this message and can fix its query.
            raise ToolError(str(exc)) from exc

    return server


def run(
    transport: Literal["stdio", "http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Serve over stdio, or over Streamable HTTP at ``http://<host>:<port>/mcp``."""
    if transport == "stdio":
        build_server().run("stdio")
    elif transport == "http":
        build_server().run("streamable-http", host=host, port=port)
    else:
        raise ValueError(f"unknown transport {transport!r}; use stdio or http")
