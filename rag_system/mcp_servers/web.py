"""Web search MCP server: one tool, ``web_search``. The logic is in ``rag_system/tools/web.py``.

Run it with ``rag serve mcp web`` (stdio, for desktop clients) or
``rag serve mcp web --transport http --port 9012`` (Streamable HTTP at ``/mcp``).
Setup for MCP clients is in ``docs/mcp-web.md``.
"""

# No `from __future__ import annotations` in this module: the tool's argument limits come
# from the settings, so its annotations must be real objects when MCPServer reads them.

from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from rag_system.settings import Settings, get_settings
from rag_system.tools.web import (
    DEFAULT_RESULTS,
    MAX_QUERY_CHARS,
    WebSearch,
    WebSearchError,
    WebSearchResponse,
)

SERVER_NAME = "web-search"

INSTRUCTIONS = (
    "Searches the public web. Use web_search for current events, recent releases, and "
    "facts that change or are newer than the user's documents. Cite the url of every "
    "result you use."
)

TOOL_DESCRIPTION = (
    "Search the public web for current information: news, recent software releases, "
    "prices, events, and facts newer than the indexed documents. Write the query as a "
    "few key words, like a search engine query. Returns up to max_results results, best "
    "first, each with title, url, snippet (a short extract of the page) and published "
    "(ISO 8601 date, or null when unknown). Snippets can be outdated or wrong; prefer "
    "recent, reputable sources and cite their url."
)


def build_server(settings: Settings | None = None) -> MCPServer:
    """The web search server, ready for ``run()`` or for an in-memory ``mcp.Client``."""
    section = (settings or get_settings()).web_search
    search = WebSearch(section)
    cap = section.max_results
    default_results = min(DEFAULT_RESULTS, cap)

    server = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.tool(
        name="web_search",
        title="Web search",
        description=TOOL_DESCRIPTION,
        annotations=ToolAnnotations(
            title="Web search",
            read_only_hint=True,
            destructive_hint=False,
            open_world_hint=True,
        ),
        structured_output=True,
    )
    def web_search(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_QUERY_CHARS,
                description="What to search for, as a few key words, "
                "e.g. 'LangGraph latest release'.",
            ),
        ],
        max_results: Annotated[
            int, Field(ge=1, le=cap, description="How many results to return, best first.")
        ] = default_results,
    ) -> WebSearchResponse:
        try:
            return search.search(query, max_results)
        except WebSearchError as exc:
            # An expected failure: the model reads this message and can retry or rephrase.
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
