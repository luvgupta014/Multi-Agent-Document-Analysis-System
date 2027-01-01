# Web search MCP server

An MCP server with one tool, `web_search`, for questions that need current information from the public web: news, recent releases, prices, and facts newer than the indexed documents.

- **Logic:** [`rag_system/tools/web.py`](../rag_system/tools/web.py) (plain Python, no MCP code)
- **Server:** [`rag_system/mcp_servers/web.py`](../rag_system/mcp_servers/web.py)
- **Settings:** [`rag_system/settings/web_search.py`](../rag_system/settings/web_search.py), the `[web_search]` block of [`.env.example`](../.env.example)

## Run it

```powershell
# stdio, for desktop clients that start the server themselves
uv run rag serve mcp web

# Streamable HTTP at http://127.0.0.1:9012/mcp
uv run rag serve mcp web --transport http --port 9012
```

With stdio, stdout carries the protocol and all logs go to stderr.

## Where results come from

| Situation | Provider |
|---|---|
| `TAVILY_API_KEY` set | [Tavily](https://docs.tavily.com/documentation/api-reference/endpoint/search) REST API, basic search (1 credit per search; the free plan has 1,000 credits a month) |
| No key | [ddgs](https://pypi.org/project/ddgs/), a metasearch library that needs no key |
| Tavily answers 429 (rate limit), 432 (plan limit) or 433 (pay-as-you-go limit) | ddgs, for that search; a warning is logged |
| Tavily answers 401 (bad key) | Tool error asking to fix `TAVILY_API_KEY`. No fallback, so a broken key doesn't go unnoticed |
| Tavily answers 400 or 422 | Tool error with Tavily's reason |
| Tavily answers anything else, times out or can't be reached | Tool error saying to try again later |

The response says which provider answered (`"provider": "tavily"` or `"ddgs"`).

## The tool

`web_search(query, max_results=5)`

- `query`: a few key words, 1 to 400 characters.
- `max_results`: 1 to the `max_results` setting (10 by default).

Every result has the same four fields:

```json
{
  "provider": "ddgs",
  "results": [
    {
      "title": "langgraph · PyPI",
      "url": "https://pypi.org/project/langgraph/",
      "snippet": "Release files for langgraph ...",
      "published": null
    }
  ]
}
```

- `snippet` is at most 500 characters, with whitespace collapsed.
- `published` is an ISO 8601 date or date-time, or `null` when the source gives none. Tavily sends dates for many pages; ddgs text search never does.
- Results without an `http` or `https` URL are dropped.

## Cache

Responses stay in memory for `cache_ttl_seconds` (3600 by default), keyed by the query (case and spacing ignored) and the result limit. The cache keeps at most `cache_max_entries` searches (256) and drops the least recently used first. Errors are never cached. The cache lives in the server process, so a restart empties it.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `TAVILY_API_KEY` (or `RAG__WEB_SEARCH__TAVILY_API_KEY`) | unset | Tavily key; unset means ddgs |
| `RAG__WEB_SEARCH__TIMEOUT_SECONDS` | 10 | Time limit for one search (1-60) |
| `RAG__WEB_SEARCH__MAX_RESULTS` | 10 | Most results one search may return (1-20) |
| `RAG__WEB_SEARCH__CACHE_TTL_SECONDS` | 3600 | Cache lifetime; 0 turns the cache off |
| `RAG__WEB_SEARCH__CACHE_MAX_ENTRIES` | 256 | Most searches kept in the cache |

Put them in `.env` in the repo folder. `uv run rag config show` prints the values in use, with the key masked.

## Tool errors

Expected failures come back as MCP tool errors (`is_error: true`) with a short message the model can act on, for example:

- `query is empty; pass the words to search for`
- `query is longer than 400 characters; shorten it to the key words`
- `web search timed out after 10 s; try again or use fewer words`
- `Tavily rejected the API key (HTTP 401); fix TAVILY_API_KEY, or unset it to search with ddgs`

Unexpected crashes return only `Error executing tool web_search`; the details stay in the server log. The API key never appears in messages or logs.

## Connect a client

### Python

Start the HTTP server (above), then:

```python
import asyncio

from mcp import Client


async def main() -> None:
    async with Client("http://127.0.0.1:9012/mcp") as client:
        result = await client.call_tool("web_search", {"query": "latest LangGraph release"})
        print(result.structured_content)


asyncio.run(main())
```

For stdio, pass `StdioServerParameters(command="uv", args=["run", "rag", "serve", "mcp", "web"])` instead of the URL.

### MCP Inspector

The Inspector needs Node.js.

```powershell
npx @modelcontextprotocol/inspector uv --directory C:\path\to\Multi-Agent-Document-Analysis-System run rag serve mcp web
```

Or start the HTTP server, open the Inspector with `npx @modelcontextprotocol/inspector`, choose "Streamable HTTP" and enter `http://127.0.0.1:9012/mcp`.

### Claude Desktop

Add the server to `claude_desktop_config.json` (Settings, Developer, Edit Config) and restart Claude Desktop:

```json
{
  "mcpServers": {
    "rag-web-search": {
      "command": "uv",
      "args": [
        "--directory",
        "C:\\path\\to\\Multi-Agent-Document-Analysis-System",
        "run",
        "rag",
        "serve",
        "mcp",
        "web"
      ]
    }
  }
}
```

`--directory` makes uv run in the repo folder, so the server reads `.env` from there.

## Tests

```powershell
uv run pytest tests/test_web_settings.py tests/test_web_search.py tests/test_mcp_web.py
```

No test touches the network: respx stands in for Tavily and a fake class replaces ddgs. The server tests use the MCP SDK's in-memory `Client`.
