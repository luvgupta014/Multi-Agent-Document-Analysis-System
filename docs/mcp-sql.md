# SQL MCP server

An MCP server with three read-only tools for questions about structured data in a SQLite database: `list_tables`, `describe_table` and `run_select`. A model can explore the tables and query them, but it can't change the data or keep the server busy.

- **Logic:** [`rag_system/tools/sql.py`](../rag_system/tools/sql.py) (plain Python, no MCP code)
- **Server:** [`rag_system/mcp_servers/sql.py`](../rag_system/mcp_servers/sql.py)
- **Settings:** [`rag_system/settings/sql_tool.py`](../rag_system/settings/sql_tool.py), the `[sql_tool]` block of [`.env.example`](../.env.example)

## Create the demo database

```powershell
uv run rag db seed-demo
# Created the demo database at data\sample.db: models (3 rows), experiments (3 rows).
```

The server never creates the database. If the file is missing, every tool returns an error that says to run `rag db seed-demo`.

`seed-demo` creates two tables, the same ones the legacy SQL specialist creates:

- `models`: `id`, `name`, `version`, `auc_roc`, `precision`, `recall`, `f1`, `created_at`
- `experiments`: `id`, `model_id` (points at `models.id`), `run_name`, `accuracy`, `loss`, `epochs`, `notes`

Running it again is safe. It restores the demo rows if someone changed them and keeps any other tables and rows. It runs in one transaction, so a failure leaves the file as it was, and it refuses to touch a file that isn't a SQLite database.

## Run it

```powershell
# stdio, for desktop clients that start the server themselves
uv run rag serve mcp sql

# Streamable HTTP at http://127.0.0.1:9011/mcp
uv run rag serve mcp sql --transport http --port 9011
```

With stdio, stdout carries the protocol and all logs go to stderr.

## The tools

All three are marked read-only, non-destructive, idempotent and closed-world in their MCP annotations.

| Tool | Arguments | Returns |
|---|---|---|
| `list_tables` | none | `{"tables": [{"name", "type"}]}`, sorted by name; `type` is `table` or `view`. SQLite's internal tables are left out. |
| `describe_table` | `table` | `{"table", "columns", "foreign_keys", "sample_rows"}`: each column's `name`, `type`, `not_null`, `primary_key` and `default`; each foreign key's `column`, `references_table` and `references_column`; 3 sample rows. |
| `run_select` | `sql`, `limit` (default 50) | `{"columns", "rows", "row_count", "truncated"}` |

A `run_select` result looks like this:

```json
{
  "columns": ["model", "run_name", "accuracy"],
  "rows": [["revenue_forecast", "v1_run", 0.88], ["churn_v3", "tuned_lr", 0.87]],
  "row_count": 2,
  "truncated": false
}
```

- Rows are lists in column order, so a column name that appears twice (for example after `SELECT *` with a join) keeps both values.
- `truncated` is true when more rows matched than `limit`.
- Text longer than `max_cell_chars` (500) is cut and ends with `…`. Binary values show as `<blob, N bytes>`.
- `describe_table` accepts names in any case, with or without quotes.

## Safety layers

A query has to pass every layer. Each one stops something the others might miss.

| Layer | Where | What it stops |
|---|---|---|
| 1. Parse check | `check_select()`, with [sqlglot](https://sqlglot.com/) in the SQLite dialect | Anything but exactly one `SELECT` statement. `WITH` (CTEs), `UNION`, joins and subqueries pass. `INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ALTER`, `ATTACH`, `PRAGMA`, `VACUUM`, `SELECT ... INTO` and several statements are rejected before SQLite sees them. |
| 2. Authorizer | `ReadOnlyAuthorizer`, installed with [`set_authorizer`](https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.set_authorizer) | SQLite asks it about every action while preparing a statement. It allows reading tables, calling functions and recursive CTEs, plus the schema pragmas `table_info`, `table_xinfo`, `foreign_key_list` and `index_*`. Everything else is denied, including `ATTACH`, pragma changes such as `query_only = 0`, and the functions `load_extension()` and `fts3_tokenizer()`. |
| 3. Read-only file | `open_read_only()`: a `file:` URI with [`mode=ro`](https://www.sqlite.org/uri.html) | Any write to the database file. A missing file is never created. |
| 4. Time limit | `QueryTimer`, a [progress handler](https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.set_progress_handler) called every 1,000 SQLite instructions | A call still running after `timeout_seconds` (2 s) is stopped, for example a recursive CTE without an end or a huge cross join. |
| 5. Caps | `run_select` and SQLite's length limit | At most `max_rows` rows (100), text cut at `max_cell_chars`, and no value over 1,000,000 bytes, so `randomblob(2000000000)` fails before it allocates. |

Two more details:

- Python's `sqlite3` runs only one statement per `execute()` call, which backs up layer 1.
- Each tool call opens its own connection and closes it at the end, so calls share no state.

Layer 3 alone isn't enough. On a `mode=ro` connection, `ATTACH DATABASE 'x.db' AS x` still opens a second file that can be written, and `PRAGMA query_only = 0` still runs. `tests/test_sql_tool.py` proves this and shows that layer 2 stops both.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `RAG__SQL_TOOL__DB_PATH` | `data/sample.db` | SQLite file the tools read, relative to the working directory |
| `RAG__SQL_TOOL__TIMEOUT_SECONDS` | 2 | Time limit for one tool call (more than 0, at most 30) |
| `RAG__SQL_TOOL__MAX_ROWS` | 100 | Most rows one query may return (1-1000); `run_select` returns 50 unless asked for more |
| `RAG__SQL_TOOL__MAX_CELL_CHARS` | 500 | Longest text value returned (10-10000) |

Put them in `.env` in the repo folder. `uv run rag config show` prints the values in use.

## Tool errors

Expected failures come back as MCP tool errors (`is_error: true`) with a short message the model can act on:

- `only SELECT queries are allowed (got DROP); this tool reads the database and can't change it`
- `send one statement at a time; found 2`
- `the query was blocked: the function load_extension() is not allowed; this tool only reads tables`
- `could not parse the SQL: Invalid expression / Unexpected token at line 1, column 15 near 'FROM'; write one SELECT in SQLite syntax`
- `no such table: modelz; tables: experiments, models`
- `no such column: accuracyy; call describe_table to see the columns`
- `the query ran longer than 2 s and was stopped; filter with WHERE, aggregate, or make sure a recursive query has an end`
- `a value is larger than 1,000,000 bytes; select smaller values`

Unexpected crashes return only `Error executing tool <name>`; the details stay in the server log.

## Connect a client

### Python

Start the HTTP server (above), then:

```python
import asyncio

from mcp import Client


JOIN = "SELECT m.name, e.accuracy FROM experiments e JOIN models m ON m.id = e.model_id"


async def main() -> None:
    async with Client("http://127.0.0.1:9011/mcp") as client:
        result = await client.call_tool("run_select", {"sql": JOIN})
        print(result.structured_content)


asyncio.run(main())
```

For stdio, pass `StdioServerParameters(command="uv", args=["run", "rag", "serve", "mcp", "sql"])` instead of the URL.

### MCP Inspector

The Inspector needs Node.js.

```powershell
npx @modelcontextprotocol/inspector uv --directory C:\path\to\Multi-Agent-Document-Analysis-System run rag serve mcp sql
```

Or start the HTTP server, open the Inspector with `npx @modelcontextprotocol/inspector`, choose "Streamable HTTP" and enter `http://127.0.0.1:9011/mcp`. Try `run_select` with `DROP TABLE models` (a tool error) and with a join (rows).

### Claude Desktop

Add the server to `claude_desktop_config.json` (Settings, Developer, Edit Config) and restart Claude Desktop:

```json
{
  "mcpServers": {
    "rag-sql": {
      "command": "uv",
      "args": [
        "--directory",
        "C:\\path\\to\\Multi-Agent-Document-Analysis-System",
        "run",
        "rag",
        "serve",
        "mcp",
        "sql"
      ]
    }
  }
}
```

`--directory` makes uv run in the repo folder, so the server finds `data/sample.db` and `.env` there.

## Tests

```powershell
uv run pytest tests/test_sql_settings.py tests/test_sql_seed.py tests/test_sql_tool.py tests/test_mcp_sql.py
```

Every test builds its own database in a temporary folder. `test_sql_tool.py` tests each safety layer alone and then all of them together. The server tests use the MCP SDK's in-memory `Client`.
