"""Read-only SQL over a SQLite database, for questions about tabular data.

Plain Python with no MCP code; ``rag_system/mcp_servers/sql.py`` exposes it as three
tools: ``list_tables``, ``describe_table`` and ``run_select``.

Every query passes five layers. Each one alone stops something the others could miss:

1. ``check_select``: sqlglot parses the text and accepts exactly one SELECT statement.
   WITH (CTEs), UNION, joins and subqueries are fine.
2. ``ReadOnlyAuthorizer``: while SQLite prepares a statement, it asks this callback about
   every action. Only reads are allowed, so ATTACH, PRAGMA changes and
   ``load_extension()`` are denied even inside a SELECT.
3. ``open_read_only``: the file is opened with ``mode=ro``, so SQLite refuses to write it,
   and a missing file is never created.
4. ``QueryTimer``: a progress handler stops a call after ``timeout_seconds``.
5. Caps: at most ``max_rows`` rows, text cut at ``max_cell_chars``, and no value larger
   than ``MAX_VALUE_BYTES``.

Failures raise ``SQLToolError`` with a short message a language model can act on.

``seed_demo_database()`` creates the demo database for ``rag db seed-demo``. It is the
only code here that writes, and it opens its own ordinary connection to do it.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import sqlglot
from loguru import logger
from pydantic import BaseModel, ConfigDict
from sqlglot import exp
from sqlglot.errors import ParseError, SqlglotError

from rag_system.settings.sql_tool import SQLToolSettings

DEFAULT_LIMIT = 50
SAMPLE_ROWS = 3
MAX_SQL_CHARS = 4000
MAX_TABLE_NAME_CHARS = 200
# SQLite's SQLITE_LIMIT_LENGTH for our connections: the largest string or blob a query may
# build. It stops memory bombs such as randomblob(2000000000) before they allocate.
MAX_VALUE_BYTES = 1_000_000
# SQLite calls the progress handler every this many virtual-machine instructions.
PROGRESS_STEPS = 1000
MISSING_DATABASE = (
    "the SQL database file does not exist; run `rag db seed-demo` to create the demo database"
)

# Pragmas that only describe the schema. describe_table reads columns and foreign keys
# through their table-valued forms, such as pragma_table_info('models').
READ_PRAGMAS = frozenset(
    {"table_info", "table_xinfo", "foreign_key_list", "index_list", "index_info", "index_xinfo"}
)
# SQL functions that reach outside the database file.
DENIED_FUNCTIONS = frozenset({"load_extension", "fts3_tokenizer"})

# Names for the authorizer's action codes, used in error messages.
_ACTION_NAMES: dict[int, str] = {
    getattr(sqlite3, f"SQLITE_{name}"): name.replace("_", " ")
    for name in (
        "ALTER_TABLE",
        "ANALYZE",
        "ATTACH",
        "CREATE_INDEX",
        "CREATE_TABLE",
        "CREATE_TEMP_INDEX",
        "CREATE_TEMP_TABLE",
        "CREATE_TEMP_TRIGGER",
        "CREATE_TEMP_VIEW",
        "CREATE_TRIGGER",
        "CREATE_VIEW",
        "CREATE_VTABLE",
        "DELETE",
        "DETACH",
        "DROP_INDEX",
        "DROP_TABLE",
        "DROP_TEMP_INDEX",
        "DROP_TEMP_TABLE",
        "DROP_TEMP_TRIGGER",
        "DROP_TEMP_VIEW",
        "DROP_TRIGGER",
        "DROP_VIEW",
        "DROP_VTABLE",
        "INSERT",
        "REINDEX",
        "SAVEPOINT",
        "TRANSACTION",
        "UPDATE",
    )
}
_ALLOWED_ACTIONS = frozenset({sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE})

# Statements sqlglot may find nested inside a SELECT that must never run.
_FORBIDDEN_INSIDE: tuple[type[exp.Expr], ...] = (
    exp.DML,
    exp.DDL,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Transaction,
    exp.Into,
)
_TOKEN_REPR = re.compile(r"\s*but got <Token.*", re.DOTALL)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

_TABLES_SQL = (
    "SELECT name, type FROM sqlite_master "
    "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
    "ORDER BY name"
)
_COLUMNS_SQL = 'SELECT name, type, "notnull", dflt_value, pk FROM pragma_table_info(?) ORDER BY cid'
_FOREIGN_KEYS_SQL = 'SELECT "from", "table", "to" FROM pragma_foreign_key_list(?) ORDER BY id, seq'

Value = int | float | str | None
"""A cell as the tools return it: SQLite's integer, real, text or NULL. Blobs become text."""


class SQLToolError(Exception):
    """A tool call that failed. The message is short and says what to try next."""


class _Result(BaseModel):
    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)


class TableInfo(_Result):
    """One table or view."""

    name: str
    """The name to use in SQL."""
    type: Literal["table", "view"]
    """table, or view (a saved query that reads like a table)."""


class TableList(_Result):
    """The tables and views in the database."""

    tables: list[TableInfo]
    """Sorted by name. SQLite's internal tables are left out."""


class ColumnInfo(_Result):
    """One column of a table or view."""

    name: str
    """Column name."""
    type: str
    """Declared type, such as INTEGER, REAL or TEXT. Empty when the column has none."""
    not_null: bool
    """True when the column can't hold NULL."""
    primary_key: bool
    """True when the column is part of the primary key."""
    default: str | None
    """Default value as SQL text, or null when there is none."""


class ForeignKey(_Result):
    """A column that points at a row of another table. Join on it."""

    column: str
    """Column in this table."""
    references_table: str
    """The table it points at."""
    references_column: str | None
    """The column it points at; null means that table's primary key."""


class TableDescription(_Result):
    """What describe_table returns."""

    table: str
    """The table or view name, as stored in the database."""
    columns: list[ColumnInfo]
    """Columns in table order."""
    foreign_keys: list[ForeignKey]
    """Links to other tables, for writing JOINs. Empty for views."""
    sample_rows: list[list[Value]]
    """Up to 3 rows, values in column order, to show what the data looks like."""


class QueryResult(_Result):
    """The rows a SELECT returned."""

    columns: list[str]
    """Column names in order. A name can repeat, for example after SELECT * with a join."""
    rows: list[list[Value]]
    """One list of values per row, in column order. Long text ends with "…"; binary values
    show as "<blob, N bytes>"."""
    row_count: int
    """How many rows were returned."""
    truncated: bool
    """True when more rows matched than were returned. Filter or aggregate instead."""


def check_select(sql: str) -> None:
    """Layer 1: raise ``SQLToolError`` unless *sql* is exactly one SELECT statement."""
    try:
        parsed = sqlglot.parse(sql, read="sqlite")
    except SqlglotError as exc:
        raise SQLToolError(_parse_error_message(exc)) from exc
    statements = [statement for statement in parsed if statement is not None]
    if not statements:
        raise SQLToolError("the query is empty; send one SELECT statement")
    if len(statements) > 1:
        raise SQLToolError(f"send one statement at a time; found {len(statements)}")
    statement = statements[0]
    if not isinstance(statement, exp.Select | exp.SetOperation):
        raise SQLToolError(
            f"only SELECT queries are allowed (got {_kind(statement)}); "
            "this tool reads the database and can't change it"
        )
    nested = statement.find(*_FORBIDDEN_INSIDE)
    if nested is not None:
        raise SQLToolError(
            f"only plain SELECT queries are allowed (found {_kind(nested)} inside the query)"
        )


class ReadOnlyAuthorizer:
    """Layer 2: SQLite's authorizer callback. It allows reading and nothing else.

    Install it with ``connection.set_authorizer(ReadOnlyAuthorizer())``. SQLite calls it
    for every action while preparing a statement; one denial makes the statement fail
    with "not authorized".
    """

    def __init__(self) -> None:
        self.denied: str | None = None
        """The first action denied, in words, for the error message."""

    def __call__(
        self,
        action: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        trigger: str | None,
    ) -> int:
        if action in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            function = (arg2 or "").lower()
            if function in DENIED_FUNCTIONS:
                return self._deny(f"the function {function}()")
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA:
            pragma = (arg1 or "").lower()
            if pragma in READ_PRAGMAS:
                return sqlite3.SQLITE_OK
            return self._deny(f"PRAGMA {pragma}")
        return self._deny(_ACTION_NAMES.get(action, f"action {action}"))

    def _deny(self, what: str) -> int:
        if self.denied is None:
            self.denied = what
        return sqlite3.SQLITE_DENY


def open_read_only(path: Path) -> sqlite3.Connection:
    """Layer 3: open an existing SQLite file read-only. A missing file is an error."""
    # mode=ro needs a file: URI; as_uri() escapes characters such as '?' and '#'.
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)


class QueryTimer:
    """Layer 4: a SQLite progress handler that stops a statement after a time limit."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.expired = False
        self._deadline = time.monotonic() + seconds

    def __call__(self) -> int:
        if time.monotonic() > self._deadline:
            self.expired = True
            return 1  # non-zero: SQLite stops the statement with "interrupted"
        return 0


class SQLTool:
    """The three read-only SQL tools over one SQLite file.

    Each call opens its own connection and closes it at the end, so calls share no state
    and can run in different threads.
    """

    def __init__(self, settings: SQLToolSettings) -> None:
        self.settings = settings

    def list_tables(self) -> TableList:
        """The tables and views, sorted by name."""
        with self._connect() as conn:
            return TableList(tables=_tables(conn))

    def describe_table(self, table: str) -> TableDescription:
        """Columns, foreign keys and a few sample rows of one table or view."""
        wanted = table.strip().strip("\"`[]'").strip()
        if not wanted:
            raise SQLToolError("the table name is empty; call list_tables to see the tables")
        with self._connect() as conn:
            tables = _tables(conn)
            name = next((t.name for t in tables if t.name.lower() == wanted.lower()), None)
            if name is None:
                raise SQLToolError(f"table {wanted!r} does not exist; tables: {_names(tables)}")
            columns = [
                ColumnInfo(
                    name=column,
                    type=declared,
                    not_null=bool(not_null),
                    default=default,
                    primary_key=pk > 0,
                )
                for column, declared, not_null, default, pk in conn.execute(_COLUMNS_SQL, (name,))
            ]
            foreign_keys = [
                ForeignKey(column=column, references_table=target, references_column=target_column)
                for column, target, target_column in conn.execute(_FOREIGN_KEYS_SQL, (name,))
            ]
            # Safe to format: `name` comes from sqlite_master, not from the caller.
            samples = conn.execute(f"SELECT * FROM {_quote(name)} LIMIT {SAMPLE_ROWS}").fetchall()
        return TableDescription(
            table=name,
            columns=columns,
            foreign_keys=foreign_keys,
            sample_rows=[self._row(row) for row in samples],
        )

    def run_select(self, sql: str, limit: int = DEFAULT_LIMIT) -> QueryResult:
        """Run one SELECT and return at most *limit* rows (capped at ``max_rows``)."""
        text = sql.strip()
        if not text:
            raise SQLToolError("the query is empty; send one SELECT statement")
        if len(text) > MAX_SQL_CHARS:
            raise SQLToolError(
                f"the query is longer than {MAX_SQL_CHARS:,} characters; simplify it"
            )
        if limit < 1:
            raise SQLToolError(f"limit must be between 1 and {self.settings.max_rows}")
        limit = min(limit, self.settings.max_rows)
        check_select(text)

        started = time.perf_counter()
        with self._connect() as conn:
            cursor = conn.execute(text)
            fetched = cursor.fetchmany(limit + 1)
            columns = [column[0] for column in cursor.description or ()]
        truncated = len(fetched) > limit
        rows = [self._row(row) for row in fetched[:limit]]
        logger.info(
            "SQL run_select: {} rows{} in {:.0f} ms",
            len(rows),
            " (more matched)" if truncated else "",
            (time.perf_counter() - started) * 1000,
        )
        return QueryResult(columns=columns, rows=rows, row_count=len(rows), truncated=truncated)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A guarded read-only connection. SQLite errors inside become ``SQLToolError``."""
        path = self.settings.db_path
        if not path.is_file():
            logger.warning("SQL tool: no database file at {}", path)
            raise SQLToolError(MISSING_DATABASE)
        try:
            conn = open_read_only(path)
        except sqlite3.Error as exc:
            raise SQLToolError(f"could not open the SQL database: {exc}") from exc
        authorizer = ReadOnlyAuthorizer()
        timer = QueryTimer(self.settings.timeout_seconds)
        try:
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
            conn.set_authorizer(authorizer)
            conn.set_progress_handler(timer, PROGRESS_STEPS)
            yield conn
        except sqlite3.Error as exc:
            error = self._explain(exc, conn, authorizer, timer)
            logger.info("SQL tool call refused: {}", error)
            raise error from exc
        finally:
            conn.close()

    def _explain(
        self,
        exc: sqlite3.Error,
        conn: sqlite3.Connection,
        authorizer: ReadOnlyAuthorizer,
        timer: QueryTimer,
    ) -> SQLToolError:
        """Turn a SQLite error into a message that says what to change."""
        message = str(exc)
        if timer.expired:
            return SQLToolError(
                f"the query ran longer than {timer.seconds:g} s and was stopped; filter with "
                "WHERE, aggregate, or make sure a recursive query has an end"
            )
        if authorizer.denied is not None:
            return SQLToolError(
                f"the query was blocked: {authorizer.denied} is not allowed; "
                "this tool only reads tables"
            )
        if message.startswith("no such table"):
            tables = "unknown"
            with suppress(sqlite3.Error):
                tables = _names(_tables(conn))
            return SQLToolError(f"{message}; tables: {tables}")
        if message.startswith("no such column"):
            return SQLToolError(f"{message}; call describe_table to see the columns")
        if "string or blob too big" in message:
            return SQLToolError(
                f"a value is larger than {MAX_VALUE_BYTES:,} bytes; select smaller values"
            )
        return SQLToolError(f"SQLite error: {message}")

    def _row(self, row: Sequence[Any]) -> list[Value]:
        return [self._cell(value) for value in row]

    def _cell(self, value: Value | bytes) -> Value:
        if isinstance(value, bytes):
            return f"<blob, {len(value):,} bytes>"
        if isinstance(value, str) and len(value) > self.settings.max_cell_chars:
            return value[: self.settings.max_cell_chars - 1] + "…"
        return value


def _tables(conn: sqlite3.Connection) -> list[TableInfo]:
    return [TableInfo(name=name, type=kind) for name, kind in conn.execute(_TABLES_SQL)]


def _names(tables: Sequence[TableInfo]) -> str:
    return ", ".join(table.name for table in tables) or "none"


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _kind(node: exp.Expr) -> str:
    """A statement's kind in capitals, such as DROP, PRAGMA or VACUUM."""
    if isinstance(node, exp.Command):
        return str(node.this).upper()
    return node.key.upper()


def _parse_error_message(exc: SqlglotError) -> str:
    # ParseError lists where it failed; other errors (such as TokenError) only have text.
    errors = exc.errors if isinstance(exc, ParseError) else []
    if not errors:
        return f"could not parse the SQL: {_short(str(exc))}"
    error = errors[0]
    description = _TOKEN_REPR.sub("", str(error.get("description") or "syntax error"))
    near = str(error.get("highlight") or "").strip()
    near_text = f" near {near!r}" if near else ""
    return (
        f"could not parse the SQL: {description} at line {error.get('line')}, "
        f"column {error.get('col')}{near_text}; write one SELECT in SQLite syntax"
    )


def _short(text: str, limit: int = 200) -> str:
    first_line = _ANSI.sub("", text).strip().splitlines()[0] if text.strip() else "syntax error"
    return first_line if len(first_line) <= limit else first_line[: limit - 1] + "…"


# --- The demo database ------------------------------------------------------------------------

DEMO_TABLES = ("models", "experiments")

# Copied from the legacy SQL specialist (rag_system/agents/sql_specialist.py), which Task 17
# deletes. INSERT OR REPLACE instead of OR IGNORE, so a second run restores changed rows.
# tests/test_sql_seed.py checks that both create the same tables and rows.
DEMO_SQL = """
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT,
    auc_roc REAL,
    precision REAL,
    recall REAL,
    f1 REAL,
    created_at TEXT
);
INSERT OR REPLACE INTO models VALUES
    (1,'churn_v3','3.0',0.89,0.82,0.76,0.79,'2024-09-01'),
    (2,'revenue_forecast','1.2',0.91,0.85,0.80,0.82,'2024-09-15'),
    (3,'sentiment_classifier','2.1',0.87,0.78,0.81,0.79,'2024-10-01');
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    model_id INTEGER REFERENCES models(id),
    run_name TEXT,
    accuracy REAL,
    loss REAL,
    epochs INTEGER,
    notes TEXT
);
INSERT OR REPLACE INTO experiments VALUES
    (1,1,'baseline',0.84,0.42,50,'default hyperparams'),
    (2,1,'tuned_lr',0.87,0.38,80,'lr=0.001, dropout=0.3'),
    (3,2,'v1_run',0.88,0.35,100,'added feature engineering');
"""


@dataclass(frozen=True)
class SeedReport:
    """What ``seed_demo_database()`` did."""

    path: Path
    created: bool
    """True when the file didn't exist before."""
    row_counts: dict[str, int]
    """Rows in each demo table afterwards, including rows someone else added."""


def seed_demo_database(path: Path) -> SeedReport:
    """Create the demo tables and rows in *path*, or restore them. Safe to run again.

    Other tables and extra rows are kept. Everything happens in one transaction, so a
    failure leaves the file as it was.
    """
    created = not path.exists()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
    except (OSError, sqlite3.Error) as exc:
        raise SQLToolError(f"could not open {path}: {exc}") from exc
    try:
        conn.executescript(f"BEGIN;\n{DEMO_SQL}\nCOMMIT;")
        counts = {
            table: int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
            for table in DEMO_TABLES
        }
    except sqlite3.Error as exc:
        if conn.in_transaction:
            conn.rollback()
        raise SQLToolError(f"could not seed the demo database at {path}: {exc}") from exc
    finally:
        conn.close()
    return SeedReport(path=path, created=created, row_counts=counts)
