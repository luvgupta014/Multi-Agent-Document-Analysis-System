"""The SQL tool logic (`rag_system/tools/sql.py`): each safety layer alone, then all together.

The layers, outermost first:

1. ``check_select``: sqlglot must find exactly one SELECT (CTEs and UNION allowed).
2. ``ReadOnlyAuthorizer``: SQLite asks it about every action while preparing a statement;
   only reads are allowed.
3. ``open_read_only``: the file is opened with ``mode=ro``.
4. a progress handler stops queries after ``timeout_seconds``.
5. caps on rows, cell length and value size.

Every test uses its own database in a temporary folder.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from rag_system.settings.sql_tool import SQLToolSettings
from rag_system.tools import sql as sql_module
from rag_system.tools.sql import (
    DEFAULT_LIMIT,
    MAX_SQL_CHARS,
    MAX_VALUE_BYTES,
    SAMPLE_ROWS,
    ReadOnlyAuthorizer,
    SQLTool,
    SQLToolError,
    check_select,
    open_read_only,
    seed_demo_database,
)

JOIN = (
    "SELECT m.name, e.run_name, e.accuracy FROM experiments e "
    "JOIN models m ON m.id = e.model_id ORDER BY e.accuracy DESC"
)
RUNAWAY = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT count(*) FROM r"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """The demo database plus a 300-row table, a view and an AUTOINCREMENT table."""
    path = tmp_path / "demo.db"
    seed_demo_database(path)
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("CREATE TABLE numbers (n INTEGER PRIMARY KEY, label TEXT, data BLOB)")
        conn.executemany(
            "INSERT INTO numbers VALUES (?, ?, NULL)", [(i, f"number {i}") for i in range(1, 301)]
        )
        conn.execute(
            "UPDATE numbers SET label = ?, data = ? WHERE n = 1", ("x" * 2000, b"\x00\x01\x02")
        )
        conn.execute(
            "CREATE VIEW model_runs AS SELECT m.name, e.run_name FROM models m "
            "JOIN experiments e ON e.model_id = m.id"
        )
        # AUTOINCREMENT makes SQLite create its internal sqlite_sequence table.
        conn.execute("CREATE TABLE counters (id INTEGER PRIMARY KEY AUTOINCREMENT, v INTEGER)")
        conn.execute("INSERT INTO counters (v) VALUES (1)")
    conn.close()
    return path


def make_tool(path: Path, **fields: Any) -> SQLTool:
    return SQLTool(SQLToolSettings(db_path=path, **fields))


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_count(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        count: int = conn.execute("SELECT count(*) FROM models").fetchone()[0]
        return count
    finally:
        conn.close()


# --- Layer 1: sqlglot accepts exactly one SELECT -------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "select name from models;",
        "SELECT name FROM models;   ",
        "WITH best AS (SELECT * FROM models WHERE f1 > 0.8) SELECT name FROM best",
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n<5) SELECT n FROM r",
        "SELECT name FROM models UNION SELECT run_name FROM experiments",
        "SELECT name FROM models WHERE name = 'x; DROP TABLE models'",
        "SELECT 1 -- DROP TABLE models",
        "SELECT a.n FROM (SELECT 1 AS n) AS a WHERE a.n IN (SELECT 1)",
        "SELECT name FROM pragma_table_info('models')",
    ],
)
def test_check_select_accepts_one_select(sql: str) -> None:
    check_select(sql)


@pytest.mark.parametrize(
    ("sql", "kind"),
    [
        ("DROP TABLE models", "DROP"),
        ("UPDATE models SET name = 'x'", "UPDATE"),
        ("DELETE FROM models", "DELETE"),
        ("INSERT INTO models (id) VALUES (9)", "INSERT"),
        ("INSERT OR REPLACE INTO models (id) VALUES (1)", "INSERT"),
        ("REPLACE INTO models (id) VALUES (1)", "REPLACE"),
        ("CREATE TABLE t (x)", "CREATE"),
        ("ALTER TABLE models ADD COLUMN x TEXT", "ALTER"),
        ("ATTACH DATABASE 'other.db' AS other", "ATTACH"),
        ("DETACH other", "DETACH"),
        ("PRAGMA query_only = 0", "PRAGMA"),
        ("PRAGMA table_info(models)", "PRAGMA"),
        ("VACUUM", "VACUUM"),
        ("BEGIN", "TRANSACTION"),
        ("EXPLAIN SELECT 1", "EXPLAIN"),
        ("VALUES (1), (2)", "VALUES"),
        ("WITH a AS (SELECT 1) INSERT INTO models (id) SELECT * FROM a", "INSERT"),
    ],
)
def test_check_select_rejects_everything_else(sql: str, kind: str) -> None:
    with pytest.raises(SQLToolError, match="only SELECT") as caught:
        check_select(sql)
    assert f"got {kind}" in str(caught.value)


@pytest.mark.parametrize(
    "sql", ["SELECT 1; DROP TABLE models", "SELECT 1; SELECT 2", "SELECT 1;; SELECT 2"]
)
def test_check_select_rejects_several_statements(sql: str) -> None:
    with pytest.raises(SQLToolError, match="one statement"):
        check_select(sql)


def test_check_select_rejects_select_into() -> None:
    with pytest.raises(SQLToolError, match="INTO"):
        check_select("SELECT * INTO copy FROM models")


@pytest.mark.parametrize("sql", ["SELEC name FROM models", "SELECT * FROM (", "SELECT 'open"])
def test_check_select_explains_syntax_errors(sql: str) -> None:
    with pytest.raises(SQLToolError, match="could not parse") as caught:
        check_select(sql)
    message = str(caught.value)
    assert "<Token" not in message
    assert "\x1b" not in message  # sqlglot underlines with color codes
    assert len(message) < 300


@pytest.mark.parametrize("sql", ["", "   ", "-- only a comment", ";"])
def test_check_select_rejects_empty_queries(sql: str) -> None:
    with pytest.raises(SQLToolError, match="empty"):
        check_select(sql)


# --- Layer 2: the authorizer, on a read-write connection -----------------------------------


@pytest.mark.parametrize(
    ("sql", "denied"),
    [
        ("DROP TABLE models", None),
        ("UPDATE models SET name = 'x'", "UPDATE"),
        ("DELETE FROM models", "DELETE"),
        ("INSERT INTO models (id, name) VALUES (9, 'x')", "INSERT"),
        ("CREATE TABLE t (x)", None),
        ("PRAGMA query_only = 0", "PRAGMA query_only"),
        ("PRAGMA user_version = 7", "PRAGMA user_version"),
        ("SELECT load_extension('evil')", "the function load_extension()"),
        ("SELECT LOAD_EXTENSION('evil')", "the function load_extension()"),
    ],
)
def test_authorizer_alone_blocks_writes(db: Path, sql: str, denied: str | None) -> None:
    before = fingerprint(db)
    conn = sqlite3.connect(db)  # read-write on purpose: only the authorizer stands in the way
    authorizer = ReadOnlyAuthorizer()
    conn.set_authorizer(authorizer)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        conn.execute(sql)
    conn.close()
    assert authorizer.denied is not None
    if denied is not None:
        assert authorizer.denied == denied
    assert fingerprint(db) == before


def test_authorizer_alone_blocks_attach(db: Path, tmp_path: Path) -> None:
    target = tmp_path / "attached.db"
    conn = sqlite3.connect(db)
    authorizer = ReadOnlyAuthorizer()
    conn.set_authorizer(authorizer)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        conn.execute(f"ATTACH DATABASE '{target.as_posix()}' AS other")
    conn.close()
    assert authorizer.denied == "ATTACH"
    assert not target.exists()


def test_authorizer_allows_reads(db: Path) -> None:
    conn = sqlite3.connect(db)
    authorizer = ReadOnlyAuthorizer()
    conn.set_authorizer(authorizer)
    assert conn.execute("SELECT count(*) FROM models").fetchone() == (3,)
    assert conn.execute("SELECT upper(name) FROM models WHERE id = 1").fetchone() == ("CHURN_V3",)
    assert conn.execute("SELECT name FROM pragma_table_info('models')").fetchone() == ("id",)
    assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'models'").fetchone()
    recursive = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) "
    assert conn.execute(recursive + "SELECT count(*) FROM r").fetchone() == (5,)
    conn.close()
    assert authorizer.denied is None


# --- Layer 3: the read-only connection ------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE models",
        "UPDATE models SET name = 'x'",
        "INSERT INTO models (id, name) VALUES (9, 'x')",
        "CREATE TABLE t (x)",
        "PRAGMA user_version = 7",
    ],
)
def test_read_only_connection_alone_blocks_writes(db: Path, sql: str) -> None:
    before = fingerprint(db)
    conn = open_read_only(db)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute(sql)
    conn.close()
    assert fingerprint(db) == before


def test_read_only_connection_alone_does_not_stop_attach(db: Path, tmp_path: Path) -> None:
    """Why the authorizer is needed: ATTACH opens a second, writable database."""
    target = tmp_path / "attached.db"
    conn = open_read_only(db)
    conn.execute(f"ATTACH DATABASE '{target.as_posix()}' AS other")
    conn.execute("CREATE TABLE other.stolen (x)")
    conn.close()
    assert target.stat().st_size > 0


def test_read_only_connection_never_creates_the_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "demo.db"
    with pytest.raises(sqlite3.OperationalError):
        open_read_only(missing)
    assert not missing.exists()
    assert not missing.parent.exists()


# --- All layers together: run_select --------------------------------------------------------


def test_a_join_works(db: Path) -> None:
    result = make_tool(db).run_select(JOIN)
    assert result.columns == ["name", "run_name", "accuracy"]
    assert result.rows == [
        ["revenue_forecast", "v1_run", 0.88],
        ["churn_v3", "tuned_lr", 0.87],
        ["churn_v3", "baseline", 0.84],
    ]
    assert result.row_count == 3
    assert result.truncated is False


def test_ctes_and_aggregates_work(db: Path) -> None:
    result = make_tool(db).run_select(
        "WITH runs AS (SELECT model_id, count(*) AS n FROM experiments GROUP BY model_id) "
        "SELECT m.name, coalesce(r.n, 0) AS runs FROM models m "
        "LEFT JOIN runs r ON r.model_id = m.id ORDER BY m.id"
    )
    assert result.rows == [["churn_v3", 2], ["revenue_forecast", 1], ["sentiment_classifier", 0]]


def test_views_can_be_queried(db: Path) -> None:
    result = make_tool(db).run_select("SELECT count(*) AS n FROM model_runs")
    assert result.rows == [[3]]


def test_duplicate_column_names_are_kept(db: Path) -> None:
    result = make_tool(db).run_select(
        "SELECT * FROM models m JOIN experiments e ON e.model_id = m.id LIMIT 1"
    )
    assert result.columns.count("id") == 2
    assert len(result.rows[0]) == len(result.columns)


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("DROP TABLE models", "only SELECT"),
        ("UPDATE models SET name = 'hacked'", "only SELECT"),
        ("DELETE FROM models", "only SELECT"),
        ("ATTACH DATABASE 'stolen.db' AS stolen", "only SELECT"),
        ("PRAGMA query_only = 0", "only SELECT"),
        ("PRAGMA writable_schema = 1", "only SELECT"),
        ("SELECT 1; DROP TABLE models", "one statement"),
        ("SELECT load_extension('evil')", "load_extension() is not allowed"),
        ("SELECT * FROM pragma_function_list", "PRAGMA function_list is not allowed"),
    ],
)
def test_attacks_fail_and_change_nothing(db: Path, sql: str, message: str) -> None:
    before = fingerprint(db)
    with pytest.raises(SQLToolError, match=re.escape(message)):
        make_tool(db).run_select(sql)
    assert fingerprint(db) == before
    assert model_count(db) == 3


def test_attach_never_creates_a_file(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SQLToolError):
        make_tool(db).run_select("ATTACH DATABASE 'stolen.db' AS stolen")
    assert not (tmp_path / "stolen.db").exists()


@pytest.mark.parametrize(
    "sql",
    [
        RUNAWAY,
        "SELECT count(*) FROM numbers a, numbers b, numbers c, numbers d",
    ],
    ids=["recursive", "cross-join"],
)
def test_runaway_queries_time_out(db: Path, sql: str) -> None:
    tool = make_tool(db, timeout_seconds=0.2)
    started = time.monotonic()
    with pytest.raises(SQLToolError, match=r"longer than 0\.2 s"):
        tool.run_select(sql)
    assert time.monotonic() - started < 5


def test_the_time_limit_applies_to_each_call(db: Path) -> None:
    tool = make_tool(db, timeout_seconds=0.2)
    with pytest.raises(SQLToolError, match="longer than"):
        tool.run_select(RUNAWAY)
    time.sleep(0.3)  # well past the first call's deadline
    assert tool.run_select("SELECT count(*) FROM models").rows == [[3]]


def test_rows_are_capped_by_the_limit(db: Path) -> None:
    result = make_tool(db).run_select("SELECT n FROM numbers ORDER BY n", limit=10)
    assert result.rows == [[n] for n in range(1, 11)]
    assert result.row_count == 10
    assert result.truncated is True


def test_the_default_limit(db: Path) -> None:
    result = make_tool(db).run_select("SELECT n FROM numbers")
    assert DEFAULT_LIMIT == 50
    assert result.row_count == DEFAULT_LIMIT
    assert result.truncated is True


def test_a_limit_above_the_cap_is_capped(db: Path) -> None:
    result = make_tool(db, max_rows=20).run_select("SELECT n FROM numbers", limit=1000)
    assert result.row_count == 20
    assert result.truncated is True


def test_exactly_the_limit_is_not_truncated(db: Path) -> None:
    result = make_tool(db).run_select("SELECT n FROM numbers WHERE n <= 5", limit=5)
    assert result.row_count == 5
    assert result.truncated is False


def test_a_limit_below_one_is_rejected(db: Path) -> None:
    with pytest.raises(SQLToolError, match="limit"):
        make_tool(db).run_select("SELECT 1", limit=0)


def test_long_text_and_blobs_are_shortened(db: Path) -> None:
    result = make_tool(db, max_cell_chars=50).run_select(
        "SELECT label, data, n, n / 2.0 AS half, NULL AS missing FROM numbers WHERE n = 1"
    )
    label, data, n, half, missing = result.rows[0]
    assert isinstance(label, str)
    assert len(label) == 50
    assert label.endswith("…")
    assert data == "<blob, 3 bytes>"
    assert (n, half, missing) == (1, 0.5, None)


def test_huge_values_are_refused(db: Path) -> None:
    with pytest.raises(SQLToolError, match=f"{MAX_VALUE_BYTES:,} bytes"):
        make_tool(db).run_select(f"SELECT length(randomblob({MAX_VALUE_BYTES * 2}))")


def test_an_unknown_table_lists_the_tables(db: Path) -> None:
    with pytest.raises(SQLToolError) as caught:
        make_tool(db).run_select("SELECT * FROM modelz")
    message = str(caught.value)
    assert "no such table: modelz" in message
    assert "counters, experiments, model_runs, models, numbers" in message


def test_an_unknown_column_points_to_describe_table(db: Path) -> None:
    with pytest.raises(SQLToolError, match="no such column: accuracyy.*describe_table"):
        make_tool(db).run_select("SELECT accuracyy FROM experiments")


def test_other_sqlite_errors_are_passed_on(db: Path) -> None:
    with pytest.raises(SQLToolError, match="no such function: nope"):
        make_tool(db).run_select("SELECT nope(1)")


@pytest.mark.parametrize("sql", ["", "   \n  "])
def test_an_empty_query_is_rejected(db: Path, sql: str) -> None:
    with pytest.raises(SQLToolError, match="empty"):
        make_tool(db).run_select(sql)


def test_a_long_query_is_rejected(db: Path) -> None:
    sql = "SELECT 1" + " " * MAX_SQL_CHARS
    with pytest.raises(SQLToolError, match=f"longer than {MAX_SQL_CHARS:,} characters"):
        make_tool(db).run_select(sql + "-- end")


# --- list_tables and describe_table ---------------------------------------------------------


def test_list_tables_shows_tables_and_views(db: Path) -> None:
    tables = make_tool(db).list_tables().tables
    assert [(table.name, table.type) for table in tables] == [
        ("counters", "table"),
        ("experiments", "table"),
        ("model_runs", "view"),
        ("models", "table"),
        ("numbers", "table"),
    ]  # sqlite_sequence is SQLite's own table and stays hidden


def test_list_tables_of_an_empty_database(tmp_path: Path) -> None:
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    assert make_tool(path).list_tables().tables == []


def test_describe_table_shows_columns_keys_and_samples(db: Path) -> None:
    description = make_tool(db).describe_table("experiments")
    assert description.table == "experiments"
    assert [(c.name, c.type, c.primary_key) for c in description.columns] == [
        ("id", "INTEGER", True),
        ("model_id", "INTEGER", False),
        ("run_name", "TEXT", False),
        ("accuracy", "REAL", False),
        ("loss", "REAL", False),
        ("epochs", "INTEGER", False),
        ("notes", "TEXT", False),
    ]
    assert [
        (k.column, k.references_table, k.references_column) for k in description.foreign_keys
    ] == [("model_id", "models", "id")]
    assert description.sample_rows[0] == [1, 1, "baseline", 0.84, 0.42, 50, "default hyperparams"]
    assert len(description.sample_rows) == 3


def test_describe_table_reports_not_null_and_defaults(tmp_path: Path) -> None:
    path = tmp_path / "typed.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (a TEXT NOT NULL DEFAULT 'x', b)")
    conn.commit()
    conn.close()
    columns = make_tool(path).describe_table("t").columns
    assert [(c.name, c.type, c.not_null, c.default) for c in columns] == [
        ("a", "TEXT", True, "'x'"),
        ("b", "", False, None),
    ]


def test_describe_table_shows_at_most_three_sample_rows(db: Path) -> None:
    description = make_tool(db, max_cell_chars=20).describe_table("numbers")
    assert SAMPLE_ROWS == 3
    assert len(description.sample_rows) == SAMPLE_ROWS
    first_label = description.sample_rows[0][1]
    assert isinstance(first_label, str)
    assert len(first_label) == 20  # the same cell cap as run_select


@pytest.mark.parametrize("name", ["MODELS", " models ", '"models"', "[models]", "`models`"])
def test_describe_table_forgives_case_spaces_and_quotes(db: Path, name: str) -> None:
    assert make_tool(db).describe_table(name).table == "models"


def test_describe_table_works_for_views(db: Path) -> None:
    description = make_tool(db).describe_table("model_runs")
    assert [c.name for c in description.columns] == ["name", "run_name"]
    assert description.foreign_keys == []


def test_describe_table_of_an_unknown_table_lists_the_tables(db: Path) -> None:
    with pytest.raises(SQLToolError) as caught:
        make_tool(db).describe_table("modelz")
    assert str(caught.value) == (
        "table 'modelz' does not exist; tables: counters, experiments, model_runs, models, numbers"
    )


def test_describe_table_needs_a_name(db: Path) -> None:
    with pytest.raises(SQLToolError, match="list_tables"):
        make_tool(db).describe_table("  ")


def test_describe_table_hides_sqlite_internal_tables(db: Path) -> None:
    with pytest.raises(SQLToolError, match="does not exist"):
        make_tool(db).describe_table("sqlite_sequence")


# --- The database file ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda tool: tool.list_tables(),
        lambda tool: tool.describe_table("models"),
        lambda tool: tool.run_select("SELECT 1"),
    ],
    ids=["list_tables", "describe_table", "run_select"],
)
def test_a_missing_database_says_how_to_create_it(tmp_path: Path, call: Any) -> None:
    missing = tmp_path / "data" / "sample.db"
    with pytest.raises(SQLToolError, match="run `rag db seed-demo`"):
        call(make_tool(missing))
    assert not missing.exists()
    assert not missing.parent.exists()


def test_a_folder_instead_of_a_file_is_reported_as_missing(tmp_path: Path) -> None:
    with pytest.raises(SQLToolError, match="rag db seed-demo"):
        make_tool(tmp_path).list_tables()


def test_a_database_that_cannot_be_opened(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(path: Path) -> sqlite3.Connection:
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(sql_module, "open_read_only", refuse)
    with pytest.raises(SQLToolError, match="could not open the SQL database"):
        make_tool(db).list_tables()


def test_a_file_that_is_not_a_database(tmp_path: Path) -> None:
    path = tmp_path / "notes.db"
    path.write_text("not a database", encoding="utf-8")
    with pytest.raises(SQLToolError, match="not a database"):
        make_tool(path).run_select("SELECT 1")
    assert path.read_text(encoding="utf-8") == "not a database"


def test_the_database_file_is_never_written(db: Path) -> None:
    before = (fingerprint(db), db.stat().st_mtime_ns)
    tool = make_tool(db)
    tool.list_tables()
    tool.describe_table("models")
    tool.run_select(JOIN)
    assert (fingerprint(db), db.stat().st_mtime_ns) == before
