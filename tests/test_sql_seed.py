"""`rag db seed-demo` and `seed_demo_database()`: the demo database the SQL tools read."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_system.cli import app
from rag_system.tools.sql import DEMO_TABLES, SQLToolError, seed_demo_database

# Rich adds color codes when it detects GitHub Actions, even without a terminal.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
runner = CliRunner()

MODEL_COLUMNS = ["id", "name", "version", "auc_roc", "precision", "recall", "f1", "created_at"]
EXPERIMENT_COLUMNS = ["id", "model_id", "run_name", "accuracy", "loss", "epochs", "notes"]


def rows(path: Path, table: str) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
    finally:
        conn.close()


def columns(path: Path, table: str) -> list[str]:
    conn = sqlite3.connect(path)
    try:
        return [row[0] for row in conn.execute("SELECT name FROM pragma_table_info(?)", (table,))]
    finally:
        conn.close()


def test_creates_the_legacy_demo_schema_and_rows(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "demo.db"
    report = seed_demo_database(path)
    assert report.created is True
    assert report.path == path
    assert report.row_counts == {"models": 3, "experiments": 3}
    assert DEMO_TABLES == ("models", "experiments")
    assert columns(path, "models") == MODEL_COLUMNS
    assert columns(path, "experiments") == EXPERIMENT_COLUMNS
    assert rows(path, "models")[0] == (1, "churn_v3", "3.0", 0.89, 0.82, 0.76, 0.79, "2024-09-01")
    assert rows(path, "experiments")[2] == (
        3,
        2,
        "v1_run",
        0.88,
        0.35,
        100,
        "added feature engineering",
    )


def test_matches_what_the_legacy_specialist_creates(tmp_path: Path) -> None:
    # The SQL was copied, not imported, so this test keeps the two copies in step
    # until Task 17 deletes the legacy specialist.
    from rag_system.agents.sql_specialist import _ensure_sample_db

    legacy = tmp_path / "legacy.db"
    _ensure_sample_db(str(legacy))
    seeded = seed_demo_database(tmp_path / "seeded.db").path
    for table in DEMO_TABLES:
        assert columns(seeded, table) == columns(legacy, table)
        assert rows(seeded, table) == rows(legacy, table)


def test_running_twice_is_safe(tmp_path: Path) -> None:
    path = tmp_path / "demo.db"
    seed_demo_database(path)
    report = seed_demo_database(path)
    assert report.created is False
    assert report.row_counts == {"models": 3, "experiments": 3}


def test_restores_changed_demo_rows_and_keeps_everything_else(tmp_path: Path) -> None:
    path = tmp_path / "demo.db"
    seed_demo_database(path)
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("UPDATE models SET name = 'changed' WHERE id = 1")
        conn.execute("INSERT INTO models (id, name) VALUES (99, 'my_model')")
        conn.execute("CREATE TABLE notes (text TEXT)")
        conn.execute("INSERT INTO notes VALUES ('keep me')")
    conn.close()

    report = seed_demo_database(path)

    assert rows(path, "models")[0][1] == "churn_v3"
    assert rows(path, "models")[-1][:2] == (99, "my_model")
    assert report.row_counts["models"] == 4
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT text FROM notes").fetchall() == [("keep me",)]
    conn.close()


def test_a_file_that_is_not_a_database_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "demo.db"
    path.write_text("my notes, not a database", encoding="utf-8")
    with pytest.raises(SQLToolError, match="not a database"):
        seed_demo_database(path)
    assert path.read_text(encoding="utf-8") == "my notes, not a database"


def test_a_folder_that_cannot_be_created_is_reported(tmp_path: Path) -> None:
    blocker = tmp_path / "data"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    with pytest.raises(SQLToolError, match="could not open"):
        seed_demo_database(blocker / "sample.db")


def test_a_conflicting_table_rolls_everything_back(tmp_path: Path) -> None:
    path = tmp_path / "demo.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE experiments (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    with pytest.raises(SQLToolError, match="experiments"):
        seed_demo_database(path)
    conn = sqlite3.connect(path)
    tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    conn.close()
    assert tables == ["experiments"]  # models was not left behind half-seeded


def test_cli_seeds_the_configured_path(tmp_path: Path) -> None:
    path = tmp_path / "data" / "demo.db"
    result = runner.invoke(app, ["db", "seed-demo"], env={"RAG__SQL_TOOL__DB_PATH": str(path)})
    output = ANSI.sub("", result.output)
    assert result.exit_code == 0, output
    assert "Created the demo database" in output
    assert "models (3 rows)" in output
    assert "experiments (3 rows)" in output
    assert path.is_file()

    again = runner.invoke(app, ["db", "seed-demo"], env={"RAG__SQL_TOOL__DB_PATH": str(path)})
    assert again.exit_code == 0, again.output
    assert "Updated the demo database" in ANSI.sub("", again.output)


def test_cli_reports_failures_without_a_traceback(tmp_path: Path) -> None:
    path = tmp_path / "demo.db"
    path.write_text("not a database", encoding="utf-8")
    result = runner.invoke(app, ["db", "seed-demo"], env={"RAG__SQL_TOOL__DB_PATH": str(path)})
    output = ANSI.sub("", result.output)
    assert result.exit_code == 1
    assert "not a database" in output
    assert "Traceback" not in output


def test_cli_reports_invalid_settings() -> None:
    result = runner.invoke(app, ["db", "seed-demo"], env={"RAG__SQL_TOOL__MAX_ROWS": "0"})
    output = ANSI.sub("", result.output)
    assert result.exit_code == 1
    assert "sql_tool.max_rows" in output


def test_seed_demo_is_no_longer_a_stub() -> None:
    result = runner.invoke(app, ["db", "seed-demo", "--help"])
    output = ANSI.sub("", result.output)
    assert result.exit_code == 0
    assert "planned in Task" not in output
    assert "seed-demo" in output
