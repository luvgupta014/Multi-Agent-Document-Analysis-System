"""The `[sql_tool]` settings section (`rag_system/settings/sql_tool.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from rag_system.settings import get_settings
from rag_system.settings.sql_tool import SQLToolSettings


def test_defaults() -> None:
    section = SQLToolSettings()
    assert section.db_path == Path("data/sample.db")
    assert section.timeout_seconds == 2.0
    assert section.max_rows == 100
    assert section.max_cell_chars == 500


def test_defaults_reach_the_root_settings() -> None:
    assert get_settings().sql_tool == SQLToolSettings()


def test_values_come_from_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAG__SQL_TOOL__DB_PATH", str(tmp_path / "other.db"))
    monkeypatch.setenv("RAG__SQL_TOOL__TIMEOUT_SECONDS", "0.5")
    monkeypatch.setenv("RAG__SQL_TOOL__MAX_ROWS", "20")
    monkeypatch.setenv("RAG__SQL_TOOL__MAX_CELL_CHARS", "80")
    section = get_settings().sql_tool
    assert section.db_path == tmp_path / "other.db"
    assert section.timeout_seconds == 0.5
    assert section.max_rows == 20
    assert section.max_cell_chars == 80


@pytest.mark.parametrize(
    "fields",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": 31},
        {"max_rows": 0},
        {"max_rows": 1001},
        {"max_cell_chars": 9},
        {"max_cell_chars": 10_001},
    ],
)
def test_out_of_range_values_are_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SQLToolSettings(**fields)


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SQLToolSettings(read_only=False)  # type: ignore[call-arg]
