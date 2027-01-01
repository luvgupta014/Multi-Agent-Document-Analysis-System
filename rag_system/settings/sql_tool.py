"""SQL MCP server settings. Owner in Wave 1: Task 11."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from rag_system.settings.base import SettingsSection


class SQLToolSettings(SettingsSection):
    """Which SQLite file the SQL tools read, and the limits on each query."""

    db_path: Path = Path("data/sample.db")
    """SQLite file the SQL tools read, relative to the working directory. `rag db seed-demo`
    creates it; the server never does. The legacy SQL specialist uses the same file."""

    timeout_seconds: float = Field(default=2.0, gt=0, le=30)
    """Time limit for one tool call, in seconds. A query still running then is stopped."""

    max_rows: int = Field(default=100, ge=1, le=1000)
    """Most rows one query may return. run_select returns 50 unless asked for more."""

    max_cell_chars: int = Field(default=500, ge=10, le=10_000)
    """Longest text value returned. Longer values are cut and end with "…"."""
