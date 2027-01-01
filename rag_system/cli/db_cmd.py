"""`rag db`: databases. Owners: Task 11 (`seed-demo`), then Task 7 (`upgrade`)."""

from __future__ import annotations

import typer
from pydantic_settings import SettingsError

from rag_system.cli._planned import STUB_CONTEXT, planned
from rag_system.settings import get_settings

app = typer.Typer(help="Create and migrate databases.", no_args_is_help=True)


@app.command("upgrade", context_settings=STUB_CONTEXT)
def upgrade() -> None:
    """Apply database migrations (planned in Task 7)."""
    planned("db upgrade", 7)


@app.command("seed-demo")
def seed_demo() -> None:
    """Create the demo SQLite database that the SQL MCP server reads.

    The file is sql_tool.db_path (data/sample.db by default). Running it again is safe:
    the demo tables and rows are restored, and other tables and rows are kept.
    """
    from rag_system.tools.sql import SQLToolError, seed_demo_database

    try:
        path = get_settings().sql_tool.db_path
    except SettingsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None
    try:
        report = seed_demo_database(path)
    except SQLToolError as exc:
        typer.echo(f"rag db seed-demo: {exc}", err=True)
        raise typer.Exit(code=1) from None
    verb = "Created" if report.created else "Updated"
    tables = ", ".join(f"{table} ({count} rows)" for table, count in report.row_counts.items())
    typer.echo(f"{verb} the demo database at {report.path}: {tables}.")
