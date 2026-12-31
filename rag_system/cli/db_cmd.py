"""`rag db`: databases. Owners: Task 11 (`seed-demo`), then Task 7 (`upgrade`)."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer(help="Create and migrate databases.", no_args_is_help=True)


@app.command("upgrade", context_settings=STUB_CONTEXT)
def upgrade() -> None:
    """Apply database migrations (planned in Task 7)."""
    planned("db upgrade", 7)


@app.command("seed-demo", context_settings=STUB_CONTEXT)
def seed_demo() -> None:
    """Create the demo SQLite database for the SQL tool (planned in Task 11)."""
    planned("db seed-demo", 11)
