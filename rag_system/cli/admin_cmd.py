"""`rag admin`: maintenance jobs. Owner: Task 21."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer(help="Maintenance jobs.", no_args_is_help=True)


@app.command("cleanup", context_settings=STUB_CONTEXT)
def cleanup() -> None:
    """Delete expired demo uploads and old chat history (planned in Task 21)."""
    planned("admin cleanup", 21)
