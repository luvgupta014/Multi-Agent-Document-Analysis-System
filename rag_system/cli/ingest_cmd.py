"""`rag ingest`: index documents. Owner: Task 6."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer()


@app.command("ingest", context_settings=STUB_CONTEXT)
def ingest() -> None:
    """Index files and folders into the vector store (planned in Task 6)."""
    planned("ingest", 6)
