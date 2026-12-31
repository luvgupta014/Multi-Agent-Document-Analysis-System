"""`rag reindex`: rebuild the index with another embedding model. Owner: Task 8."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer()


@app.command("reindex", context_settings=STUB_CONTEXT)
def reindex() -> None:
    """Re-embed every chunk with the configured model (planned in Task 8)."""
    planned("reindex", 8)
