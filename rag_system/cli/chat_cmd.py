"""`rag chat`: ask the agent from the terminal. Owner: Task 14."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer()


@app.command("chat", context_settings=STUB_CONTEXT)
def chat() -> None:
    """Ask the LangGraph agent a question (planned in Task 14)."""
    planned("chat", 14)
