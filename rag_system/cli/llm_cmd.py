"""`rag llm`: check the chat models. Owner: Task 13."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer(help="Check the configured chat models.", no_args_is_help=True)


@app.command("ping", context_settings=STUB_CONTEXT)
def ping() -> None:
    """Send one short prompt to each configured model (planned in Task 13)."""
    planned("llm ping", 13)
