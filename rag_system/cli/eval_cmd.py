"""`rag eval`: measure retrieval and agent quality. Owners: Task 5, then Task 18."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer(help="Measure retrieval and agent quality.", no_args_is_help=True)


@app.command("retrieval", context_settings=STUB_CONTEXT)
def retrieval() -> None:
    """Retrieval metrics and the CI quality gate (planned in Task 5)."""
    planned("eval retrieval", 5)


@app.command("agent", context_settings=STUB_CONTEXT)
def agent() -> None:
    """Answer quality, tool choice and cost (planned in Task 18)."""
    planned("eval agent", 18)
