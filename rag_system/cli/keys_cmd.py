"""`rag keys`: API keys for tenants. Owner: Task 21."""

from __future__ import annotations

import typer

from rag_system.cli._planned import STUB_CONTEXT, planned

app = typer.Typer(help="Create, list and revoke API keys.", no_args_is_help=True)


@app.command("create", context_settings=STUB_CONTEXT)
def create() -> None:
    """Create an API key with daily limits (planned in Task 21)."""
    planned("keys create", 21)


@app.command("list", context_settings=STUB_CONTEXT)
def list_keys() -> None:
    """List API keys by prefix (planned in Task 21)."""
    planned("keys list", 21)


@app.command("revoke", context_settings=STUB_CONTEXT)
def revoke() -> None:
    """Revoke an API key (planned in Task 21)."""
    planned("keys revoke", 21)
