"""The ``rag`` command line tool. Only the integrator edits this file.

Every command module in this package exposes a ``typer.Typer`` object named ``app``:

- a group such as ``eval`` is registered with a name, so its commands become
  ``rag eval retrieval`` and ``rag eval agent``;
- a single command such as ``ingest`` is registered without a name, so it becomes
  ``rag ingest``.

Implement your command inside your module and keep the module's ``app``. Import heavy
libraries (Chroma, torch, LangGraph) inside the command function, so ``rag --help``
stays fast.
"""

from __future__ import annotations

import typer

from rag_system.cli import (
    admin_cmd,
    chat_cmd,
    config_cmd,
    db_cmd,
    eval_cmd,
    ingest_cmd,
    keys_cmd,
    llm_cmd,
    reindex_cmd,
    serve_cmd,
)

__all__ = ["app"]

app = typer.Typer(
    name="rag",
    help="Multi-agent RAG system: settings, servers, indexing and evaluation.",
    no_args_is_help=True,
    add_completion=False,
    # Tracebacks must not print local variables: they can hold API keys.
    pretty_exceptions_show_locals=False,
)

app.add_typer(config_cmd.app, name="config")
app.add_typer(serve_cmd.app, name="serve")
app.add_typer(ingest_cmd.app)
app.add_typer(reindex_cmd.app)
app.add_typer(eval_cmd.app, name="eval")
app.add_typer(db_cmd.app, name="db")
app.add_typer(llm_cmd.app, name="llm")
app.add_typer(chat_cmd.app)
app.add_typer(keys_cmd.app, name="keys")
app.add_typer(admin_cmd.app, name="admin")
