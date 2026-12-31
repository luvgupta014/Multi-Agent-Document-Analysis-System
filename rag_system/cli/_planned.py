"""Placeholders for commands that a later task builds. Only the integrator edits this.

A stub's docstring says "planned in Task N"; ``tests/test_cli_commands.py`` finds stubs
by that text. When you implement the command, replace the docstring and drop the
``context_settings`` so typos in options are caught again.
"""

from __future__ import annotations

from typing import Any, NoReturn

import typer

# A stub accepts any arguments, so `rag ingest docs --force` explains the plan instead of
# failing with a usage error.
STUB_CONTEXT: dict[str, Any] = {"allow_extra_args": True, "ignore_unknown_options": True}


def planned(command: str, task: int) -> NoReturn:
    """Say which task builds ``rag <command>`` and exit with code 2."""
    typer.echo(f"rag {command}: planned in Task {task}.", err=True)
    raise typer.Exit(code=2)
