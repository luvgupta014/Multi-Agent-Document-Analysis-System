"""The `rag` command: every group is registered, stubs say which task builds them,
and `rag config show` prints the effective settings."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import typer
import yaml
from typer.testing import CliRunner

from rag_system.cli import app
from rag_system.settings import Settings

ROOT = Path(__file__).resolve().parent.parent
PLANNED = re.compile(r"planned in Task (\d+)")
# Rich adds color codes when it detects GitHub Actions, even without a terminal.
ANSI = re.compile(r"\x1b\[[0-9;]*m")

GROUPS = ["config", "serve", "ingest", "reindex", "eval", "db", "llm", "chat", "keys", "admin"]
COMMANDS = {
    "config show",
    "serve api",
    "serve mcp",
    "eval retrieval",
    "eval agent",
    "ingest",
    "reindex",
    "db upgrade",
    "db seed-demo",
    "llm ping",
    "chat",
    "keys create",
    "keys list",
    "keys revoke",
    "admin cleanup",
}

runner = CliRunner()


def _commands(command: Any, prefix: str = "") -> dict[str, Any]:
    """Every leaf command, keyed by its path such as "eval retrieval".

    Typer ships its own copy of Click, so groups are recognised by their `commands`.
    """
    subcommands = getattr(command, "commands", None)
    if not subcommands:
        return {prefix: command}
    found: dict[str, Any] = {}
    for name, sub in subcommands.items():
        found.update(_commands(sub, f"{prefix} {name}".strip()))
    return found


ALL_COMMANDS = _commands(typer.main.get_command(app))
STUBS = {path: cmd for path, cmd in ALL_COMMANDS.items() if PLANNED.search(cmd.help or "")}


def test_entry_point_is_registered() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["rag"] == "rag_system.cli:app"


def test_help_lists_every_group() -> None:
    result = runner.invoke(app, ["--help"])
    output = ANSI.sub("", result.output)

    assert result.exit_code == 0, output
    for group in GROUPS:
        assert re.search(rf"\b{group}\b", output), f"{group} missing from rag --help"


def test_every_planned_command_exists() -> None:
    assert set(ALL_COMMANDS) >= COMMANDS


@pytest.mark.parametrize("extra", [[], ["some-path", "--some-flag"]], ids=["bare", "with-args"])
@pytest.mark.parametrize("path", sorted(STUBS))
def test_stubs_exit_2_and_name_their_task(path: str, extra: list[str]) -> None:
    task = PLANNED.search(STUBS[path].help or "")
    assert task is not None

    result = runner.invoke(app, [*path.split(), *extra])

    assert result.exit_code == 2, result.output
    assert f"planned in Task {task.group(1)}" in ANSI.sub("", result.output)


def test_config_show_prints_yaml_with_every_section() -> None:
    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0, result.output
    shown = yaml.safe_load(result.stdout)
    assert set(shown) == set(Settings.model_fields)
    assert shown["retrieval"]["top_k"] == 5


def test_config_show_reflects_environment_override() -> None:
    # The Task 3 demo: set RAG__RETRIEVAL__TOP_K=8 and see the value change.
    result = runner.invoke(app, ["config", "show"], env={"RAG__RETRIEVAL__TOP_K": "8"})

    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.stdout)["retrieval"]["top_k"] == 8


def test_config_show_reports_invalid_settings_without_a_traceback() -> None:
    result = runner.invoke(app, ["config", "show"], env={"RAG__RETRIEVAL__TOP_K": "0"})

    output = ANSI.sub("", result.output)
    assert result.exit_code == 1
    assert "retrieval.top_k" in output
    assert "Traceback" not in output
