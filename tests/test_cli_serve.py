"""`rag serve api` and `rag serve mcp`, plus the MCP package conventions.

No server is started: uvicorn and the MCP `run()` functions are replaced with recorders.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from typer.testing import CliRunner

from rag_system.cli import app, serve_cmd

ROOT = Path(__file__).resolve().parent.parent
# Rich adds color codes when it detects GitHub Actions, even without a terminal.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
runner = CliRunner()


@pytest.fixture
def uvicorn_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    import uvicorn

    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    return calls


@pytest.fixture
def fake_mcp_server(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """A server module named `fake`, as if it lived in rag_system/mcp_servers/fake.py."""
    calls: list[dict[str, Any]] = []
    module = ModuleType("rag_system.mcp_servers.fake")

    def run(transport: str = "stdio", host: str = "127.0.0.1", port: int = 8000) -> None:
        calls.append({"transport": transport, "host": host, "port": port})

    module.run = run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rag_system.mcp_servers.fake", module)
    monkeypatch.setattr(serve_cmd, "available_mcp_servers", lambda: ["fake"])
    return calls


def test_serve_api_uses_settings_by_default(uvicorn_calls: list[Any]) -> None:
    result = runner.invoke(app, ["serve", "api"])

    assert result.exit_code == 0, result.output
    args, kwargs = uvicorn_calls[0]
    assert args == ("rag_system.api.app:app",)
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 8002


def test_serve_api_reads_port_from_environment(uvicorn_calls: list[Any]) -> None:
    result = runner.invoke(app, ["serve", "api"], env={"RAG__API__PORT": "9004"})

    assert result.exit_code == 0, result.output
    assert uvicorn_calls[0][1]["port"] == 9004


def test_serve_api_options_win(uvicorn_calls: list[Any]) -> None:
    result = runner.invoke(
        app,
        ["serve", "api", "--host", "0.0.0.0", "--port", "9104"],
        env={"RAG__API__PORT": "9004"},
    )

    assert result.exit_code == 0, result.output
    assert uvicorn_calls[0][1]["host"] == "0.0.0.0"
    assert uvicorn_calls[0][1]["port"] == 9104


def test_serve_mcp_runs_the_named_server(fake_mcp_server: list[dict[str, Any]]) -> None:
    result = runner.invoke(
        app, ["serve", "mcp", "fake", "--transport", "http", "--host", "0.0.0.0", "--port", "9011"]
    )

    assert result.exit_code == 0, result.output
    assert fake_mcp_server == [{"transport": "http", "host": "0.0.0.0", "port": 9011}]


def test_serve_mcp_defaults_to_stdio(fake_mcp_server: list[dict[str, Any]]) -> None:
    result = runner.invoke(app, ["serve", "mcp", "fake"])

    assert result.exit_code == 0, result.output
    assert fake_mcp_server == [{"transport": "stdio", "host": "127.0.0.1", "port": 8000}]


def test_serve_mcp_rejects_unknown_transport(fake_mcp_server: list[dict[str, Any]]) -> None:
    result = runner.invoke(app, ["serve", "mcp", "fake", "--transport", "tcp"])

    assert result.exit_code == 2
    assert fake_mcp_server == []


@pytest.mark.parametrize("name", ["nope", "os", "../sql", "fake.sub", "__init__"])
def test_serve_mcp_unknown_name_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch, fake_mcp_server: list[dict[str, Any]], name: str
) -> None:
    imported: list[str] = []
    monkeypatch.setattr(importlib, "import_module", imported.append)

    result = runner.invoke(app, ["serve", "mcp", name])
    output = ANSI.sub("", result.output)

    assert result.exit_code == 2
    assert "unknown MCP server" in output
    assert "Available: fake" in output
    assert "Traceback" not in output
    assert imported == []  # nothing outside the list is ever imported


def test_available_servers_skip_private_modules() -> None:
    names = serve_cmd.available_mcp_servers()

    assert names == sorted(names)
    assert all(not name.startswith("_") for name in names)


@pytest.mark.parametrize("name", serve_cmd.available_mcp_servers())
def test_every_mcp_server_follows_the_convention(name: str) -> None:
    module = importlib.import_module(f"rag_system.mcp_servers.{name}")

    assert callable(getattr(module, "build_server", None)), f"{name}.py needs build_server()"
    assert callable(getattr(module, "run", None)), f"{name}.py needs run()"


def test_tool_logic_has_no_mcp_imports() -> None:
    mcp_import = re.compile(r"^\s*(from|import)\s+mcp\b", re.MULTILINE)
    offenders = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "rag_system" / "tools").rglob("*.py")
        if mcp_import.search(path.read_text(encoding="utf-8"))
    ]

    assert not offenders, "rag_system/tools/ holds plain logic; MCP code goes in mcp_servers/"
