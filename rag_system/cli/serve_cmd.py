"""`rag serve`: run the REST API or an MCP tool server."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Annotated, Literal

import typer

from rag_system.settings import get_settings

API_APP = "rag_system.api.app:app"
MCP_PACKAGE = "rag_system.mcp_servers"

app = typer.Typer(help="Run the REST API or an MCP tool server.", no_args_is_help=True)


@app.command("api")
def api(
    host: Annotated[
        str | None, typer.Option(help="Interface to listen on. Default: api.host.")
    ] = None,
    port: Annotated[
        int | None, typer.Option(ge=1, le=65535, help="Port. Default: api.port.")
    ] = None,
) -> None:
    """Run the REST API with uvicorn."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        API_APP,
        host=settings.api.host if host is None else host,
        port=settings.api.port if port is None else port,
    )


def available_mcp_servers() -> list[str]:
    """Server modules in rag_system/mcp_servers/, such as "sql"."""
    package = importlib.import_module(MCP_PACKAGE)
    return sorted(
        module.name
        for module in pkgutil.iter_modules(package.__path__)
        if not module.ispkg and not module.name.startswith("_")
    )


@app.command("mcp")
def mcp(
    name: Annotated[str, typer.Argument(help="Server module in rag_system/mcp_servers/.")],
    transport: Annotated[
        Literal["stdio", "http"],
        typer.Option(help="stdio for a desktop client; http to serve over the network."),
    ] = "stdio",
    host: Annotated[str, typer.Option(help="Interface for --transport http.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(ge=1, le=65535, help="Port for --transport http.")] = 8000,
) -> None:
    """Run an MCP tool server: documents (Task 10), sql (Task 11) or web (Task 12)."""
    available = available_mcp_servers()
    # Only names from the list are imported, so NAME can't reach other modules.
    if name not in available:
        listed = ", ".join(available) if available else "none yet"
        raise typer.BadParameter(
            f"unknown MCP server {name!r}. Available: {listed}.", param_hint="NAME"
        )

    module = importlib.import_module(f"{MCP_PACKAGE}.{name}")
    run = getattr(module, "run", None)
    if not callable(run):
        typer.echo(f"{MCP_PACKAGE}.{name} has no run() function.", err=True)
        raise typer.Exit(code=1)
    run(transport=transport, host=host, port=port)
