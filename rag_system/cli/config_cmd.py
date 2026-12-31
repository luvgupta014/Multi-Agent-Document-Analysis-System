"""`rag config`: inspect the settings."""

from __future__ import annotations

import typer
import yaml
from pydantic_settings import SettingsError

from rag_system.settings import get_settings

app = typer.Typer(help="Inspect the settings.", no_args_is_help=True)


@app.command("show")
def show() -> None:
    """Print the effective settings as YAML. Secrets are masked."""
    try:
        settings = get_settings()
    except SettingsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None

    typer.echo(
        "# Effective settings. Each value comes from the environment, .env, config.yaml\n"
        "# or the default, in that order. Secrets show as '**********' when set."
    )
    typer.echo(yaml.safe_dump(settings.model_dump(mode="json"), sort_keys=False), nl=False)
