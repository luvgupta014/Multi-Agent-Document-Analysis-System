"""The REST API server. Owner in Wave 1: Task 4."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from rag_system.settings.base import EnvAlias, SettingsSection


class APISettings(SettingsSection):
    """Where the API listens and how hard it may be called."""

    host: str = "127.0.0.1"
    """Interface for `rag serve api`. Use 0.0.0.0 inside containers."""

    port: Annotated[int, EnvAlias("PORT", "MANAGER_API_PORT"), Field(ge=1, le=65535)] = 8002
    """Port for `rag serve api` and run_api.py. Hosting platforms such as Render set PORT."""

    rate_limit_per_minute: Annotated[int, EnvAlias("RATE_LIMIT_PER_MINUTE"), Field(ge=0)] = 60
    """Requests per client IP per minute. 0 turns the limit off."""
