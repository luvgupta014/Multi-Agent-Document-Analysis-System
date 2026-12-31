"""The REST API server. Owner in Wave 1: Task 4."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import Field, field_validator

from rag_system.settings.base import EnvAlias, SettingsSection

# scheme://host[:port], the form browsers send in the Origin header.
_ORIGIN = re.compile(r"^https?://[^/\s?#]+$")


class APISettings(SettingsSection):
    """Where the API listens, who may call it from a browser, and its limits."""

    host: str = "127.0.0.1"
    """Interface for `rag serve api`. Use 0.0.0.0 inside containers."""

    port: Annotated[int, EnvAlias("PORT", "MANAGER_API_PORT"), Field(ge=1, le=65535)] = 8002
    """Port for `rag serve api` and run_api.py. Hosting platforms such as Render set PORT."""

    rate_limit_per_minute: Annotated[int, EnvAlias("RATE_LIMIT_PER_MINUTE"), Field(ge=0)] = 60
    """Requests per minute for each API key, or for each client IP when the request has no
    valid key. 0 turns the limit off."""

    rate_limit_max_clients: int = Field(default=10_000, ge=1)
    """Most clients the rate limiter tracks at once. The least recently seen are forgotten
    first, so its memory stays bounded."""

    cors_origins: list[str] = Field(default_factory=list)
    """Browser origins (scheme://host[:port]) that may call the API from JavaScript, as a JSON
    list. Empty: none. The Streamlit UI calls the API from its server, so it needs no entry."""

    max_question_chars: int = Field(default=4000, ge=1)
    """Longest question accepted, in characters."""

    max_upload_mb: int = Field(default=10, ge=1, le=100)
    """Largest upload accepted, in MiB (1 MiB = 1,048,576 bytes)."""

    max_sessions: int = Field(default=500, ge=1)
    """Most conversations kept in memory. The least recently used is dropped first."""

    session_idle_minutes: int = Field(default=30, ge=1)
    """A conversation unused for this long is forgotten."""

    @field_validator("cors_origins")
    @classmethod
    def _origins_are_scheme_and_host(cls, origins: list[str]) -> list[str]:
        cleaned = []
        for origin in origins:
            origin = origin.strip().rstrip("/")
            if origin != "*" and not _ORIGIN.match(origin):
                raise ValueError(
                    "each origin is scheme://host[:port] with no path, "
                    "for example https://my-ui.example"
                )
            cleaned.append(origin)
        return cleaned

    @property
    def max_upload_bytes(self) -> int:
        """`max_upload_mb` in bytes."""
        return self.max_upload_mb * 1024 * 1024
