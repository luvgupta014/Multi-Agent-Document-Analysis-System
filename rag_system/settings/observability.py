"""Logging and tracing. Owner in Wave 7: Task 23."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import SecretStr, field_validator

from rag_system.settings.base import EnvAlias, SettingsSection

LogLevel = Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"]


class ObservabilitySettings(SettingsSection):
    """Log files and optional Langfuse tracing."""

    log_level: Annotated[LogLevel, EnvAlias("LOG_LEVEL")] = "INFO"
    """Lowest level printed to the console. Log files always keep DEBUG and above."""

    log_dir: Annotated[Path, EnvAlias("LOG_DIR")] = Path("logs")
    """Folder for log files, relative to the working directory."""

    log_rotation: str = "10 MB"
    """Start a new log file at this size (any loguru rotation value)."""

    log_retention: str = "7 days"
    """Delete rotated log files older than this (error logs keep 30 days)."""

    json_logs: bool = False
    """Write log files as JSON lines."""

    tracing_enabled: bool = True
    """Send traces to Langfuse. Tracing only starts when both keys are set."""

    langfuse_public_key: Annotated[SecretStr | None, EnvAlias("LANGFUSE_PUBLIC_KEY")] = None
    """Langfuse public key."""

    langfuse_secret_key: Annotated[SecretStr | None, EnvAlias("LANGFUSE_SECRET_KEY")] = None
    """Langfuse secret key."""

    langfuse_host: Annotated[str, EnvAlias("LANGFUSE_HOST")] = "https://cloud.langfuse.com"
    """Langfuse server URL."""

    @field_validator("log_level", mode="before")
    @classmethod
    def _uppercase_level(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value
