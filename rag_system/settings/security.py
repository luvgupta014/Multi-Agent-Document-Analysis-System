"""API key and the prompt-injection filter. Owner in Wave 1: Task 4."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import SecretStr

from rag_system.settings.base import EnvAlias, SettingsSection


class SecuritySettings(SettingsSection):
    """Who may call the API, and what happens to suspicious passages."""

    api_key: Annotated[SecretStr | None, EnvAlias("API_KEY")] = None
    """Value clients send in the X-API-Key header. Unset: no authentication."""

    prompt_injection_filter: bool = True
    """Check retrieved passages for instructions aimed at the model."""

    injection_filter_mode: Literal["drop", "redact"] = "drop"
    """drop removes a flagged passage; redact removes only the flagged lines."""
