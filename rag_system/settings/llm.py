"""Chat model provider, model and keys. Owner in Wave 1: Task 13.

The legacy factory (``rag_system/llm/factory.py``) reads every field below. Keep them,
with the same meaning, until Task 17 removes that factory.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, SecretStr

from rag_system.settings.base import EnvAlias, SettingsSection


class LLMSettings(SettingsSection):
    """Which chat model answers questions."""

    provider: Literal["gemini", "openai", "ollama"] = "gemini"
    """Chat model provider. Set model_name too when you change it."""

    model_name: str = "gemini-3-flash-preview"
    """Model ID at the provider."""

    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    """Sampling temperature: 0 is most repeatable."""

    max_tokens: int = Field(default=2048, ge=1)
    """Longest answer, in tokens."""

    base_url: str | None = None
    """Endpoint for Ollama or an OpenAI-compatible server. Unset: the provider's default."""

    gemini_api_key: Annotated[SecretStr | None, EnvAlias("GEMINI_API_KEY")] = None
    """Gemini API key."""

    openai_api_key: Annotated[SecretStr | None, EnvAlias("OPENAI_API_KEY")] = None
    """OpenAI (or compatible) API key."""
