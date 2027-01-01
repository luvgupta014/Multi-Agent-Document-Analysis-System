"""Web search MCP server settings. Owner in Wave 1: Task 12."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, SecretStr

from rag_system.settings.base import EnvAlias, SettingsSection


class WebSearchSettings(SettingsSection):
    """How the ``web_search`` tool searches: provider key, time limit, result cap and cache."""

    tavily_api_key: Annotated[SecretStr | None, EnvAlias("TAVILY_API_KEY")] = None
    """Tavily API key (free plan at https://app.tavily.com). Unset: search with ddgs."""

    timeout_seconds: int = Field(default=10, ge=1, le=60)
    """Time limit for one search, in seconds, for Tavily and for ddgs."""

    max_results: int = Field(default=10, ge=1, le=20)
    """Most results one search may return. Tavily allows up to 20."""

    cache_ttl_seconds: int = Field(default=3600, ge=0)
    """How long a search result stays in the in-memory cache. 0 turns the cache off."""

    cache_max_entries: int = Field(default=256, ge=1)
    """Most searches kept in the cache; the least recently used is dropped first."""
