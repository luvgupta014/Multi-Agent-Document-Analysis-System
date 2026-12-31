"""Typed, validated settings for the whole project. Only the integrator edits this file.

Use them like this::

    from rag_system.settings import get_settings

    top_k = get_settings().retrieval.top_k

Each value comes from the first of these sources that sets it:

1. an environment variable named ``RAG__<SECTION>__<FIELD>``, e.g. ``RAG__RETRIEVAL__TOP_K``
2. an environment variable with a legacy name that the field lists with ``EnvAlias``,
   e.g. ``GEMINI_API_KEY`` or ``KB_CHUNK_SIZE``
3. the same two kinds of names in ``.env``
4. ``config.yaml``
5. the default in ``rag_system/settings/<section>.py``

``.env`` and ``config.yaml`` are read from the current working directory. Empty values
count as unset. Secrets (``SecretStr`` fields) are never read from ``config.yaml``.

Each section is its own module, so tasks that run in parallel edit different files.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic import Field, ValidationError
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
)

from rag_system.settings.agent import AgentSettings
from rag_system.settings.api import APISettings
from rag_system.settings.base import env_aliases, is_secret, secret_value
from rag_system.settings.chunking import ChunkingSettings
from rag_system.settings.embedding import EmbeddingSettings
from rag_system.settings.evaluation import EvaluationSettings
from rag_system.settings.legacy import LegacySettings
from rag_system.settings.llm import LLMSettings
from rag_system.settings.observability import ObservabilitySettings
from rag_system.settings.retrieval import RetrievalSettings
from rag_system.settings.security import SecuritySettings
from rag_system.settings.sources import ConfigYamlSource, EnvAliasSource, iter_section_fields
from rag_system.settings.sql_tool import SQLToolSettings
from rag_system.settings.storage import StorageSettings
from rag_system.settings.web_search import WebSearchSettings

__all__ = [
    "InvalidSettingsError",
    "Settings",
    "clear_settings_cache",
    "env_alias_names",
    "get_settings",
    "secret_field_paths",
    "secret_value",
]


class Settings(BaseSettings):
    """All settings, one attribute per section."""

    model_config = SettingsConfigDict(
        env_prefix="RAG__",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        env_file=".env",
        env_file_encoding="utf-8",
        # .env may hold variables for other tools; only names of known fields are read.
        dotenv_filtering="only_existing",
        yaml_file="config.yaml",
        yaml_file_encoding="utf-8",
        # Unknown sections (from config.yaml or keyword arguments) are errors.
        extra="forbid",
        frozen=True,
    )

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    api: APISettings = Field(default_factory=APISettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    sql_tool: SQLToolSettings = Field(default_factory=SQLToolSettings)
    web_search: WebSearchSettings = Field(default_factory=WebSearchSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    legacy: LegacySettings = Field(default_factory=LegacySettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        dotenv_variables = (
            dotenv_settings.env_vars if isinstance(dotenv_settings, DotEnvSettingsSource) else {}
        )
        return (
            init_settings,
            env_settings,
            EnvAliasSource(settings_cls, os.environ),
            dotenv_settings,
            EnvAliasSource(settings_cls, dotenv_variables),
            ConfigYamlSource(settings_cls),
        )


class InvalidSettingsError(SettingsError):
    """The settings failed validation. The message names fields but never their values."""

    def __init__(self, error: ValidationError) -> None:
        problems = [
            f"  {'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors(include_url=False, include_context=False, include_input=False)
        ]
        super().__init__("Invalid settings:\n" + "\n".join(problems))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The settings, loaded once per process. Raises ``InvalidSettingsError``."""
    try:
        return Settings()
    except ValidationError as exc:
        # pydantic's own message repeats the input values, which may include a secret.
        raise InvalidSettingsError(exc) from None


def clear_settings_cache() -> None:
    """Make the next ``get_settings()`` call load the settings again (for tests)."""
    get_settings.cache_clear()


def env_alias_names() -> set[str]:
    """Every legacy environment name that some field accepts."""
    return {alias for _, _, field in iter_section_fields(Settings) for alias in env_aliases(field)}


def secret_field_paths() -> list[str]:
    """``"section.field"`` for every secret, in declaration order."""
    return [
        f"{section}.{name}"
        for section, name, field in iter_section_fields(Settings)
        if is_secret(field)
    ]
