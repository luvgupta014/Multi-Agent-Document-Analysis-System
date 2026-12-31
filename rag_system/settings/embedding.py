"""Embedding model. Owner in Wave 2: Task 8."""

from __future__ import annotations

from typing import Annotated

from rag_system.settings.base import EnvAlias, SettingsSection


class EmbeddingSettings(SettingsSection):
    """The model that turns text into vectors."""

    model_name: Annotated[str, EnvAlias("EMBEDDING_MODEL")] = "all-MiniLM-L6-v2"
    """Sentence-transformers model ID. Changing it needs a re-index."""
