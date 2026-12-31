"""How documents are cut into passages. Owner in Wave 2: Task 6."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from rag_system.settings.base import EnvAlias, SettingsSection


class ChunkingSettings(SettingsSection):
    """Chunk size and splitting strategy."""

    strategy: Literal["recursive", "sentence_aware"] = "recursive"
    """recursive splits on paragraphs, then sentences; sentence_aware on sentences only."""

    chunk_size: Annotated[int, EnvAlias("KB_CHUNK_SIZE"), Field(ge=1)] = 500
    """Target chunk length, in characters."""
