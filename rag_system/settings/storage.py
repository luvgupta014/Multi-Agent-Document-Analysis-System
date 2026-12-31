"""Where indexed data lives. Owners: Task 7 (Wave 3) and Task 20 (Wave 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from rag_system.settings.base import EnvAlias, SettingsSection


class StorageSettings(SettingsSection):
    """The local Chroma vector index."""

    chroma_dir: Annotated[Path, EnvAlias("KB_PERSIST_DIR")] = Path("chroma_db")
    """Folder of the persistent Chroma index, relative to the working directory."""

    collection_name: Annotated[str, EnvAlias("SPECIALIST_COLLECTION")] = "climate_docs"
    """Chroma collection that holds the document chunks."""
