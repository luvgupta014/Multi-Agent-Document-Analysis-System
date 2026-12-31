"""Search settings. Owners: Task 10 (Wave 2) and Task 9 (Wave 3)."""

from __future__ import annotations

from pydantic import Field

from rag_system.settings.base import SettingsSection


class RetrievalSettings(SettingsSection):
    """How many passages to fetch and how to rank them."""

    top_k: int = Field(default=5, ge=1, le=50)
    """Passages returned per search."""

    similarity_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    """Below this best cosine similarity, the answer is "not found". Task 9 calibrates it."""

    hybrid: bool = True
    """Combine keyword search (BM25) with vector search using RRF."""

    rerank: bool = False
    """Re-order results with a cross-encoder: slower, sometimes more accurate."""

    rrf_k: int = Field(default=60, ge=1)
    """RRF constant: larger values give rank position less weight."""
