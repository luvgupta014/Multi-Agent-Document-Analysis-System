"""Characterization tests for the Chroma-backed VectorStore.

A tiny fake embedding model replaces sentence-transformers, so these tests run
against a real Chroma index in a temp folder without downloading any model.
They pin today's behavior: results carry id, content, metadata, similarity and
distance; similarity = 1 - cosine distance; the threshold filters low scores.
"""

from __future__ import annotations

import numpy as np
import pytest

from rag_system.knowledge_base import vector_store as vs_module
from rag_system.knowledge_base.loader import Document
from rag_system.knowledge_base.vector_store import VectorStore

KEYWORDS = ("solar", "wind", "churn")


class FakeEmbeddingModel:
    """Maps each keyword to its own direction, plus a small shared component."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vec = np.array([float(k in lowered) for k in KEYWORDS] + [0.1])
            vectors.append(vec / np.linalg.norm(vec))
        return np.array(vectors)

    def get_sentence_embedding_dimension(self) -> int:
        return len(KEYWORDS) + 1


@pytest.fixture
def store_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(vs_module, "SentenceTransformer", FakeEmbeddingModel)

    def make(threshold: float = 0.0) -> VectorStore:
        store = VectorStore(
            collection_name="test_docs",
            persist_dir=str(tmp_path / "chroma"),
            model_name="fake-model",
            similarity_threshold=threshold,
        )
        store.add_documents(
            [
                Document("Solar panels convert sunlight.", {"id": "s1", "filename": "a.txt"}),
                Document("Wind turbines spin.", {"id": "w1", "filename": "b.txt"}),
                Document("The churn model has AUC 0.89.", {"id": "c1", "filename": "c.txt"}),
            ]
        )
        return store

    return make


def test_search_returns_best_match_first_with_all_fields(store_factory):
    store = store_factory()
    results = store.search("solar power", top_k=3)

    assert len(results) == 3
    best = results[0]
    assert best["id"] == "s1"
    assert best["content"] == "Solar panels convert sunlight."
    assert best["metadata"]["filename"] == "a.txt"
    assert best["similarity"] == pytest.approx(1.0, abs=1e-3)
    assert best["similarity"] == pytest.approx(1.0 - best["distance"], abs=1e-3)


def test_threshold_drops_low_similarity_results(store_factory):
    store = store_factory(threshold=0.5)
    results = store.search("solar power", top_k=3)

    assert [r["id"] for r in results] == ["s1"]


def test_add_is_an_upsert_and_stats_report_dimension(store_factory):
    store = store_factory()
    store.add_documents([Document("Solar farms, updated text.", {"id": "s1"})])

    stats = store.get_stats()
    assert stats["document_count"] == 3
    assert stats["embedding_dimension"] == len(KEYWORDS) + 1


def test_clear_empties_the_collection(store_factory):
    store = store_factory()
    store.clear()

    assert store.collection.count() == 0
    assert store.search("solar", top_k=3) == []
