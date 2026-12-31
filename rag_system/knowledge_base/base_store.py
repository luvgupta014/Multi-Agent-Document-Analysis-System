"""
BaseVectorStore — the common interface every vector store backend must implement.

Currently only ChromaVectorStore is provided, but the abstraction makes it
trivial to swap in Qdrant, Pinecone, Weaviate, etc. in a future phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from rag_system.settings import Settings, get_settings

from .loader import Document


class BaseVectorStore(ABC):
    """Abstract base for vector store backends."""

    @abstractmethod
    def add_documents(self, documents: list[Document], batch_size: int = 100) -> None:
        """Embed and store *documents*."""

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: dict | None = None,
    ) -> list[dict]:
        """
        Return up to *top_k* chunks most relevant to *query*.

        Each result dict must contain at minimum:
            id (str), content (str), metadata (dict), similarity (float)
        """

    @abstractmethod
    def clear(self) -> None:
        """Delete all stored documents."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored documents."""

    @abstractmethod
    def get_stats(self) -> dict:
        """Return a dict of store statistics (name, count, etc.)."""


class ChromaVectorStore(BaseVectorStore):
    """
    Thin adapter that makes the existing VectorStore conform to BaseVectorStore.

    This keeps all the real ChromaDB logic in vector_store.py and avoids
    duplicating code — we just delegate every call.
    """

    def __init__(self, vector_store) -> None:
        """
        Args:
            vector_store: An instance of rag_system.knowledge_base.vector_store.VectorStore
        """
        self._store = vector_store

    def add_documents(self, documents: list[Document], batch_size: int = 100) -> None:
        self._store.add_documents(documents, batch_size=batch_size)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: dict | None = None,
    ) -> list[dict]:
        return self._store.search(query, top_k=top_k, filter_metadata=filter_metadata)

    def clear(self) -> None:
        self._store.clear()

    def count(self) -> int:
        return self._store.collection.count()

    def get_stats(self) -> dict:
        return self._store.get_stats()

    # Expose the underlying collection for tools that need raw ChromaDB access
    # (e.g. HybridRetriever._build_bm25_index)
    @property
    def collection(self):
        return self._store.collection


def create_vector_store(settings: Settings | None = None) -> ChromaVectorStore:
    """
    Build a ChromaVectorStore from the settings (default: get_settings()).

    Currently only Chroma is supported; the factory pattern means adding
    Qdrant/Pinecone later only requires a new branch here.
    """
    from .vector_store import VectorStore

    s = settings or get_settings()
    vs = VectorStore(
        collection_name=s.storage.collection_name,
        persist_dir=str(s.storage.chroma_dir),
        model_name=s.embedding.model_name,
        similarity_threshold=s.retrieval.similarity_threshold,
    )
    return ChromaVectorStore(vs)
