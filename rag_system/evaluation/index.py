"""A throwaway Chroma index of the corpus, built fresh for every evaluation run.

It lives in a new temp folder and is deleted afterwards, so the persistent index in
``chroma_db/`` (with the owner's uploads) is never read or written. Importing this module
loads Chroma and sentence-transformers, so import it only when a run starts.
"""

from __future__ import annotations

import gc
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from rag_system.evaluation.corpus import Corpus, chunks_from, load_documents
from rag_system.evaluation.errors import EvalError
from rag_system.evaluation.evidence import Chunk
from rag_system.knowledge_base.retriever import HybridRetriever
from rag_system.knowledge_base.vector_store import VectorStore
from rag_system.settings.chunking import ChunkingSettings
from rag_system.settings.embedding import EmbeddingSettings
from rag_system.settings.retrieval import RetrievalSettings

COLLECTION = "eval"
TEMP_PREFIX = "rag-eval-"


@dataclass(frozen=True)
class EvalIndex:
    store: VectorStore
    chunks: tuple[Chunk, ...]
    build_seconds: float
    """Time to load the embedding model and embed every chunk."""

    def retriever(self, retrieval: RetrievalSettings) -> HybridRetriever:
        """The project's retriever over this index, configured like ``retrieval``.

        ``HybridRetriever`` quietly falls back when BM25 or the reranker can't load. A
        comparison run would then report one setup under another's name, so stop instead.
        """
        retriever = HybridRetriever(
            self.store, hybrid=retrieval.hybrid, rerank=retrieval.rerank, rrf_k=retrieval.rrf_k
        )
        if retrieval.rerank and not retriever.rerank:
            raise EvalError(
                "the reranker could not be loaded (see the warning above); it downloads "
                "cross-encoder/ms-marco-MiniLM-L-6-v2 on first use"
            )
        if retrieval.hybrid and not retriever.hybrid:
            raise EvalError("keyword search is unavailable: rank_bm25 could not be imported")
        return retriever


@contextmanager
def build_index(
    corpus: Corpus, embedding: EmbeddingSettings, chunking: ChunkingSettings
) -> Iterator[EvalIndex]:
    """Chunk and embed ``corpus`` into a temp folder; delete the folder on exit."""
    documents = load_documents(corpus, chunking)
    folder = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
    store: VectorStore | None = None
    try:
        started = time.perf_counter()
        store = VectorStore(
            collection_name=COLLECTION,
            persist_dir=str(folder),
            model_name=embedding.model_name,
            similarity_threshold=0.0,
        )
        store.add_documents(documents)
        yield EvalIndex(
            store=store,
            chunks=tuple(chunks_from(documents)),
            build_seconds=time.perf_counter() - started,
        )
    finally:
        _remove(folder, store)


def _remove(folder: Path, store: VectorStore | None) -> None:
    # On Windows, Chroma keeps its files open until the client is closed.
    close = getattr(getattr(store, "client", None), "close", None)
    if callable(close):
        close()
    del store
    gc.collect()
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        logger.warning(f"Could not delete the temporary eval index at {folder}")
