"""Run the golden set against one or more retrieval setups and score the rankings."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from rag_system.evaluation.corpus import Corpus
from rag_system.evaluation.errors import EvalInputError
from rag_system.evaluation.evidence import Chunk, relevant_chunk_ids
from rag_system.evaluation.golden import GoldenQuestion, GoldenSet, file_sha256
from rag_system.evaluation.matrix import Setup, apply_setup
from rag_system.evaluation.metrics import (
    Spread,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    spread,
)
from rag_system.settings import Settings
from rag_system.settings.retrieval import RetrievalSettings

K_VALUES = (1, 3, 5, 10)
"""Recall is reported at these cutoffs. Every question retrieves the top ``K_VALUES[-1]``."""
WARMUP_QUERY = "warm-up query, not timed"


class Searcher(Protocol):
    """Anything with the retriever's search method, such as ``HybridRetriever``."""

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]: ...


class QuestionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    answerable: bool
    source: str | None
    relevant_in_index: int
    """How many chunks of the index are evidence for the question."""
    first_relevant_rank: int | None
    """1-based rank of the first relevant result in the top 10; None if there is none."""
    retrieved: list[str]
    best_similarity: float
    """Highest cosine similarity among the results: the score a "not found" threshold uses."""
    latency_ms: float


class SetupResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    config: dict[str, Any]
    config_hash: str
    metrics: dict[str, float]
    latency_ms: dict[str, float]
    best_similarity: dict[str, Spread]
    n_answerable: int
    n_unanswerable: int
    unlabelled: list[str]
    """Answerable questions whose quotes no chunk contains; they count as misses."""
    per_source: dict[str, dict[str, float]]
    index_chunks: int
    index_build_seconds: float | None = None
    questions: list[QuestionResult]


class RunResult(BaseModel):
    """Everything one ``rag eval retrieval`` run measured, as saved to results.json."""

    model_config = ConfigDict(frozen=True)

    created: str
    git_commit: str
    git_dirty: bool
    k_values: list[int]
    golden: dict[str, Any]
    corpus: dict[str, Any]
    setups: list[SetupResult]


def config_snapshot(settings: Settings) -> dict[str, Any]:
    """The settings sections that change what retrieval returns."""
    return {
        section: getattr(settings, section).model_dump(mode="json")
        for section in ("embedding", "chunking", "retrieval")
    }


def config_hash(config: Mapping[str, Any]) -> str:
    """First 12 hex characters of the SHA-256 of ``config`` as canonical JSON."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def run_setup(
    name: str,
    searcher: Searcher,
    questions: Sequence[GoldenQuestion],
    chunks: Sequence[Chunk],
    *,
    config: Mapping[str, Any],
    index_build_seconds: float | None = None,
) -> SetupResult:
    """Search every question once and score the ranking against the evidence labels."""
    if not any(q.answerable for q in questions):
        raise EvalInputError("the golden set has no answerable questions")
    top_k = K_VALUES[-1]
    searcher.search(WARMUP_QUERY, top_k=top_k)  # first call pays one-off costs

    results: list[QuestionResult] = []
    relevance: dict[str, list[bool]] = {}
    for question in questions:
        relevant = relevant_chunk_ids(question, chunks)
        started = time.perf_counter()
        hits = searcher.search(question.question, top_k=top_k)[:top_k]
        elapsed_ms = (time.perf_counter() - started) * 1000
        retrieved = [str(hit["id"]) for hit in hits]
        flags = [chunk_id in relevant for chunk_id in retrieved]
        relevance[question.id] = flags
        results.append(
            QuestionResult(
                id=question.id,
                question=question.question,
                answerable=question.answerable,
                source=question.source,
                relevant_in_index=len(relevant),
                first_relevant_rank=flags.index(True) + 1 if any(flags) else None,
                retrieved=retrieved,
                best_similarity=round(
                    max((float(hit.get("similarity", 0.0)) for hit in hits), default=0.0), 4
                ),
                latency_ms=round(elapsed_ms, 3),
            )
        )

    answerable = [r for r in results if r.answerable]
    latencies = [r.latency_ms for r in results]
    return SetupResult(
        name=name,
        config=dict(config),
        config_hash=config_hash(config),
        metrics=_metrics(answerable, relevance),
        latency_ms={
            "p50": round(percentile(latencies, 50), 3),
            "p95": round(percentile(latencies, 95), 3),
        },
        best_similarity={
            "answerable": spread([r.best_similarity for r in answerable]),
            "unanswerable": spread([r.best_similarity for r in results if not r.answerable]),
        },
        n_answerable=len(answerable),
        n_unanswerable=len(results) - len(answerable),
        unlabelled=[r.id for r in answerable if r.relevant_in_index == 0],
        per_source=_per_source(answerable, relevance),
        index_chunks=len(chunks),
        index_build_seconds=index_build_seconds,
        questions=results,
    )


def _metrics(
    answerable: Sequence[QuestionResult], relevance: Mapping[str, list[bool]]
) -> dict[str, float]:
    metrics = {
        f"recall@{k}": mean([recall_at_k(relevance[r.id], k) for r in answerable]) for k in K_VALUES
    }
    metrics["mrr"] = mean([reciprocal_rank(relevance[r.id]) for r in answerable])
    metrics["ndcg@10"] = mean(
        [ndcg_at_k(relevance[r.id], r.relevant_in_index, 10) for r in answerable]
    )
    return {name: round(value, 4) for name, value in metrics.items()}


def _per_source(
    answerable: Sequence[QuestionResult], relevance: Mapping[str, list[bool]]
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[QuestionResult]] = defaultdict(list)
    for result in answerable:
        groups[str(result.source)].append(result)
    return {
        source: {
            "n": len(group),
            "recall@5": round(mean([recall_at_k(relevance[r.id], 5) for r in group]), 4),
            "mrr": round(mean([reciprocal_rank(relevance[r.id]) for r in group]), 4),
        }
        for source, group in sorted(groups.items())
    }


class Index(Protocol):
    """What ``evaluate`` needs from an index (``rag_system.evaluation.index.EvalIndex``)."""

    @property
    def chunks(self) -> tuple[Chunk, ...]: ...

    @property
    def build_seconds(self) -> float: ...

    def retriever(self, retrieval: RetrievalSettings) -> Searcher: ...


IndexFactory = Callable[[Corpus, Settings], AbstractContextManager[Index]]


def _default_index_factory(corpus: Corpus, settings: Settings) -> AbstractContextManager[Index]:
    from rag_system.evaluation.index import build_index  # loads Chroma and the model

    return build_index(corpus, settings.embedding, settings.chunking)


def evaluate(
    settings: Settings,
    golden: GoldenSet,
    golden_path: Path,
    corpus: Corpus,
    setups: Sequence[Setup],
    *,
    git_commit: str,
    git_dirty: bool,
    index_factory: IndexFactory = _default_index_factory,
) -> RunResult:
    """Run every setup. Setups with the same embedding and chunking share one index."""
    configured = [(setup, apply_setup(settings, setup)) for setup in setups]
    results: list[SetupResult] = []
    with ExitStack() as stack:
        indexes: dict[str, Index] = {}
        for setup, setup_settings in configured:
            snapshot = config_snapshot(setup_settings)
            key = config_hash(
                {"embedding": snapshot["embedding"], "chunking": snapshot["chunking"]}
            )
            if key not in indexes:
                indexes[key] = stack.enter_context(index_factory(corpus, setup_settings))
            index = indexes[key]
            results.append(
                run_setup(
                    setup.name,
                    index.retriever(setup_settings.retrieval),
                    golden.questions,
                    index.chunks,
                    config=snapshot,
                    index_build_seconds=round(index.build_seconds, 2),
                )
            )
    return RunResult(
        created=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=git_commit,
        git_dirty=git_dirty,
        k_values=list(K_VALUES),
        golden={
            "path": golden_path.as_posix(),
            "sha256": file_sha256(golden_path),
            "questions": len(golden.questions),
        },
        corpus={
            "path": corpus.path.as_posix(),
            "sha256": corpus.sha256,
            "files": [f.listed_as for f in corpus.files],
        },
        setups=results,
    )


def iter_misses(result: SetupResult, k: int = 5) -> Iterator[QuestionResult]:
    """Answerable questions with no relevant result in the top ``k``."""
    for question in result.questions:
        if question.answerable and (question.first_relevant_rank or k + 1) > k:
            yield question
