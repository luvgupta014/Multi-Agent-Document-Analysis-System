"""Running one setup over the golden set, with a scripted searcher instead of Chroma.

Metrics are stored rounded to 4 decimals, so comparisons allow 1e-4.
"""

from __future__ import annotations

from typing import Any

import pytest

from rag_system.evaluation.evidence import Chunk
from rag_system.evaluation.golden import GoldenQuestion
from rag_system.evaluation.runner import K_VALUES, run_setup

CHUNKS = (
    Chunk(
        id="a:0", text="Solar panels convert sunlight directly into electricity.", filename="a.txt"
    ),
    Chunk(id="a:1", text="Wind turbines convert kinetic energy.", filename="a.txt"),
    Chunk(id="b:0", text="The churn model has an AUC-ROC: 0.89 in Q3.", filename="b.txt"),
    Chunk(id="b:1", text="Total: $18,300/month", filename="b.txt"),
)

QUESTIONS = (
    GoldenQuestion(
        id="solar",
        question="How do solar panels work?",
        answer="Sunlight.",
        source="a.txt",
        evidence=("convert sunlight directly",),
    ),
    GoldenQuestion(
        id="auc",
        question="What is the AUC-ROC?",
        answer="0.89",
        source="b.txt",
        evidence=("AUC-ROC: 0.89",),
    ),
    GoldenQuestion(
        id="q1-auc",
        question="What was the AUC-ROC in Q1?",
        answerable=False,
        note="Only Q3 is reported.",
    ),
)


class ScriptedSearcher:
    """Returns a fixed ranking per question and records every call."""

    def __init__(self, rankings: dict[str, list[tuple[str, float]]]) -> None:
        self.rankings = rankings
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        self.calls.append((query, top_k))
        ranking = self.rankings.get(query, [])
        return [{"id": cid, "similarity": sim, "content": ""} for cid, sim in ranking][:top_k]


def _searcher() -> ScriptedSearcher:
    return ScriptedSearcher(
        {
            "How do solar panels work?": [("a:0", 0.71), ("a:1", 0.40)],
            "What is the AUC-ROC?": [("a:1", 0.35), ("b:1", 0.30), ("b:0", 0.62)],
            "What was the AUC-ROC in Q1?": [("b:0", 0.55), ("b:1", 0.20)],
        }
    )


def test_metrics_average_over_answerable_questions_only() -> None:
    result = run_setup("fake", _searcher(), QUESTIONS, CHUNKS, config={})

    assert result.n_answerable == 2
    assert result.n_unanswerable == 1
    assert result.metrics["recall@1"] == pytest.approx(0.5)
    assert result.metrics["recall@3"] == pytest.approx(1.0)
    assert result.metrics["recall@5"] == pytest.approx(1.0)
    assert result.metrics["recall@10"] == pytest.approx(1.0)
    assert result.metrics["mrr"] == pytest.approx((1 + 1 / 3) / 2, abs=1e-4)
    assert set(result.metrics) == {f"recall@{k}" for k in K_VALUES} | {"mrr", "ndcg@10"}


def test_every_question_searches_the_top_10() -> None:
    searcher = _searcher()

    run_setup("fake", searcher, QUESTIONS, CHUNKS, config={})

    asked = [call for call in searcher.calls if call[0] in {q.question for q in QUESTIONS}]
    assert K_VALUES[-1] == 10
    assert all(top_k == 10 for _, top_k in asked)
    assert len({query for query, _ in asked}) == 3


def test_per_question_detail_records_rank_and_best_similarity() -> None:
    result = run_setup("fake", _searcher(), QUESTIONS, CHUNKS, config={})
    by_id = {q.id: q for q in result.questions}

    assert by_id["solar"].first_relevant_rank == 1
    assert by_id["auc"].first_relevant_rank == 3
    assert by_id["auc"].best_similarity == pytest.approx(0.62)
    assert by_id["q1-auc"].first_relevant_rank is None
    assert by_id["auc"].retrieved == ["a:1", "b:1", "b:0"]
    assert all(q.latency_ms >= 0 for q in result.questions)


def test_top_score_spread_is_split_by_answerability() -> None:
    result = run_setup("fake", _searcher(), QUESTIONS, CHUNKS, config={})

    answerable = result.best_similarity["answerable"]
    unanswerable = result.best_similarity["unanswerable"]
    assert answerable.n == 2
    assert answerable.min == pytest.approx(0.62)
    assert answerable.max == pytest.approx(0.71)
    assert unanswerable.n == 1
    assert unanswerable.median == pytest.approx(0.55)


def test_latency_percentiles_are_reported() -> None:
    result = run_setup("fake", _searcher(), QUESTIONS, CHUNKS, config={})

    assert 0 <= result.latency_ms["p50"] <= result.latency_ms["p95"]


def test_answerable_question_without_a_relevant_chunk_is_flagged_and_counts_as_a_miss() -> None:
    lost = GoldenQuestion(
        id="lost",
        question="Where is it?",
        answer="Nowhere.",
        source="a.txt",
        evidence=("a quote no chunk contains",),
    )

    result = run_setup("fake", _searcher(), (*QUESTIONS, lost), CHUNKS, config={})

    assert result.unlabelled == ["lost"]
    assert result.n_answerable == 3
    assert result.metrics["recall@10"] == pytest.approx(2 / 3, abs=1e-4)


def test_per_source_breakdown() -> None:
    result = run_setup("fake", _searcher(), QUESTIONS, CHUNKS, config={})

    assert result.per_source["a.txt"]["n"] == 1
    assert result.per_source["b.txt"]["mrr"] == pytest.approx(1 / 3, abs=1e-4)


def test_config_hash_is_stable_and_depends_on_the_config() -> None:
    one = run_setup("x", _searcher(), QUESTIONS, CHUNKS, config={"retrieval": {"hybrid": True}})
    same = run_setup("y", _searcher(), QUESTIONS, CHUNKS, config={"retrieval": {"hybrid": True}})
    other = run_setup("x", _searcher(), QUESTIONS, CHUNKS, config={"retrieval": {"hybrid": False}})

    assert one.config_hash == same.config_hash
    assert one.config_hash != other.config_hash


def test_a_golden_set_without_answerable_questions_is_an_error() -> None:
    from rag_system.evaluation.errors import EvalInputError

    with pytest.raises(EvalInputError, match="answerable"):
        run_setup("fake", _searcher(), QUESTIONS[2:], CHUNKS, config={})
