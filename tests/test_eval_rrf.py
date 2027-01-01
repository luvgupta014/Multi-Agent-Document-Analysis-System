"""RRF ties are broken by ID, so the fused order never depends on input order."""

from __future__ import annotations

from rag_system.knowledge_base.retriever import reciprocal_rank_fusion


def test_equal_scores_are_ordered_by_id() -> None:
    # "a" and "b" swap places between the lists, so their RRF scores are equal.
    first = reciprocal_rank_fusion([["b", "a"], ["a", "b"]])
    second = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])

    assert [doc_id for doc_id, _ in first] == ["a", "b"]
    assert first == second


def test_scores_still_come_first() -> None:
    fused = reciprocal_rank_fusion([["z", "a", "m"], ["z", "m", "a"], ["m"]])

    assert [doc_id for doc_id, _ in fused] == ["m", "z", "a"]
