"""Metric functions: Recall@k, reciprocal rank, nDCG@k and percentiles.

`relevance` is the list of retrieved results in rank order, True where the
result is relevant.
"""

from __future__ import annotations

import math

import pytest

from rag_system.evaluation.metrics import (
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    spread,
)


class TestRecallAtK:
    def test_hit_within_k(self) -> None:
        assert recall_at_k([False, False, True], k=3) == 1.0

    def test_hit_after_k_is_a_miss(self) -> None:
        assert recall_at_k([False, False, True], k=2) == 0.0

    def test_empty_results_are_a_miss(self) -> None:
        assert recall_at_k([], k=5) == 0.0

    def test_k_larger_than_the_list(self) -> None:
        assert recall_at_k([True], k=10) == 1.0


class TestReciprocalRank:
    @pytest.mark.parametrize(
        ("relevance", "expected"),
        [
            ([True, False], 1.0),
            ([False, True], 0.5),
            ([False, False, True, True], 1 / 3),
            ([False, False], 0.0),
            ([], 0.0),
        ],
    )
    def test_first_relevant_rank_counts(self, relevance: list[bool], expected: float) -> None:
        assert reciprocal_rank(relevance) == pytest.approx(expected)


class TestNdcgAtK:
    def test_all_relevant_first_is_perfect(self) -> None:
        assert ndcg_at_k([True, True, False], n_relevant=2, k=10) == pytest.approx(1.0)

    def test_single_relevant_at_rank_2(self) -> None:
        assert ndcg_at_k([False, True], n_relevant=1, k=10) == pytest.approx(1 / math.log2(3))

    def test_missing_relevant_chunks_lower_the_score(self) -> None:
        # Two relevant chunks exist in the index; only one was retrieved, at rank 1.
        expected = 1.0 / (1.0 + 1 / math.log2(3))
        assert ndcg_at_k([True, False], n_relevant=2, k=10) == pytest.approx(expected)

    def test_ideal_ranking_is_capped_at_k(self) -> None:
        # 12 relevant chunks but k=10: ten relevant results are already perfect.
        assert ndcg_at_k([True] * 10, n_relevant=12, k=10) == pytest.approx(1.0)

    def test_results_after_k_are_ignored(self) -> None:
        assert ndcg_at_k([False, False, True], n_relevant=1, k=2) == 0.0

    def test_no_relevant_chunks_scores_zero(self) -> None:
        assert ndcg_at_k([False], n_relevant=0, k=10) == 0.0


class TestPercentile:
    def test_median_of_even_count_interpolates(self) -> None:
        assert percentile([4.0, 1.0, 3.0, 2.0], 50) == pytest.approx(2.5)

    def test_p95_interpolates_linearly(self) -> None:
        values = [float(v) for v in range(1, 21)]  # 1..20
        # Linear interpolation between closest ranks, like numpy's default method.
        assert percentile(values, 95) == pytest.approx(19.05)

    def test_single_value(self) -> None:
        assert percentile([7.0], 95) == 7.0

    def test_empty_list_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            percentile([], 50)


def test_spread_summarizes_a_distribution() -> None:
    summary = spread([0.2, 0.4, 0.6, 0.8, 1.0])

    assert summary.n == 5
    assert summary.min == pytest.approx(0.2)
    assert summary.p25 == pytest.approx(0.4)
    assert summary.median == pytest.approx(0.6)
    assert summary.p75 == pytest.approx(0.8)
    assert summary.max == pytest.approx(1.0)


def test_spread_of_nothing_is_empty() -> None:
    summary = spread([])

    assert summary.n == 0
    assert summary.median is None
