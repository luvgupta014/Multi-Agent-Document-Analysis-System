"""Ranking metrics for one question, and summaries over many.

Each function takes ``relevance``: the retrieved results in rank order, ``True`` where
the result is relevant. Relevance is binary (a chunk is evidence or it isn't).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict


def recall_at_k(relevance: Sequence[bool], k: int) -> float:
    """1.0 if any relevant result is in the top ``k``, else 0.0.

    Averaged over questions this is the share of questions answered within ``k`` results
    (also called hit rate or success@k). The project calls it Recall@k, as the first eval did.
    """
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    """1 / rank of the first relevant result; 0.0 if none was retrieved."""
    for rank, relevant in enumerate(relevance, start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevance: Sequence[bool], n_relevant: int, k: int) -> float:
    """Normalized discounted cumulative gain at ``k``, with binary relevance.

    A relevant result at rank r earns 1 / log2(r + 1). The sum is divided by the best
    possible sum: all ``n_relevant`` relevant chunks of the index (at most ``k``) ranked
    first. Unlike MRR, it rewards finding every relevant chunk, not just the first.
    """
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(n_relevant, k) + 1))
    if ideal == 0.0:
        return 0.0
    gained = sum(
        1.0 / math.log2(rank + 1)
        for rank, relevant in enumerate(relevance[:k], start=1)
        if relevant
    )
    return gained / ideal


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q``-th percentile (0-100), interpolating linearly like numpy's default."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean; 0.0 for an empty list."""
    return sum(values) / len(values) if values else 0.0


class Spread(BaseModel):
    """Five-number summary of a distribution, such as the top similarity per question."""

    model_config = ConfigDict(frozen=True)

    n: int
    min: float | None
    p25: float | None
    median: float | None
    p75: float | None
    max: float | None


def spread(values: Sequence[float]) -> Spread:
    """Summarize ``values``; every field but ``n`` is ``None`` when there are none."""
    if not values:
        return Spread(n=0, min=None, p25=None, median=None, p75=None, max=None)
    return Spread(
        n=len(values),
        min=round(min(values), 4),
        p25=round(percentile(values, 25), 4),
        median=round(percentile(values, 50), 4),
        p75=round(percentile(values, 75), 4),
        max=round(max(values), 4),
    )
