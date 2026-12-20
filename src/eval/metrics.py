"""Pure retrieval evaluation metrics (no I/O)."""

from __future__ import annotations

from typing import Sequence


def _source_matches(retrieved_source: str, expected_source: str) -> bool:
    """Return True when retrieved_source contains expected_source (partial path match)."""
    return bool(expected_source) and (expected_source in retrieved_source)


def hit_rate_at_k(
    retrieved_sources: Sequence[str],
    expected_sources: Sequence[str],
    k: int,
) -> float:
    """Return 1.0 if any of the top-k retrieved sources matches an expected source, else 0.0."""
    if k <= 0 or not expected_sources or not retrieved_sources:
        return 0.0

    for ret in retrieved_sources[:k]:
        if any(_source_matches(ret, exp) for exp in expected_sources):
            return 1.0
    return 0.0


def MRR(
    retrieved_sources: Sequence[str],
    expected_sources: Sequence[str],
) -> float:
    """Compute Mean Reciprocal Rank (1 / rank of first matching retrieved source)."""
    if not expected_sources or not retrieved_sources:
        return 0.0

    for rank, ret in enumerate(retrieved_sources, start=1):
        if any(_source_matches(ret, exp) for exp in expected_sources):
            return 1.0 / rank
    return 0.0


mrr = MRR


def recall_at_k(
    retrieved_sources: Sequence[str],
    expected_sources: Sequence[str],
    k: int,
) -> float:
    """Compute fraction of expected_sources matched within the top-k retrieved sources."""
    if k <= 0 or not expected_sources:
        return 0.0

    top_k = retrieved_sources[:k]
    if not top_k:
        return 0.0

    matched = sum(
        1
        for exp in expected_sources
        if any(_source_matches(ret, exp) for ret in top_k)
    )
    return matched / len(expected_sources)


def candidate_recall_at_k(
    candidate_sources: Sequence[str],
    expected_sources: Sequence[str],
    k: int = 20,
) -> float:
    """Compute recall of *expected_sources* inside the pre-rerank candidate pool."""
    return recall_at_k(candidate_sources, expected_sources, k)
