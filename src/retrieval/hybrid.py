"""Hybrid retrieval combining dense cosine and BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

from src.retrieval.bm25 import BM25Index
from src.retrieval.dense import retrieve as dense_retrieve
from src.schemas import AccessLevel, Chunk, RetrievedChunk

DEFAULT_CANDIDATE_K: int = 30
DEFAULT_RRF_K: int = 60

DenseRetrieverFn = Callable[[str, int, Sequence[AccessLevel]], list[RetrievedChunk]]
BM25RetrieverFn = Callable[[str, int, Sequence[AccessLevel]], list[RetrievedChunk]]


@dataclass(frozen=True)
class HybridSearchOutput:
    """Hybrid search results plus full fused pool and per-stage latency timings."""

    results: list[RetrievedChunk]
    fused_pool: list[RetrievedChunk]
    stage_latencies_ms: dict[str, float]


def reciprocal_rank_fusion(
    dense_results: Sequence[RetrievedChunk],
    bm25_results: Sequence[RetrievedChunk],
    *,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Merge dense and BM25 ranked lists with RRF, preserving dense and BM25 scores."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    fused_scores: dict[str, float] = {}
    base_chunks: dict[str, Chunk] = {}
    dense_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}
    dense_ranks: dict[str, int] = {}
    bm25_ranks: dict[str, int] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk.id
        base_chunks.setdefault(cid, item.chunk)
        dense_scores[cid] = float(item.score)
        dense_ranks[cid] = rank
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk.id
        base_chunks.setdefault(cid, item.chunk)
        bm25_scores[cid] = float(item.score)
        bm25_ranks[cid] = rank
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    ordered_ids = sorted(
        fused_scores,
        key=lambda cid: (
            -fused_scores[cid],
            -(dense_scores.get(cid, -1.0)),
            cid,
        ),
    )

    fused: list[RetrievedChunk] = []
    for cid in ordered_ids:
        chunk = base_chunks[cid]
        updated_meta = dict(chunk.metadata)
        updated_meta["dense_score"] = dense_scores.get(cid)
        updated_meta["bm25_score"] = bm25_scores.get(cid)
        updated_meta["dense_rank"] = dense_ranks.get(cid)
        updated_meta["bm25_rank"] = bm25_ranks.get(cid)
        updated_meta["rrf_score"] = fused_scores[cid]
        fused.append(
            RetrievedChunk(
                chunk=chunk.model_copy(update={"metadata": updated_meta}),
                score=fused_scores[cid],
                retriever="hybrid",
            )
        )
    return fused


def retrieve_with_stages(
    query: str,
    k: int,
    allowed_levels: Sequence[AccessLevel],
    *,
    dense_fn: DenseRetrieverFn | None = None,
    bm25_fn: BM25RetrieverFn | None = None,
    bm25_index: BM25Index | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> HybridSearchOutput:
    """Run dense + BM25 candidate retrieval and RRF fusion with per-stage latencies."""
    if not allowed_levels or k <= 0 or not query.strip():
        return HybridSearchOutput(
            results=[],
            fused_pool=[],
            stage_latencies_ms={"dense": 0.0, "bm25": 0.0, "fusion": 0.0},
        )

    active_dense = dense_fn if dense_fn is not None else dense_retrieve
    if bm25_fn is not None:
        active_bm25 = bm25_fn
    else:
        index = bm25_index if bm25_index is not None else BM25Index()
        active_bm25 = index.retrieve

    t0 = time.perf_counter()
    dense_results = active_dense(query, candidate_k, allowed_levels)
    dense_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    t1 = time.perf_counter()
    bm25_results = active_bm25(query, candidate_k, allowed_levels)
    bm25_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    t2 = time.perf_counter()
    fused_pool = reciprocal_rank_fusion(dense_results, bm25_results, rrf_k=rrf_k)
    fusion_ms = round((time.perf_counter() - t2) * 1000.0, 3)

    return HybridSearchOutput(
        results=fused_pool[:k],
        fused_pool=fused_pool,
        stage_latencies_ms={
            "dense": dense_ms,
            "bm25": bm25_ms,
            "fusion": fusion_ms,
        },
    )


def retrieve(
    query: str,
    k: int,
    allowed_levels: Sequence[AccessLevel],
    *,
    dense_fn: DenseRetrieverFn | None = None,
    bm25_fn: BM25RetrieverFn | None = None,
    bm25_index: BM25Index | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Retrieve top-k RRF-fused chunks restricted to allowed_levels."""
    return retrieve_with_stages(
        query,
        k,
        allowed_levels,
        dense_fn=dense_fn,
        bm25_fn=bm25_fn,
        bm25_index=bm25_index,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
    ).results
