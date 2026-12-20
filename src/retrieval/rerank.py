"""Cross-encoder reranking with lazy model loading and batched scoring."""

from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence

from src.config import get_env_config
from src.schemas import RetrievedChunk

DEFAULT_RERANK_CANDIDATES: int = 20
DEFAULT_RERANK_TOP_K: int = 5
DEFAULT_BATCH_SIZE: int = 16


class CrossEncoderLike(Protocol):
    """Minimal interface matching sentence_transformers.CrossEncoder.predict."""

    def predict(
        self,
        sentences: Sequence[tuple[str, str]],
        *,
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> Any:
        """Predict relevance scores for query-passage pairs."""


class Reranker:
    """Lazy-loading cross-encoder reranker storing rerank_score in chunk metadata."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        model: CrossEncoderLike | None = None,
        predict_fn: Callable[[Sequence[tuple[str, str]]], Sequence[float]] | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._model_name = model_name
        self._model = model
        self._predict_fn = predict_fn
        self._batch_size = batch_size

    @property
    def model_name(self) -> str:
        """Configured cross-encoder model name."""
        if self._model_name is None:
            self._model_name = get_env_config().RERANK_MODEL
        return self._model_name

    def _get_model(self) -> CrossEncoderLike:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        raw_scores: list[float] = []
        if self._predict_fn is not None:
            for start in range(0, len(pairs), self._batch_size):
                batch = pairs[start : start + self._batch_size]
                raw_scores.extend(float(s) for s in self._predict_fn(batch))
            return raw_scores
        model = self._get_model()
        for start in range(0, len(pairs), self._batch_size):
            batch = pairs[start : start + self._batch_size]
            batch_scores = model.predict(
                batch,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
            raw_scores.extend(float(s) for s in batch_scores)
        return raw_scores

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = DEFAULT_RERANK_TOP_K,
        max_candidates: int = DEFAULT_RERANK_CANDIDATES,
    ) -> list[RetrievedChunk]:
        """Rerank top `max_candidates` fused chunks and return `top_k` sorted descending."""
        if not candidates or top_k <= 0 or max_candidates <= 0 or not query.strip():
            return []

        pool = list(candidates[:max_candidates])
        pairs = [(query, item.chunk.text) for item in pool]
        scores = self._score_pairs(pairs)

        rescored: list[RetrievedChunk] = []
        for item, score in zip(pool, scores, strict=True):
            updated_meta = dict(item.chunk.metadata)
            updated_meta["rerank_score"] = float(score)
            rescored.append(
                RetrievedChunk(
                    chunk=item.chunk.model_copy(update={"metadata": updated_meta}),
                    score=float(score),
                    retriever="hybrid_rerank",
                )
            )

        rescored.sort(key=lambda item: -item.score)
        return rescored[:top_k]
