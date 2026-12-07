"""Dense vector retrieval backed by the Chroma VectorStore."""

from __future__ import annotations

from typing import Sequence

from src.schemas import AccessLevel, RetrievedChunk
from src.store.vectorstore import VectorStore


def retrieve(
    query: str,
    k: int,
    allowed_levels: Sequence[AccessLevel],
    *,
    vector_store: VectorStore | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-k dense chunks restricted to allowed_levels."""
    if not allowed_levels or k <= 0 or not query.strip():
        return []

    store = vector_store if vector_store is not None else VectorStore()
    return store.query(query, k=k, allowed_levels=allowed_levels)
