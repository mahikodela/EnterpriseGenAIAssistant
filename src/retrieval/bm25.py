"""Pre-filtered BM25 sparse retrieval with hash-keyed pickle cache."""

from __future__ import annotations

import hashlib
import logging
import pickle
import re
from pathlib import Path
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import PROJECT_ROOT
from src.schemas import AccessLevel, Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_CHUNKS_PATH: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_BM25_CACHE_PATH: Path = PROJECT_ROOT / "data" / "processed" / "bm25.pkl"

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase regex tokenizer preserving numbers and hyphenated IDs (e.g., P1, IT-0040)."""
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        tokens.append(match)
        if "-" in match:
            for part in match.split("-"):
                if part and part != match:
                    tokens.append(part)
    return tokens


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(65536):
            hasher.update(block)
    return hasher.hexdigest()


def _load_chunks(chunks_path: Path) -> list[Chunk]:
    if not chunks_path.is_file():
        return []
    chunks: list[Chunk] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            chunks.append(Chunk.model_validate_json(stripped))
    return chunks


class BM25Index:
    """In-memory and disk-cached BM25 index with pre-ranking access-level masking."""

    def __init__(
        self,
        *,
        chunks_path: Path | str = DEFAULT_CHUNKS_PATH,
        cache_path: Path | str = DEFAULT_BM25_CACHE_PATH,
        chunks: Sequence[Chunk] | None = None,
    ) -> None:
        self._chunks_path = Path(chunks_path)
        self._cache_path = Path(cache_path)
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self._chunks_sha256: str = ""
        self.built_from_cache: bool = False

        if chunks is not None:
            self._build_from_chunks(list(chunks), chunks_sha256="in_memory")
        else:
            self._load_or_build()

    @property
    def count(self) -> int:
        """Total number of indexed chunks."""
        return len(self._chunks)

    def _build_from_chunks(self, chunks: list[Chunk], *, chunks_sha256: str) -> None:
        self._chunks = chunks
        self._chunks_sha256 = chunks_sha256
        if not chunks:
            self._bm25 = None
            return
        tokenized = [tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(tokenized)

    def _load_or_build(self) -> None:
        if not self._chunks_path.is_file():
            logger.warning("Chunks file not found for BM25: %s", self._chunks_path)
            self._chunks = []
            self._bm25 = None
            return

        current_hash = _sha256_file(self._chunks_path)
        if self._cache_path.is_file():
            try:
                with self._cache_path.open("rb") as handle:
                    payload = pickle.load(handle)
                if (
                    isinstance(payload, dict)
                    and payload.get("chunks_sha256") == current_hash
                    and isinstance(payload.get("chunks"), list)
                ):
                    self._chunks = [
                        Chunk.model_validate(raw) for raw in payload["chunks"]
                    ]
                    self._bm25 = payload.get("bm25")
                    self._chunks_sha256 = current_hash
                    self.built_from_cache = True
                    return
            except Exception as exc:  # noqa: BLE001 — rebuild cleanly on stale/corrupt pickle
                logger.warning("Rebuilding BM25 cache (%s): %s", self._cache_path, exc)

        chunks = _load_chunks(self._chunks_path)
        self._build_from_chunks(chunks, chunks_sha256=current_hash)
        self._save_cache()
        self.built_from_cache = False

    def _save_cache(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._cache_path.with_suffix(".pkl.tmp")
        payload = {
            "chunks_sha256": self._chunks_sha256,
            "chunks": [chunk.model_dump() for chunk in self._chunks],
            "bm25": self._bm25,
        }
        with tmp_path.open("wb") as handle:
            pickle.dump(payload, handle)
        tmp_path.replace(self._cache_path)

    def refresh_if_changed(self) -> None:
        """Reload and rebuild BM25 index if chunks.jsonl changed on disk."""
        if not self._chunks_path.is_file():
            return
        current_hash = _sha256_file(self._chunks_path)
        if current_hash != self._chunks_sha256:
            self._load_or_build()

    def retrieve(
        self,
        query: str,
        k: int,
        allowed_levels: Sequence[AccessLevel],
    ) -> list[RetrievedChunk]:
        """Mask disallowed access levels out of the score array BEFORE ranking top-k."""
        if not allowed_levels or k <= 0 or not query.strip() or self._bm25 is None:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = np.asarray(self._bm25.get_scores(query_tokens), dtype=float)
        allowed_set = set(allowed_levels)
        allowed_mask = np.asarray(
            [chunk.access_level in allowed_set for chunk in self._chunks],
            dtype=bool,
        )

        # Mask disallowed chunks BEFORE sorting/ranking so they can never be selected.
        masked_scores = np.where(allowed_mask, raw_scores, -np.inf)
        allowed_indices = np.flatnonzero(allowed_mask)
        if allowed_indices.size == 0:
            return []

        ranked_allowed = allowed_indices[
            np.argsort(-masked_scores[allowed_indices], kind="mergesort")
        ]
        top_indices = ranked_allowed[:k]

        return [
            RetrievedChunk(
                chunk=self._chunks[int(idx)],
                score=float(masked_scores[int(idx)]),
                retriever="bm25",
            )
            for idx in top_indices
        ]


def retrieve(
    query: str,
    k: int,
    allowed_levels: Sequence[AccessLevel],
    *,
    bm25_index: BM25Index | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-k BM25 chunks restricted to allowed_levels."""
    if not allowed_levels or k <= 0 or not query.strip():
        return []
    index = bm25_index if bm25_index is not None else BM25Index()
    return index.retrieve(query, k, allowed_levels)
