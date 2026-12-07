"""Persistent Chroma vector store with normalized embeddings and RBAC filtering."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol, Sequence

import chromadb
from chromadb.api.models.Collection import Collection

from src.config import get_corpus_config, get_env_config
from src.schemas import AccessLevel, Chunk, RetrievedChunk


class EmbedderLike(Protocol):
    """Minimal embedding interface matching SentenceTransformer.encode."""

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> Any:
        """Encode a batch of strings into float vectors."""


class _SentenceTransformerEmbedder:
    """Lazy wrapper around SentenceTransformer loaded from EMBED_MODEL."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        model = self._get_model()
        vectors = model.encode(
            sentences,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=show_progress_bar,
        )
        return [list(map(float, row)) for row in vectors]


def _sanitize_collection_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-")
    if len(cleaned) < 3:
        cleaned = f"rag_{cleaned or 'store'}"
    return cleaned[:63]


def _chunk_to_metadata(chunk: Chunk) -> dict[str, str | int | float | bool]:
    return {
        "source": chunk.source,
        "doc_type": chunk.doc_type,
        "access_level": chunk.access_level,
        "content_hash": chunk.content_hash,
        "section": chunk.section or "",
        "page": chunk.page if chunk.page is not None else -1,
        "metadata_json": json.dumps(chunk.metadata, sort_keys=True),
    }


def _metadata_to_chunk(
    chunk_id: str, document: str, meta: dict[str, Any]
) -> Chunk:
    raw_page = meta.get("page", -1)
    page = None if raw_page in (None, -1) else int(raw_page)
    raw_section = meta.get("section", "")
    section = str(raw_section) if raw_section else None
    raw_extra = meta.get("metadata_json", "{}")
    extra_meta = json.loads(raw_extra) if isinstance(raw_extra, str) else {}

    return Chunk(
        id=chunk_id,
        text=document,
        source=str(meta["source"]),
        page=page,
        section=section,
        doc_type=str(meta["doc_type"]),
        access_level=meta["access_level"],
        content_hash=str(meta["content_hash"]),
        metadata=extra_meta,
    )


class VectorStore:
    """Chroma persistent vector store enforcing cosine similarity and access_level RBAC."""

    def __init__(
        self,
        *,
        persist_dir: Path | str | None = None,
        collection_name: str | None = None,
        embedder: EmbedderLike | None = None,
        query_instruction: str | None = None,
    ) -> None:
        env_cfg = get_env_config() if (persist_dir is None or embedder is None or query_instruction is None) else None
        corpus_cfg = get_corpus_config() if collection_name is None else None

        resolved_dir = (
            Path(persist_dir)
            if persist_dir is not None
            else env_cfg.chroma_path  # type: ignore[union-attr]
        )
        resolved_dir.mkdir(parents=True, exist_ok=True)

        raw_name = (
            collection_name
            if collection_name is not None
            else f"{corpus_cfg.corpus_name}_chunks"  # type: ignore[union-attr]
        )
        self._collection_name = _sanitize_collection_name(raw_name)
        self._persist_dir = resolved_dir
        self._client = chromadb.PersistentClient(path=str(resolved_dir))
        self._collection: Collection = self._get_or_create_collection()

        if embedder is not None:
            self._embedder: EmbedderLike = embedder
        else:
            self._embedder = _SentenceTransformerEmbedder(env_cfg.EMBED_MODEL)  # type: ignore[union-attr]

        if query_instruction is not None:
            self._query_instruction = query_instruction
        else:
            self._query_instruction = env_cfg.EMBED_QUERY_INSTRUCTION  # type: ignore[union-attr]

    def _get_or_create_collection(self) -> Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        """Delete and recreate the Chroma collection."""
        try:
            self._client.delete_collection(name=self._collection_name)
        except Exception:  # noqa: BLE001 — collection may not exist yet
            pass
        self._collection = self._get_or_create_collection()

    def count(self) -> int:
        """Return total number of chunks stored in the collection."""
        return int(self._collection.count())

    def upsert(self, chunks: Sequence[Chunk], batch_size: int = 64) -> int:
        """Embed chunk texts (without query prefix) and upsert in batches."""
        if not chunks:
            return 0
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        total = len(chunks)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            raw_vectors = self._embedder.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            embeddings = [list(map(float, vec)) for vec in raw_vectors]
            self._collection.upsert(
                ids=[chunk.id for chunk in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[_chunk_to_metadata(chunk) for chunk in batch],
            )
        return total

    def delete_by_source(self, source: str) -> None:
        """Delete all stored chunks matching the given source identifier."""
        self._collection.delete(where={"source": source})

    def delete_by_ids(self, chunk_ids: Sequence[str], batch_size: int = 256) -> None:
        """Delete stored chunks by their deterministic IDs."""
        if not chunk_ids:
            return
        ids_list = list(chunk_ids)
        for start in range(0, len(ids_list), batch_size):
            self._collection.delete(ids=ids_list[start : start + batch_size])

    def query(
        self,
        text: str,
        k: int,
        allowed_levels: Sequence[AccessLevel],
    ) -> list[RetrievedChunk]:
        """Query top-k chunks filtered inside Chroma by allowed_levels."""
        if not allowed_levels or k <= 0:
            return []
        total_count = self.count()
        if total_count == 0:
            return []

        unique_levels = sorted(set(allowed_levels))
        where_filter: dict[str, Any]
        if len(unique_levels) == 1:
            where_filter = {"access_level": unique_levels[0]}
        else:
            where_filter = {"access_level": {"$in": unique_levels}}

        query_text = (
            f"{self._query_instruction}{text}" if self._query_instruction else text
        )
        raw_vec = self._embedder.encode(
            [query_text], normalize_embeddings=True, show_progress_bar=False
        )
        query_embedding = [list(map(float, raw_vec[0]))]

        n_results = min(k, total_count)
        result = self._collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids_batch = (result.get("ids") or [[]])[0]
        docs_batch = (result.get("documents") or [[]])[0]
        metas_batch = (result.get("metadatas") or [[]])[0]
        dists_batch = (result.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(
            ids_batch, docs_batch, metas_batch, dists_batch, strict=True
        ):
            chunk = _metadata_to_chunk(chunk_id, doc, meta)
            similarity = 1.0 - float(dist)
            retrieved.append(
                RetrievedChunk(chunk=chunk, score=similarity, retriever="dense")
            )

        return retrieved
