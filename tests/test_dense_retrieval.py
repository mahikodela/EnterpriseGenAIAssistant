"""Unit tests for src/retrieval/dense.py."""

from __future__ import annotations

from pathlib import Path

from src.retrieval.dense import retrieve
from src.schemas import Chunk
from src.store.vectorstore import VectorStore


class _SimpleEmbedder:
    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for s in sentences:
            low = s.lower()
            vec = [
                1.0 + 2.0 * float("vpn" in low),
                1.0 + 2.0 * float("salary" in low),
            ]
            norm = sum(x * x for x in vec) ** 0.5
            vectors.append([x / norm for x in vec])
        return vectors


def test_dense_retrieve_respects_empty_and_allowed_levels(tmp_path: Path) -> None:
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="dense_test",
        embedder=_SimpleEmbedder(),
        query_instruction="Query: ",
    )
    store.upsert(
        [
            Chunk(
                id="pub-1",
                text="Setup VPN access during onboarding.",
                source="onboarding/vpn.md",
                page=None,
                section="VPN",
                doc_type="md",
                access_level="public",
                content_hash="h1",
                metadata={"title": "VPN", "heading_path": ["VPN"], "chunk_index": 0},
            ),
            Chunk(
                id="conf-1",
                text="Confidential salary bands and compensation table.",
                source="people/salary.md",
                page=None,
                section="Salary",
                doc_type="md",
                access_level="confidential",
                content_hash="h2",
                metadata={"title": "Salary", "heading_path": ["Salary"], "chunk_index": 0},
            ),
        ]
    )

    assert retrieve("vpn setup", k=5, allowed_levels=[], vector_store=store) == []

    pub_only = retrieve("salary bands", k=5, allowed_levels=["public"], vector_store=store)
    assert len(pub_only) == 1
    assert pub_only[0].chunk.access_level == "public"
    assert pub_only[0].retriever == "dense"
    assert -1.0 <= pub_only[0].score <= 1.0001
