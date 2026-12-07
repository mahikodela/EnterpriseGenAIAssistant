"""Unit tests for src/store/vectorstore.py."""

from __future__ import annotations

from pathlib import Path

from src.schemas import AccessLevel, Chunk
from src.store.vectorstore import VectorStore


class _KeywordEmbedder:
    """Deterministic embedder recording seen texts to verify query prefixing."""

    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        self.seen_texts.extend(sentences)
        vectors: list[list[float]] = []
        for text in sentences:
            low = text.lower()
            vec = [
                1.0 + 3.0 * float("onboarding" in low),
                1.0 + 3.0 * float("deployment" in low),
                1.0 + 3.0 * float("confidential" in low or "leave" in low),
            ]
            norm = sum(x * x for x in vec) ** 0.5
            vectors.append([x / norm for x in vec])
        return vectors


def _make_chunk(
    chunk_id: str,
    text: str,
    source: str,
    access_level: AccessLevel,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        source=source,
        page=None,
        section="Section",
        doc_type="md",
        access_level=access_level,
        content_hash=f"hash-{chunk_id}",
        metadata={"title": "Doc", "heading_path": ["Doc", "Section"], "chunk_index": 0},
    )


def test_vectorstore_rbac_empty_levels_delete_and_idempotent_upsert(
    tmp_path: Path,
) -> None:
    embedder = _KeywordEmbedder()
    instruction = "Represent this sentence for searching relevant passages: "
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="vs_test",
        embedder=embedder,
        query_instruction=instruction,
    )

    chunks = [
        _make_chunk("c1", "Public onboarding guide for new hires.", "pub.md", "public"),
        _make_chunk("c2", "Internal engineering deployment guide.", "eng.md", "internal"),
        _make_chunk("c3", "Confidential leave policy for HR admins.", "hr.md", "confidential"),
    ]

    store.upsert(chunks, batch_size=2)
    assert store.count() == 3
    # Documents must NOT have query_instruction prepended
    assert all(not txt.startswith(instruction) for txt in embedder.seen_texts)

    # Re-upsert creates no duplicates
    store.upsert(chunks, batch_size=2)
    assert store.count() == 3

    # Empty allowed_levels returns nothing
    assert store.query("leave policy", k=5, allowed_levels=[]) == []

    # Public-only query NEVER gets internal or confidential chunks even if query matches confidential topic
    embedder.seen_texts.clear()
    pub_results = store.query("confidential leave policy", k=5, allowed_levels=["public"])
    assert len(pub_results) == 1
    assert pub_results[0].chunk.access_level == "public"
    assert pub_results[0].chunk.id == "c1"
    assert pub_results[0].retriever == "dense"
    # Query MUST be prefixed with instruction
    assert embedder.seen_texts == [f"{instruction}confidential leave policy"]

    # Public + internal excludes confidential
    emp_results = store.query(
        "confidential leave deployment", k=5, allowed_levels=["public", "internal"]
    )
    assert {r.chunk.access_level for r in emp_results} == {"public", "internal"}

    # All levels includes confidential
    hr_results = store.query(
        "confidential leave policy",
        k=5,
        allowed_levels=["public", "internal", "confidential"],
    )
    assert hr_results[0].chunk.id == "c3"

    # delete_by_source removes matching source cleanly
    store.delete_by_source("hr.md")
    assert store.count() == 2
    after_del = store.query(
        "confidential leave policy",
        k=5,
        allowed_levels=["public", "internal", "confidential"],
    )
    assert all(r.chunk.source != "hr.md" for r in after_del)
