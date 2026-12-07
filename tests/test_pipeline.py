"""Unit tests for incremental ingestion + VectorStore sync in src/ingest/pipeline.py."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.config import CorpusConfig, RawPathsConfig, StructuredSourceConfig
from src.ingest.pipeline import run_pipeline
from src.schemas import Chunk
from src.store.vectorstore import VectorStore


class _DummyEmbedder:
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
            v = [
                float(low.count("onboarding") + 1),
                float(low.count("security") + 1),
                float(low.count("roles_tbl") + 1),
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


def _setup_workspace(tmp_path: Path) -> CorpusConfig:
    pub_dir = tmp_path / "data" / "raw" / "unstructured" / "public_docs"
    sec_dir = tmp_path / "data" / "raw" / "unstructured" / "secret_docs"
    pub_dir.mkdir(parents=True, exist_ok=True)
    sec_dir.mkdir(parents=True, exist_ok=True)

    (pub_dir / "guide.md").write_text(
        "---\ntitle: Public Guide\n---\n\n"
        "New hires complete workstation setup, security training, orientation briefings, "
        "buddy introductions, handbook reading, access requests, expense enrollment, "
        "and team onboarding milestones during week one.",
        encoding="utf-8",
    )
    (sec_dir / "policy.md").write_text(
        "---\ntitle: Secret Policy\n---\n\n"
        "Confidential security controls govern encryption keys, endpoint hardening, "
        "hardware tokens, audit logging, vulnerability triage, incident escalation, "
        "secrets rotation, and periodic access reviews.",
        encoding="utf-8",
    )

    db_path = tmp_path / "data" / "raw" / "structured" / "mini.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE roles_tbl (id INTEGER PRIMARY KEY, label TEXT)")
        conn.execute("INSERT INTO roles_tbl VALUES (1, 'alpha')")
        conn.commit()

    return CorpusConfig(
        corpus_name="pipe_test",
        raw_paths=RawPathsConfig(
            unstructured=[
                "data/raw/unstructured/public_docs",
                "data/raw/unstructured/secret_docs",
            ],
            structured=["data/raw/structured"],
        ),
        folder_to_access_level={
            "data/raw/unstructured/public_docs": "public",
            "data/raw/unstructured/secret_docs": "confidential",
        },
        roles={"admin": ["public", "internal", "confidential"]},
        structured_sources=[
            StructuredSourceConfig(
                name="mini", type="sqlite", path="data/raw/structured/mini.db"
            )
        ],
        structured_access_level="internal",
        refusal_score_threshold=0.35,
        chunk_size=512,
        chunk_overlap=64,
    )


def _read_chunks(chunks_path: Path) -> list[Chunk]:
    return [
        Chunk.model_validate_json(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_incremental_pipeline_noop_modify_delete_and_full(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    processed = tmp_path / "data" / "processed"
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="pipe_test_chunks",
        embedder=_DummyEmbedder(),
        query_instruction="Query: ",
    )

    # 1. Initial run processes all 3 sources (2 md + 1 sqlite) and syncs VectorStore
    s1 = run_pipeline(
        corpus_config=cfg, root=tmp_path, processed_dir=processed, vector_store=store
    )
    assert s1.processed_files == 3
    assert s1.unchanged_files == 0
    assert s1.removed_files == 0
    assert s1.total_chunks == 3
    assert s1.vector_store_count == 3
    assert store.count() == 3

    manifest = json.loads((processed / "ingest_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == 3

    # 2. Second run with no changes processes 0 files
    s2 = run_pipeline(
        corpus_config=cfg, root=tmp_path, processed_dir=processed, vector_store=store
    )
    assert s2.processed_files == 0
    assert s2.unchanged_files == 3
    assert s2.removed_files == 0
    assert s2.total_chunks == 3
    assert store.count() == 3

    # 3. Modify one file -> only 1 file reprocessed, old chunk replaced in VectorStore
    guide_path = tmp_path / "data" / "raw" / "unstructured" / "public_docs" / "guide.md"
    old_chunks = _read_chunks(processed / "chunks.jsonl")
    old_guide_hash = next(c.content_hash for c in old_chunks if "guide.md" in c.source)

    guide_path.write_text(
        "---\ntitle: Updated Public Guide\n---\n\n"
        "Updated onboarding procedures cover hardware provisioning, VPN certificates, "
        "password manager configuration, manager checkins, compliance acknowledgements, "
        "workspace allowances, and directory permissions.",
        encoding="utf-8",
    )
    s3 = run_pipeline(
        corpus_config=cfg, root=tmp_path, processed_dir=processed, vector_store=store
    )
    assert s3.processed_files == 1
    assert s3.unchanged_files == 2
    assert s3.removed_files == 0
    assert store.count() == 3

    updated_chunks = _read_chunks(processed / "chunks.jsonl")
    new_guide_hash = next(c.content_hash for c in updated_chunks if "guide.md" in c.source)
    assert new_guide_hash != old_guide_hash

    # 4. Delete one file -> its chunks are removed from chunks.jsonl and VectorStore
    secret_path = tmp_path / "data" / "raw" / "unstructured" / "secret_docs" / "policy.md"
    secret_path.unlink()
    s4 = run_pipeline(
        corpus_config=cfg, root=tmp_path, processed_dir=processed, vector_store=store
    )
    assert s4.processed_files == 0
    assert s4.unchanged_files == 2
    assert s4.removed_files == 1
    assert s4.total_chunks == 2
    assert store.count() == 2
    remaining_sources = {c.source for c in _read_chunks(processed / "chunks.jsonl")}
    assert all("policy.md" not in src for src in remaining_sources)

    # 5. Full rebuild processes all remaining sources cleanly
    s5 = run_pipeline(
        full=True,
        corpus_config=cfg,
        root=tmp_path,
        processed_dir=processed,
        vector_store=store,
    )
    assert s5.processed_files == 2
    assert s5.unchanged_files == 0
    assert s5.total_chunks == 2
    assert store.count() == 2
