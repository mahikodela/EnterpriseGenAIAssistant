"""Unit tests for src/ingest/structured.py."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from src.config import CorpusConfig, RawPathsConfig, StructuredSourceConfig
from src.ingest.structured import ingest_structured_source


def _make_config(
    sources: list[StructuredSourceConfig],
    *,
    summary_threshold: int = 10,
) -> CorpusConfig:
    return CorpusConfig(
        corpus_name="test_structured",
        raw_paths=RawPathsConfig(unstructured=[], structured=["data/raw/structured"]),
        folder_to_access_level={"data/raw/unstructured/public": "public"},
        roles={"staff": ["public", "internal"]},
        structured_sources=sources,
        structured_access_level="internal",
        table_descriptions={"items": "Synthetic inventory items with category and price."},
        summary_row_threshold=summary_threshold,
        refusal_score_threshold=0.3,
        chunk_size=512,
        chunk_overlap=64,
    )


def test_sqlite_structured_ingestion_and_summary_cards(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "raw" / "structured" / "sample.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, category TEXT, price REAL)")
        for idx in range(1, 16):
            cat = "Hardware" if idx % 2 == 0 else "Software"
            conn.execute(
                "INSERT INTO items (id, category, price) VALUES (?, ?, ?)",
                (idx, cat, float(idx * 10)),
            )
        conn.commit()

    src_cfg = StructuredSourceConfig(
        name="sample", type="sqlite", path="data/raw/structured/sample.db"
    )
    cfg = _make_config([src_cfg], summary_threshold=10)

    chunks = ingest_structured_source(src_cfg, cfg, root=tmp_path)
    row_chunks = [c for c in chunks if c.metadata["record_kind"] == "row"]
    summary_chunks = [c for c in chunks if c.metadata["record_kind"] == "summary"]

    assert len(row_chunks) == 15
    assert len(summary_chunks) >= 2
    for chunk in chunks:
        assert chunk.doc_type == "structured"
        assert chunk.source == "items"
        assert chunk.access_level == "internal"
        assert chunk.text.startswith("items")
        assert "Synthetic inventory items" in chunk.text
        assert chunk.content_hash
        assert chunk.metadata["title"] == "items"
        assert "chunk_index" in chunk.metadata

    assert "Table items: record with id 1 has category Software, price 10.0." in row_chunks[0].text
    assert any("total 15 rows" in c.text for c in summary_chunks)
    assert any("Hardware (7)" in c.text and "Software (8)" in c.text for c in summary_chunks)


def test_csv_structured_ingestion_respects_custom_access_level(tmp_path: Path) -> None:
    csv_path = tmp_path / "grades.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["grade", "days"])
        writer.writeheader()
        writer.writerow({"grade": "1", "days": "20"})
        writer.writerow({"grade": "2", "days": "22"})

    src_cfg = StructuredSourceConfig(
        name="grades",
        type="csv",
        path=str(csv_path),
        access_level="confidential",
    )
    cfg = _make_config([src_cfg], summary_threshold=50)

    chunks = ingest_structured_source(src_cfg, cfg, root=tmp_path)
    assert len(chunks) == 2
    assert all(c.access_level == "confidential" for c in chunks)
    assert all(c.source == "grades" for c in chunks)
    assert "Table grades: record with grade 1 has days 20." in chunks[0].text
