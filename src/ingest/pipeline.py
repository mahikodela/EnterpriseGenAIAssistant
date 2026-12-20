"""Incremental ingestion pipeline producing chunks.jsonl, ingest_manifest.json, and Chroma sync."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import (
    CorpusConfig,
    PROJECT_ROOT,
    StructuredSourceConfig,
    load_corpus_config,
)
from src.guardrails.input import scan_text_for_injection
from src.ingest.chunk import chunk_sections, normalize_relative_source
from src.ingest.parse import parse_file
from src.ingest.structured import ingest_structured_source
from src.schemas import Chunk, QuarantineRecord
from src.store.vectorstore import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineSummary:
    """Metrics emitted at the completion of an ingestion pipeline run."""

    processed_files: int
    unchanged_files: int
    removed_files: int
    filtered_chunks: int
    total_chunks: int
    counts_by_doc_type: dict[str, int]
    counts_by_access_level: dict[str, int]
    counts_by_folder: dict[str, int]
    avg_chunk_chars: float
    max_chunk_chars: int
    avg_chunk_words: float
    max_chunk_words: int
    vector_store_count: int = 0
    quarantined_chunks: int = 0
    quarantined_records: tuple[QuarantineRecord, ...] = ()


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(65536):
            hasher.update(block)
    return hasher.hexdigest()


def discover_unstructured_files(
    corpus_config: CorpusConfig, *, root: Path = PROJECT_ROOT
) -> list[Path]:
    """Discover all non-hidden files under configured raw_paths.unstructured."""
    discovered: list[Path] = []
    seen: set[Path] = set()
    for raw_dir in corpus_config.raw_paths.unstructured:
        dir_path = Path(raw_dir)
        resolved_dir = dir_path if dir_path.is_absolute() else root / dir_path
        if not resolved_dir.is_dir():
            logger.warning("Configured unstructured path missing: %s", resolved_dir)
            continue
        for file_path in sorted(resolved_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if any(part.startswith(".") for part in file_path.relative_to(resolved_dir).parts):
                continue
            resolved = file_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(resolved)
    return sorted(discovered)


def _discover_structured_sources(
    corpus_config: CorpusConfig, *, root: Path = PROJECT_ROOT
) -> list[tuple[str, Path, StructuredSourceConfig]]:
    """Return sorted (relative_source_key, abs_path, config) for structured sources."""
    items: list[tuple[str, Path, StructuredSourceConfig]] = []
    for src_cfg in corpus_config.structured_sources:
        raw_path = Path(src_cfg.path)
        resolved = raw_path if raw_path.is_absolute() else root / raw_path
        if not resolved.is_file():
            logger.warning("Configured structured source missing: %s", resolved)
            continue
        rel_key = normalize_relative_source(resolved, root=root)
        items.append((rel_key, resolved.resolve(), src_cfg))
    return sorted(items, key=lambda item: item[0])


def _load_existing_state(
    manifest_path: Path, chunks_path: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, Chunk]]:
    """Load existing ingest_manifest.json and chunks.jsonl if present."""
    manifest_sources: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("sources"), dict):
            manifest_sources = data["sources"]

    chunks_by_id: dict[str, Chunk] = {}
    if chunks_path.is_file():
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                chunk = Chunk.model_validate_json(stripped)
                chunks_by_id[chunk.id] = chunk

    return manifest_sources, chunks_by_id


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)


def _write_chunks_atomic(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    tmp_path.replace(path)


def _write_quarantine_atomic(path: Path, records: list[QuarantineRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.model_dump_json() + "\n")
    tmp_path.replace(path)


def _quarantine_snippet(text: str, max_chars: int = 100) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def run_pipeline(
    *,
    full: bool = False,
    corpus_config: CorpusConfig | None = None,
    root: Path = PROJECT_ROOT,
    processed_dir: Path | None = None,
    vector_store: VectorStore | None = None,
    sync_vector_store: bool = True,
) -> PipelineSummary:
    """Run incremental or full ingestion and synchronize chunks.jsonl + VectorStore."""
    cfg = corpus_config if corpus_config is not None else load_corpus_config()
    out_dir = processed_dir if processed_dir is not None else root / "data" / "processed"
    manifest_path = out_dir / "ingest_manifest.json"
    chunks_path = out_dir / "chunks.jsonl"
    quarantine_path = out_dir / "quarantine.jsonl"

    if full:
        old_sources: dict[str, dict[str, Any]] = {}
        chunks_by_id: dict[str, Chunk] = {}
    else:
        old_sources, chunks_by_id = _load_existing_state(manifest_path, chunks_path)

    unstructured_files = discover_unstructured_files(cfg, root=root)
    structured_items = _discover_structured_sources(cfg, root=root)

    current_keys: dict[str, tuple[str, Path, StructuredSourceConfig | None]] = {}
    for file_path in unstructured_files:
        rel_key = normalize_relative_source(file_path, root=root)
        current_keys[rel_key] = ("unstructured", file_path, None)
    for rel_key, file_path, src_cfg in structured_items:
        current_keys[rel_key] = ("structured", file_path, src_cfg)

    removed_keys = sorted(set(old_sources) - set(current_keys))
    stale_chunk_ids: list[str] = []
    for removed_key in removed_keys:
        for chunk_id in old_sources[removed_key].get("chunk_ids", []):
            chunks_by_id.pop(chunk_id, None)
            stale_chunk_ids.append(chunk_id)

    new_sources: dict[str, dict[str, Any]] = {}
    ordered_chunks: list[Chunk] = []
    quarantined_records: list[QuarantineRecord] = []
    newly_produced_chunks: list[Chunk] = []
    processed_files = 0
    unchanged_files = 0
    filter_stats: dict[str, int] = {"dropped": 0}

    for rel_key in sorted(current_keys):
        kind, abs_path, src_cfg = current_keys[rel_key]
        file_hash = compute_file_sha256(abs_path)
        prev_entry = old_sources.get(rel_key)

        if (
            not full
            and prev_entry is not None
            and prev_entry.get("content_hash") == file_hash
            and all(cid in chunks_by_id for cid in prev_entry.get("chunk_ids", []))
        ):
            unchanged_files += 1
            chunk_ids = list(prev_entry["chunk_ids"])
            prev_quarantined = [
                QuarantineRecord.model_validate(item)
                for item in (prev_entry.get("quarantined") or [])
            ]
            new_sources[rel_key] = {
                "content_hash": file_hash,
                "chunk_ids": chunk_ids,
                "quarantined": [rec.model_dump() for rec in prev_quarantined],
            }
            ordered_chunks.extend(chunks_by_id[cid] for cid in chunk_ids)
            quarantined_records.extend(prev_quarantined)
            continue

        if prev_entry is not None:
            for old_cid in prev_entry.get("chunk_ids", []):
                chunks_by_id.pop(old_cid, None)
                stale_chunk_ids.append(old_cid)

        if kind == "unstructured":
            sections = parse_file(abs_path)
            produced_chunks = chunk_sections(
                sections,
                source_path=abs_path,
                corpus_config=cfg,
                root=root,
                filter_stats=filter_stats,
            )
        else:
            assert src_cfg is not None
            produced_chunks = ingest_structured_source(src_cfg, cfg, root=root)

        clean_chunks: list[Chunk] = []
        file_quarantined: list[QuarantineRecord] = []
        for chunk in produced_chunks:
            matched_rule, _matched_text = scan_text_for_injection(chunk.text)
            if matched_rule is not None:
                rec = QuarantineRecord(
                    chunk_id=chunk.id,
                    source=chunk.source,
                    section=chunk.section,
                    access_level=chunk.access_level,
                    matched_rule=matched_rule,
                    matched_snippet=_quarantine_snippet(chunk.text, max_chars=100),
                )
                file_quarantined.append(rec)
                logger.warning(
                    "Quarantined chunk %s (%s, section=%r, rule=%s)",
                    chunk.id,
                    chunk.source,
                    chunk.section,
                    matched_rule,
                )
            else:
                clean_chunks.append(chunk)

        processed_files += 1
        chunk_ids = [chunk.id for chunk in clean_chunks]
        for chunk in clean_chunks:
            chunks_by_id[chunk.id] = chunk
        new_sources[rel_key] = {
            "content_hash": file_hash,
            "chunk_ids": chunk_ids,
            "quarantined": [rec.model_dump() for rec in file_quarantined],
        }
        ordered_chunks.extend(clean_chunks)
        newly_produced_chunks.extend(clean_chunks)
        quarantined_records.extend(file_quarantined)

    _write_chunks_atomic(chunks_path, ordered_chunks)
    _write_quarantine_atomic(quarantine_path, quarantined_records)
    _write_json_atomic(manifest_path, {"version": 1, "sources": new_sources})

    vs_count = 0
    if sync_vector_store:
        active_store = vector_store if vector_store is not None else VectorStore()
        if full:
            active_store.reset()
            active_store.upsert(ordered_chunks)
        else:
            if stale_chunk_ids:
                active_store.delete_by_ids(stale_chunk_ids)
            if newly_produced_chunks:
                active_store.upsert(newly_produced_chunks)
        vs_count = active_store.count()

    doc_type_counts = Counter(chunk.doc_type for chunk in ordered_chunks)
    access_counts = Counter(chunk.access_level for chunk in ordered_chunks)
    folder_counts = Counter(
        str(chunk.metadata.get("folder", "unknown")) for chunk in ordered_chunks
    )

    char_lengths = [len(chunk.text) for chunk in ordered_chunks]
    word_lengths = [len(chunk.text.split()) for chunk in ordered_chunks]
    total = len(ordered_chunks)

    return PipelineSummary(
        processed_files=processed_files,
        unchanged_files=unchanged_files,
        removed_files=len(removed_keys),
        filtered_chunks=filter_stats["dropped"],
        total_chunks=total,
        counts_by_doc_type=dict(sorted(doc_type_counts.items())),
        counts_by_access_level=dict(sorted(access_counts.items())),
        counts_by_folder=dict(sorted(folder_counts.items())),
        avg_chunk_chars=(sum(char_lengths) / total) if total else 0.0,
        max_chunk_chars=max(char_lengths) if total else 0,
        avg_chunk_words=(sum(word_lengths) / total) if total else 0.0,
        max_chunk_words=max(word_lengths) if total else 0,
        vector_store_count=vs_count,
        quarantined_chunks=len(quarantined_records),
        quarantined_records=tuple(quarantined_records),
    )


def format_summary(summary: PipelineSummary) -> str:
    """Format PipelineSummary into a readable CLI report."""
    lines = [
        "=== Ingestion Pipeline Summary ===",
        f"Files processed : {summary.processed_files}",
        f"Files unchanged : {summary.unchanged_files}",
        f"Files removed   : {summary.removed_files}",
        f"Chunks filtered : {summary.filtered_chunks}",
        f"Quarantined     : {summary.quarantined_chunks}",
        f"Total chunks    : {summary.total_chunks}",
        f"Vector store    : {summary.vector_store_count} indexed chunks",
        f"Avg chunk length: {summary.avg_chunk_chars:.1f} chars ({summary.avg_chunk_words:.1f} words)",
        f"Max chunk length: {summary.max_chunk_chars} chars ({summary.max_chunk_words} words)",
        "Chunks by doc_type:",
        *[f"  - {k}: {v}" for k, v in summary.counts_by_doc_type.items()],
        "Chunks by access_level:",
        *[f"  - {k}: {v}" for k, v in summary.counts_by_access_level.items()],
        "Chunks by folder:",
        *[f"  - {k}: {v}" for k, v in summary.counts_by_folder.items()],
    ]
    if summary.quarantined_records:
        lines.append("Quarantined chunks (excluded from chunks.jsonl & vector store):")
        for rec in summary.quarantined_records:
            lines.append(
                f"  - source={rec.source} | section={rec.section or '-'} | "
                f"rule={rec.matched_rule} | snippet={rec.matched_snippet}"
            )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for `python -m src.ingest.pipeline`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run corpus ingestion and chunking pipeline.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Rebuild all chunks from scratch instead of incremental update.",
    )
    parser.add_argument(
        "--corpus-config",
        type=Path,
        default=None,
        help="Optional path to corpus.yaml.",
    )
    args = parser.parse_args()

    cfg = load_corpus_config(args.corpus_config) if args.corpus_config else None
    summary = run_pipeline(full=args.full, corpus_config=cfg)
    print(format_summary(summary))


if __name__ == "__main__":
    main()
