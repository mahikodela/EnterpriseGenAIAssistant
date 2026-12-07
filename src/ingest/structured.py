"""Generic structured data ingestion for SQLite databases and CSV files."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import CorpusConfig, PROJECT_ROOT, StructuredSourceConfig
from src.ingest.chunk import (
    compute_content_hash,
    extract_top_folder,
    make_chunk_id,
    normalize_relative_source,
)
from src.schemas import AccessLevel, Chunk

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _format_record_card(
    table_name: str,
    columns: list[str],
    row: dict[str, Any],
    description: str | None,
) -> str:
    """Format a single structured row into a natural-language record card."""
    pairs: list[tuple[str, str]] = []
    for col in columns:
        val = row.get(col)
        if val is None or str(val).strip() == "":
            continue
        pairs.append((col, str(val).strip()))

    if not pairs:
        body = f"Table {table_name}: empty record."
    elif len(pairs) == 1:
        col0, val0 = pairs[0]
        body = f"Table {table_name}: record with {col0} {val0}".rstrip(".") + "."
    else:
        col0, val0 = pairs[0]
        rest = ", ".join(f"{col} {val}" for col, val in pairs[1:])
        body = f"Table {table_name}: record with {col0} {val0} has {rest}".rstrip(".") + "."

    header = f"{table_name}" if not description else f"{table_name}\n{description}"
    return f"{header}\n\n{body}"


def _try_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _build_summary_cards(
    table_name: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    description: str | None,
) -> list[str]:
    """Generate generic summary cards for large tables based on row & column stats."""
    heading = f"{table_name} > Summary"
    header = heading if not description else f"{heading}\n{description}"
    cards: list[str] = []

    overview_parts: list[str] = [
        f"Table {table_name} summary: total {len(rows)} rows with columns {', '.join(columns)}."
    ]
    for col in columns:
        non_empty = [row.get(col) for row in rows if row.get(col) not in (None, "")]
        if not non_empty:
            continue
        nums = [_try_float(v) for v in non_empty]
        if all(n is not None for n in nums):
            clean_nums = [n for n in nums if n is not None]
            avg_val = sum(clean_nums) / len(clean_nums)
            overview_parts.append(
                f"Column {col} ranges from {min(clean_nums):g} to {max(clean_nums):g} "
                f"(average {avg_val:.2f}, {len(clean_nums)} non-null values)."
            )
        elif all(_ISO_DATE_RE.match(str(v).strip()) for v in non_empty):
            dates = [str(v).strip() for v in non_empty]
            overview_parts.append(
                f"Date column {col} spans from {min(dates)} to {max(dates)}."
            )

    cards.append(f"{header}\n\n" + " ".join(overview_parts))

    # Categorical distribution cards for low-cardinality columns
    for col in columns:
        values = [str(row[col]).strip() for row in rows if row.get(col) not in (None, "")]
        if not values:
            continue
        if all(_try_float(v) is not None for v in values):
            continue
        counts = Counter(values)
        if 2 <= len(counts) <= 20 and len(counts) < len(rows) * 0.5:
            dist_str = ", ".join(
                f"{val} ({cnt})" for val, cnt in counts.most_common()
            )
            cards.append(
                f"{header}\n\n"
                f"Table {table_name} distribution for {col} "
                f"({len(counts)} distinct values across {len(values)} records): {dist_str}."
            )

    return cards


def _read_sqlite_tables(
    db_path: Path,
) -> list[tuple[str, list[str], list[dict[str, Any]]]]:
    """Introspect all user tables and rows in a SQLite database."""
    tables: list[tuple[str, list[str], list[dict[str, Any]]]] = []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        table_names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        ]
        for table_name in table_names:
            quoted = '"' + table_name.replace('"', '""') + '"'
            col_rows = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
            columns = [str(col[1]) for col in col_rows]
            data_rows = [
                {col: row[col] for col in columns}
                for row in conn.execute(f"SELECT * FROM {quoted}").fetchall()
            ]
            tables.append((table_name, columns, data_rows))
    return tables


def _read_csv_table(
    csv_path: Path,
) -> list[tuple[str, list[str], list[dict[str, Any]]]]:
    """Load a single CSV file as a named table."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return [(csv_path.stem, columns, rows)]


def ingest_structured_source(
    source_config: StructuredSourceConfig,
    corpus_config: CorpusConfig,
    *,
    root: Path = PROJECT_ROOT,
) -> list[Chunk]:
    """Convert a configured SQLite or CSV source into record and summary Chunks."""
    raw_path = Path(source_config.path)
    resolved_path = raw_path if raw_path.is_absolute() else root / raw_path
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Structured source not found: {resolved_path}")

    source_rel = normalize_relative_source(resolved_path, root=root)
    top_folder = extract_top_folder(source_rel, corpus_config)
    access_level: AccessLevel = (
        source_config.access_level or corpus_config.structured_access_level
    )

    if source_config.type == "sqlite":
        tables = _read_sqlite_tables(resolved_path)
    else:
        tables = _read_csv_table(resolved_path)

    chunks: list[Chunk] = []
    for table_name, columns, rows in tables:
        description = corpus_config.table_descriptions.get(table_name)
        position = 0

        for row in rows:
            card_text = _format_record_card(table_name, columns, row, description)
            chunks.append(
                Chunk(
                    id=make_chunk_id(f"structured::{source_rel}::{table_name}", position),
                    text=card_text,
                    source=table_name,
                    page=None,
                    section=table_name,
                    doc_type="structured",
                    access_level=access_level,
                    content_hash=compute_content_hash(card_text),
                    metadata={
                        "title": table_name,
                        "heading_path": [table_name],
                        "chunk_index": position,
                        "folder": top_folder,
                        "table": table_name,
                        "record_kind": "row",
                        "source_file": source_rel,
                    },
                )
            )
            position += 1

        if len(rows) >= corpus_config.summary_row_threshold:
            for summary_text in _build_summary_cards(
                table_name, columns, rows, description
            ):
                chunks.append(
                    Chunk(
                        id=make_chunk_id(
                            f"structured::{source_rel}::{table_name}", position
                        ),
                        text=summary_text,
                        source=table_name,
                        page=None,
                        section="Summary",
                        doc_type="structured",
                        access_level=access_level,
                        content_hash=compute_content_hash(summary_text),
                        metadata={
                            "title": table_name,
                            "heading_path": [table_name, "Summary"],
                            "chunk_index": position,
                            "folder": top_folder,
                            "table": table_name,
                            "record_kind": "summary",
                            "source_file": source_rel,
                        },
                    )
                )
                position += 1

    return chunks
