"""Check exact embedding-tokenizer token counts across all ingested chunks.

Runs parsing, chunking, and structured record-card generation in memory
(without writing to any vector store or disk index), counts tokens with the
configured EMBED_MODEL tokenizer, prints distribution stats and the 10 longest
chunks, and exits non-zero if any chunk exceeds 512 tokens.
"""

from __future__ import annotations

import math
import os
import statistics
import sys
from pathlib import Path
from typing import Protocol

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import dotenv_values
from pydantic import ValidationError

from src.config import (
    CorpusConfig,
    DEFAULT_ENV_PATH,
    PROJECT_ROOT,
    load_corpus_config,
    load_env_config,
)
from src.ingest.chunk import chunk_sections
from src.ingest.parse import parse_file
from src.ingest.pipeline import discover_unstructured_files
from src.ingest.structured import ingest_structured_source
from src.schemas import Chunk

WARN_TOKEN_THRESHOLD: int = 480
MAX_TOKEN_LIMIT: int = 512


class TokenizerLike(Protocol):
    """Minimal protocol for a HuggingFace-compatible tokenizer."""

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs."""


def resolve_embed_model(env_path: Path | None = None) -> str:
    """Resolve EMBED_MODEL from .env / os.environ via src.config."""
    resolved_env = env_path if env_path is not None else DEFAULT_ENV_PATH
    try:
        return load_env_config(resolved_env).EMBED_MODEL
    except ValidationError:
        file_vals = dotenv_values(resolved_env) if resolved_env.exists() else {}
        candidate = (os.getenv("EMBED_MODEL") or file_vals.get("EMBED_MODEL") or "").strip()
        if candidate:
            return candidate
        raise RuntimeError(
            "EMBED_MODEL is not configured. Set EMBED_MODEL in .env or the process environment."
        ) from None


def collect_corpus_chunks(
    corpus_config: CorpusConfig, *, root: Path = PROJECT_ROOT
) -> list[Chunk]:
    """Run the ingestion chunkers in memory over unstructured and structured sources."""
    all_chunks: list[Chunk] = []

    for file_path in discover_unstructured_files(corpus_config, root=root):
        sections = parse_file(file_path)
        all_chunks.extend(
            chunk_sections(sections, source_path=file_path, corpus_config=corpus_config, root=root)
        )

    for src_cfg in corpus_config.structured_sources:
        raw_path = Path(src_cfg.path)
        resolved = raw_path if raw_path.is_absolute() else root / raw_path
        if not resolved.is_file():
            continue
        all_chunks.extend(ingest_structured_source(src_cfg, corpus_config, root=root))

    return all_chunks


def percentile_95(sorted_counts: list[int]) -> int:
    """Compute nearest-rank 95th percentile from a sorted non-empty list."""
    idx = min(len(sorted_counts) - 1, max(0, math.ceil(0.95 * len(sorted_counts)) - 1))
    return sorted_counts[idx]


def evaluate_chunk_tokens(
    chunks: list[Chunk],
    tokenizer: TokenizerLike,
    *,
    warn_threshold: int = WARN_TOKEN_THRESHOLD,
    max_limit: int = MAX_TOKEN_LIMIT,
) -> tuple[str, int]:
    """Count tokens per chunk, format report, and return (report_text, exit_code)."""
    if not chunks:
        return "Total chunks: 0\nNo chunks produced.", 0

    scored: list[tuple[int, Chunk]] = [
        (len(tokenizer.encode(chunk.text)), chunk) for chunk in chunks
    ]
    counts = sorted(tok for tok, _ in scored)

    total = len(counts)
    min_tok = counts[0]
    median_tok = statistics.median(counts)
    p95_tok = percentile_95(counts)
    max_tok = counts[-1]
    exceed_warn = sum(1 for c in counts if c > warn_threshold)
    exceed_max = sum(1 for c in counts if c > max_limit)

    top_10 = sorted(scored, key=lambda item: (-item[0], item[1].source, item[1].id))[:10]

    lines = [
        "=== Chunk Token Audit ===",
        f"Total chunks          : {total}",
        f"Min tokens            : {min_tok}",
        f"Median tokens         : {median_tok}",
        f"P95 tokens            : {p95_tok}",
        f"Max tokens            : {max_tok}",
        f"Chunks > {warn_threshold} tokens   : {exceed_warn}",
        f"Chunks > {max_limit} tokens   : {exceed_max}",
        "",
        "Top 10 longest chunks:",
    ]
    for rank, (tok_count, chunk) in enumerate(top_10, start=1):
        preview = chunk.text[:200].replace("\n", "\\n")
        lines.append(
            f"{rank:2d}. tokens={tok_count} | source={chunk.source} | "
            f"section={chunk.section or '<none>'} | preview={preview!r}"
        )

    exit_code = 1 if exceed_max > 0 else 0
    return "\n".join(lines), exit_code


def main() -> int:
    """Load config and tokenizer, audit corpus chunk tokens, and return exit status."""
    try:
        embed_model = resolve_embed_model()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print(
            "ERROR: 'transformers' is not installed in the active environment. "
            "Install transformers to run AutoTokenizer.from_pretrained.",
            file=sys.stderr,
        )
        return 2

    corpus_config = load_corpus_config()
    tokenizer = AutoTokenizer.from_pretrained(embed_model)
    chunks = collect_corpus_chunks(corpus_config)
    report, exit_code = evaluate_chunk_tokens(chunks, tokenizer)
    print(f"EMBED_MODEL           : {embed_model}")
    print(report)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
