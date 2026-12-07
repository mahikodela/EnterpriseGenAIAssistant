"""Structure-aware chunking with heading prefixes, table preservation, and hard token cap."""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from src.config import CorpusConfig, PROJECT_ROOT, get_env_config
from src.schemas import AccessLevel, Chunk, ParsedSection

MIN_CHUNK_WORDS: int = 20
MIN_DISTINCT_MEANINGFUL_WORDS: int = 15
HARD_TOKEN_CAP: int = 450

_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MERMAID_FENCE_RE = re.compile(r"^(?:```|~~~)\s*mermaid\b", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
        "by", "can", "did", "do", "does", "for", "from", "had", "has", "have",
        "if", "in", "into", "is", "it", "its", "may", "must", "no", "not",
        "of", "on", "or", "our", "should", "that", "the", "their", "these",
        "they", "this", "those", "to", "was", "we", "were", "will", "with",
        "you", "your",
    }
)
_LINK_PLACEHOLDERS: frozenset[str] = frozenset(
    {"link", "links", "here", "click", "click here", "see here", "url", "href"}
)


class TokenizerLike(Protocol):
    """Minimal tokenizer interface matching HuggingFace AutoTokenizer."""

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs."""


@lru_cache(maxsize=4)
def get_embed_tokenizer(model_name: str | None = None) -> TokenizerLike:
    """Load and cache the HuggingFace tokenizer for EMBED_MODEL."""
    from transformers import AutoTokenizer

    resolved_model = model_name or get_env_config().EMBED_MODEL
    try:
        return AutoTokenizer.from_pretrained(resolved_model, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(resolved_model)


def exact_token_count(text: str, tokenizer: TokenizerLike) -> int:
    """Count exact tokens for text using the configured embedding tokenizer."""
    if not text:
        return 0
    return len(tokenizer.encode(text))


def estimate_tokens(text: str) -> int:
    """Approximate token count as ceil(words * 1.3)."""
    words = len(text.split())
    if words == 0:
        return 0
    return math.ceil(words * 1.3)


def make_chunk_id(source: str, position: int) -> str:
    """Compute a deterministic chunk id from source path and position."""
    digest = hashlib.sha256(f"{source}::{position}".encode("utf-8")).hexdigest()
    return digest[:24]


def compute_content_hash(text: str) -> str:
    """Compute SHA-256 hex digest of chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_relative_source(path: Path, root: Path = PROJECT_ROOT) -> str:
    """Return forward-slash relative path if inside root, else normalized path."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def extract_top_folder(source: str, corpus_config: CorpusConfig) -> str:
    """Return the configured folder name (or top-level relative folder) for a path."""
    norm = source.replace("\\", "/").strip("/")
    for raw_dir in (*corpus_config.raw_paths.unstructured, *corpus_config.raw_paths.structured):
        prefix = raw_dir.replace("\\", "/").strip("/")
        if norm == prefix or norm.startswith(prefix + "/"):
            return Path(prefix).name
    parts = norm.split("/")
    return parts[0] if parts else ""


def resolve_access_level(source: str, corpus_config: CorpusConfig) -> AccessLevel:
    """Resolve access_level from folder_to_access_level using configured or top-level folder."""
    norm = source.replace("\\", "/").strip("/")

    best_match: tuple[int, AccessLevel] | None = None
    for folder_key, level in corpus_config.folder_to_access_level.items():
        clean_key = folder_key.replace("\\", "/").strip("/")
        if norm == clean_key or norm.startswith(clean_key + "/"):
            if best_match is None or len(clean_key) > best_match[0]:
                best_match = (len(clean_key), level)
    if best_match is not None:
        return best_match[1]

    top_folder = extract_top_folder(norm, corpus_config)
    if top_folder in corpus_config.folder_to_access_level:
        return corpus_config.folder_to_access_level[top_folder]

    for folder_key, level in corpus_config.folder_to_access_level.items():
        if Path(folder_key.replace("\\", "/").strip("/")).name == top_folder:
            return level

    raise KeyError(
        f"Could not resolve access_level for source {source!r} from folder_to_access_level"
    )


def _split_into_atomic_blocks(text: str) -> list[tuple[str, bool]]:
    """Split text into (block_text, is_table), dropping mermaid blocks and keeping tables."""
    lines = text.splitlines()
    blocks: list[tuple[str, bool]] = []
    idx = 0
    n = len(lines)

    while idx < n:
        line = lines[idx]
        if not line.strip():
            idx += 1
            continue

        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            is_mermaid = bool(_MERMAID_FENCE_RE.match(stripped))
            buf = [line]
            idx += 1
            while idx < n:
                buf.append(lines[idx])
                if lines[idx].lstrip().startswith(fence):
                    idx += 1
                    break
                idx += 1
            if not is_mermaid:
                blocks.append(("\n".join(buf).strip(), False))
            continue

        if _TABLE_LINE_RE.match(line):
            buf = [line]
            idx += 1
            while idx < n and _TABLE_LINE_RE.match(lines[idx]):
                buf.append(lines[idx])
                idx += 1
            blocks.append(("\n".join(buf), True))
            continue

        buf = [line]
        idx += 1
        while idx < n:
            nxt = lines[idx]
            if not nxt.strip():
                break
            nxt_stripped = nxt.lstrip()
            if nxt_stripped.startswith("```") or nxt_stripped.startswith("~~~"):
                break
            if _TABLE_LINE_RE.match(nxt):
                break
            buf.append(nxt)
            idx += 1
        blocks.append(("\n".join(buf).strip(), False))

    return blocks


def _split_oversized_table(table_text: str, budget_tokens: int) -> list[str]:
    """Split a large table strictly between whole rows, repeating header if helpful."""
    rows = table_text.splitlines()
    if len(rows) <= 1 or estimate_tokens(table_text) <= budget_tokens:
        return [table_text]

    has_header = len(rows) >= 2 and bool(_TABLE_SEP_RE.match(rows[1]))
    header_rows = rows[:2] if has_header else []
    data_rows = rows[2:] if has_header else rows
    header_tokens = estimate_tokens("\n".join(header_rows)) if header_rows else 0

    chunks: list[str] = []
    current: list[str] = list(header_rows)
    current_tokens = header_tokens

    for row in data_rows:
        row_tokens = estimate_tokens(row)
        has_data = len(current) > len(header_rows)
        if has_data and current_tokens + row_tokens > budget_tokens:
            chunks.append("\n".join(current))
            if header_rows and header_tokens + row_tokens <= budget_tokens:
                current = list(header_rows) + [row]
                current_tokens = header_tokens + row_tokens
            else:
                current = [row]
                current_tokens = row_tokens
        else:
            current.append(row)
            current_tokens += row_tokens

    if current and (len(current) > len(header_rows) or not chunks):
        chunks.append("\n".join(current))

    return chunks


def _split_oversized_paragraph(
    paragraph: str, budget_tokens: int, overlap_tokens: int
) -> list[str]:
    """Split a long paragraph on sentence boundaries (and words only if needed)."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    if len(sentences) <= 1:
        units = paragraph.split()
        joiner = " "
    else:
        units = []
        for sent in sentences:
            if estimate_tokens(sent) > budget_tokens:
                units.extend(sent.split())
            else:
                units.append(sent)
        joiner = " "

    chunks: list[str] = []
    current: list[str] = []

    for unit in units:
        candidate = joiner.join([*current, unit]) if current else unit
        if current and estimate_tokens(candidate) > budget_tokens:
            chunks.append(joiner.join(current))
            overlap: list[str] = []
            for prev_unit in reversed(current):
                tentative = joiner.join([prev_unit, *overlap]) if overlap else prev_unit
                if estimate_tokens(tentative) <= overlap_tokens:
                    overlap.insert(0, prev_unit)
                else:
                    break
            current = [*overlap, unit]
        else:
            current.append(unit)

    if current:
        chunks.append(joiner.join(current))

    return chunks


def _build_overlap_prefix(
    blocks: list[tuple[str, bool]], overlap_tokens: int
) -> list[tuple[str, bool]]:
    """Select trailing whole blocks (no table row splitting) fitting within overlap_tokens."""
    if overlap_tokens <= 0 or not blocks:
        return []
    selected: list[tuple[str, bool]] = []
    for block_text, is_table in reversed(blocks):
        if is_table:
            break
        candidate_text = "\n\n".join([block_text, *[b for b, _ in selected]])
        if estimate_tokens(candidate_text) <= overlap_tokens:
            selected.insert(0, (block_text, is_table))
        else:
            break
    return selected


def chunk_section(
    section: ParsedSection,
    *,
    budget_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, bool]]:
    """Split a single ParsedSection body into (body_text, is_table) pieces."""
    raw_blocks = _split_into_atomic_blocks(section.text)
    expanded_blocks: list[tuple[str, bool]] = []
    for block_text, is_table in raw_blocks:
        if estimate_tokens(block_text) <= budget_tokens:
            expanded_blocks.append((block_text, is_table))
        elif is_table:
            for part in _split_oversized_table(block_text, budget_tokens):
                expanded_blocks.append((part, True))
        else:
            for part in _split_oversized_paragraph(block_text, budget_tokens, overlap_tokens):
                expanded_blocks.append((part, False))

    pieces: list[tuple[str, bool]] = []
    current: list[tuple[str, bool]] = []

    for block_text, is_table in expanded_blocks:
        candidate = "\n\n".join([*[b for b, _ in current], block_text]) if current else block_text
        if current and estimate_tokens(candidate) > budget_tokens:
            joined = "\n\n".join(b for b, _ in current)
            has_table = any(tbl for _, tbl in current)
            pieces.append((joined, has_table))

            overlap_blocks = _build_overlap_prefix(current, overlap_tokens)
            if overlap_blocks:
                with_overlap = "\n\n".join([*[b for b, _ in overlap_blocks], block_text])
                if estimate_tokens(with_overlap) <= budget_tokens:
                    current = [*overlap_blocks, (block_text, is_table)]
                else:
                    current = [(block_text, is_table)]
            else:
                current = [(block_text, is_table)]
        else:
            current.append((block_text, is_table))

    if current:
        joined = "\n\n".join(b for b, _ in current)
        has_table = any(tbl for _, tbl in current)
        pieces.append((joined, has_table))

    return pieces


def _split_table_exact(
    table_text: str,
    *,
    heading_prefix: str,
    tokenizer: TokenizerLike,
    max_tokens: int,
) -> list[str]:
    """Split a Markdown table by row groups so every piece + header + prefix <= max_tokens."""
    rows = table_text.splitlines()
    if len(rows) <= 1:
        return [table_text]

    has_header = len(rows) >= 2 and bool(_TABLE_SEP_RE.match(rows[1]))
    header_rows = rows[:2] if has_header else []
    data_rows = rows[2:] if has_header else rows

    pieces: list[str] = []
    current: list[str] = list(header_rows)

    for row in data_rows:
        candidate_rows = [*current, row]
        candidate_full = f"{heading_prefix}\n\n" + "\n".join(candidate_rows)
        has_data = len(current) > len(header_rows)
        if has_data and exact_token_count(candidate_full, tokenizer) > max_tokens:
            pieces.append("\n".join(current))
            with_header = "\n".join([*header_rows, row])
            if header_rows and exact_token_count(f"{heading_prefix}\n\n{with_header}", tokenizer) <= max_tokens:
                current = [*header_rows, row]
            else:
                current = [row]
        else:
            current.append(row)

    if current and (len(current) > len(header_rows) or not pieces):
        pieces.append("\n".join(current))

    return pieces


def _split_units_exact(
    units: list[str],
    *,
    joiner: str,
    heading_prefix: str,
    tokenizer: TokenizerLike,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Pack text units with exact token cap and overlap."""
    pieces: list[str] = []
    current: list[str] = []

    for unit in units:
        if not unit:
            continue
        candidate_body = joiner.join([*current, unit]) if current else unit
        candidate_full = f"{heading_prefix}\n\n{candidate_body}"
        if current and exact_token_count(candidate_full, tokenizer) > max_tokens:
            pieces.append(joiner.join(current))
            overlap: list[str] = []
            for prev_unit in reversed(current):
                tentative = joiner.join([prev_unit, *overlap]) if overlap else prev_unit
                if exact_token_count(tentative, tokenizer) <= overlap_tokens:
                    overlap.insert(0, prev_unit)
                else:
                    break
            while overlap and exact_token_count(
                f"{heading_prefix}\n\n{joiner.join([*overlap, unit])}", tokenizer
            ) > max_tokens:
                overlap.pop(0)
            current = [*overlap, unit]
        else:
            current.append(unit)

    if current:
        pieces.append(joiner.join(current))
    return pieces


def _split_text_exact(
    text: str,
    *,
    heading_prefix: str,
    tokenizer: TokenizerLike,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split oversized non-table text by paragraph, line, sentence, or word with overlap."""
    if exact_token_count(f"{heading_prefix}\n\n{text}", tokenizer) <= max_tokens:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) > 1:
        expanded: list[str] = []
        for para in paragraphs:
            if exact_token_count(f"{heading_prefix}\n\n{para}", tokenizer) <= max_tokens:
                expanded.append(para)
            else:
                expanded.extend(
                    _split_text_exact(
                        para,
                        heading_prefix=heading_prefix,
                        tokenizer=tokenizer,
                        max_tokens=max_tokens,
                        overlap_tokens=overlap_tokens,
                    )
                )
        return _split_units_exact(
            expanded,
            joiner="\n\n",
            heading_prefix=heading_prefix,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1:
        expanded_lines: list[str] = []
        for ln in lines:
            if exact_token_count(f"{heading_prefix}\n\n{ln}", tokenizer) <= max_tokens:
                expanded_lines.append(ln)
            else:
                expanded_lines.extend(
                    _split_text_exact(
                        ln,
                        heading_prefix=heading_prefix,
                        tokenizer=tokenizer,
                        max_tokens=max_tokens,
                        overlap_tokens=overlap_tokens,
                    )
                )
        return _split_units_exact(
            expanded_lines,
            joiner="\n",
            heading_prefix=heading_prefix,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        expanded_sents: list[str] = []
        for sent in sentences:
            if exact_token_count(f"{heading_prefix}\n\n{sent}", tokenizer) <= max_tokens:
                expanded_sents.append(sent)
            else:
                expanded_sents.extend(
                    _split_text_exact(
                        sent,
                        heading_prefix=heading_prefix,
                        tokenizer=tokenizer,
                        max_tokens=max_tokens,
                        overlap_tokens=overlap_tokens,
                    )
                )
        return _split_units_exact(
            expanded_sents,
            joiner=" ",
            heading_prefix=heading_prefix,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

    words = text.split()
    if len(words) > 1:
        # Handle any single extraordinarily long unbroken token by slicing characters if needed.
        safe_words: list[str] = []
        for word in words:
            if exact_token_count(f"{heading_prefix}\n\n{word}", tokenizer) <= max_tokens:
                safe_words.append(word)
            else:
                step = max(20, len(word) // 2)
                for start in range(0, len(word), step):
                    safe_words.append(word[start : start + step])
        return _split_units_exact(
            safe_words,
            joiner=" ",
            heading_prefix=heading_prefix,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

    # Single unspaced token exceeding max_tokens: slice characters safely.
    chunks: list[str] = []
    remaining = text
    while remaining:
        if exact_token_count(f"{heading_prefix}\n\n{remaining}", tokenizer) <= max_tokens:
            chunks.append(remaining)
            break
        low, high = 1, len(remaining)
        best = 1
        while low <= high:
            mid = (low + high) // 2
            if exact_token_count(f"{heading_prefix}\n\n{remaining[:mid]}", tokenizer) <= max_tokens:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        chunks.append(remaining[:best])
        remaining = remaining[best:]
    return chunks


def _enforce_hard_token_cap(
    body_text: str,
    *,
    is_table: bool,
    heading_prefix: str,
    tokenizer: TokenizerLike,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, bool]]:
    """Ensure every emitted piece + heading_prefix fits within max_tokens."""
    if exact_token_count(f"{heading_prefix}\n\n{body_text}", tokenizer) <= max_tokens:
        return [(body_text, is_table)]

    if not is_table:
        parts = _split_text_exact(
            body_text,
            heading_prefix=heading_prefix,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        return [(part, False) for part in parts]

    # Mixed block (prose + table) or standalone table: re-split atomic blocks cleanly.
    results: list[tuple[str, bool]] = []
    for block_text, block_is_table in _split_into_atomic_blocks(body_text):
        if exact_token_count(f"{heading_prefix}\n\n{block_text}", tokenizer) <= max_tokens:
            results.append((block_text, block_is_table))
        elif block_is_table:
            for tbl_part in _split_table_exact(
                block_text,
                heading_prefix=heading_prefix,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
            ):
                if exact_token_count(f"{heading_prefix}\n\n{tbl_part}", tokenizer) <= max_tokens:
                    results.append((tbl_part, True))
                else:
                    for sub_part in _split_text_exact(
                        tbl_part,
                        heading_prefix=heading_prefix,
                        tokenizer=tokenizer,
                        max_tokens=max_tokens,
                        overlap_tokens=0,
                    ):
                        results.append((sub_part, True))
        else:
            for prose_part in _split_text_exact(
                block_text,
                heading_prefix=heading_prefix,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            ):
                results.append((prose_part, False))
    return results


def is_low_value_chunk(body_text: str, *, is_table: bool) -> bool:
    """Return True if a chunk is mostly link placeholders or too low-information."""
    if len(body_text.split()) < MIN_CHUNK_WORDS and not is_table:
        return True

    lines = body_text.splitlines()
    table_data_cells: list[str] = []
    non_sep_lines: list[str] = []
    in_table = False
    saw_header_row = False

    for line in lines:
        if _TABLE_SEP_RE.match(line):
            in_table = True
            continue
        if _TABLE_LINE_RE.match(line):
            cells = [cell.strip().lower() for cell in line.strip().strip("|").split("|")]
            if not in_table and not saw_header_row:
                saw_header_row = True
            else:
                table_data_cells.extend(c for c in cells if c)
            non_sep_lines.append(" ".join(cells))
        else:
            in_table = False
            saw_header_row = False
            non_sep_lines.append(line)

    if table_data_cells:
        placeholder_cells = sum(
            1 for cell in table_data_cells if cell in _LINK_PLACEHOLDERS
        )
        if placeholder_cells >= 2 and (placeholder_cells / len(table_data_cells)) >= 0.30:
            return True

    cleaned_body = " ".join(non_sep_lines)
    tokens = re.findall(r"[a-z0-9]+", cleaned_body.lower())
    if not tokens:
        return True

    placeholder_tokens = sum(1 for tok in tokens if tok in _LINK_PLACEHOLDERS)
    if placeholder_tokens >= 2 and (placeholder_tokens / len(tokens)) >= 0.25:
        return True

    meaningful_tokens = {
        tok
        for tok in tokens
        if tok not in _STOPWORDS
        and tok not in _LINK_PLACEHOLDERS
        and (len(tok) > 1 or tok.isdigit())
    }
    return len(meaningful_tokens) < MIN_DISTINCT_MEANINGFUL_WORDS


def chunk_sections(
    sections: list[ParsedSection],
    *,
    source_path: Path,
    corpus_config: CorpusConfig,
    root: Path = PROJECT_ROOT,
    filter_stats: dict[str, int] | None = None,
    tokenizer: TokenizerLike | None = None,
    max_tokens: int = HARD_TOKEN_CAP,
) -> list[Chunk]:
    """Convert parsed sections for a single file into Chunk models capped by exact tokens."""
    active_tokenizer = tokenizer if tokenizer is not None else get_embed_tokenizer()
    source = normalize_relative_source(source_path, root=root)
    doc_type = source_path.suffix.lower().lstrip(".") or "txt"
    access_level = resolve_access_level(source, corpus_config)
    top_folder = extract_top_folder(source, corpus_config)

    chunks: list[Chunk] = []
    position = 0

    for section in sections:
        heading_path = section.heading_path or [section.title]
        heading_prefix = " > ".join(heading_path)
        prefix_tokens = estimate_tokens(heading_prefix)
        body_budget = max(32, corpus_config.chunk_size - prefix_tokens)
        effective_overlap = min(corpus_config.chunk_overlap, max(0, body_budget // 2))

        for raw_body, raw_is_table in chunk_section(
            section,
            budget_tokens=body_budget,
            overlap_tokens=effective_overlap,
        ):
            capped_pieces = _enforce_hard_token_cap(
                raw_body,
                is_table=raw_is_table,
                heading_prefix=heading_prefix,
                tokenizer=active_tokenizer,
                max_tokens=max_tokens,
                overlap_tokens=effective_overlap,
            )
            for body_text, is_table in capped_pieces:
                if is_low_value_chunk(body_text, is_table=is_table):
                    if filter_stats is not None:
                        filter_stats["dropped"] = filter_stats.get("dropped", 0) + 1
                    continue

                full_text = f"{heading_prefix}\n\n{body_text}"
                chunks.append(
                    Chunk(
                        id=make_chunk_id(source, position),
                        text=full_text,
                        source=source,
                        page=section.page,
                        section=heading_path[-1],
                        doc_type=doc_type,
                        access_level=access_level,
                        content_hash=compute_content_hash(full_text),
                        metadata={
                            "title": section.title,
                            "heading_path": heading_path,
                            "chunk_index": position,
                            "folder": top_folder,
                            "is_table": is_table,
                        },
                    )
                )
                position += 1

    return chunks
