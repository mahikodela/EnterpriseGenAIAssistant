"""Unit tests for scripts/check_chunk_tokens.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_chunk_tokens import (
    collect_corpus_chunks,
    evaluate_chunk_tokens,
    resolve_embed_model,
)
from src.config import CorpusConfig, RawPathsConfig
from src.schemas import Chunk


class _WhitespaceTokenizer:
    def encode(self, text: str) -> list[int]:
        return [idx for idx, _ in enumerate(text.split())]


def _make_chunk(idx: int, word_count: int) -> Chunk:
    text = f"Doc > Section {idx}\n\n" + " ".join(f"word{i}" for i in range(word_count))
    return Chunk(
        id=f"id-{idx}",
        text=text,
        source=f"data/raw/unstructured/sec/doc_{idx}.md",
        page=None,
        section=f"Section {idx}",
        doc_type="md",
        access_level="internal",
        content_hash=f"hash-{idx}",
        metadata={"title": "Doc", "heading_path": ["Doc", f"Section {idx}"], "chunk_index": 0},
    )


def test_evaluate_chunk_tokens_passes_under_512_and_fails_over_512() -> None:
    tok = _WhitespaceTokenizer()
    ok_chunks = [_make_chunk(i, 100 + i * 20) for i in range(12)]
    report_ok, code_ok = evaluate_chunk_tokens(ok_chunks, tok)
    assert code_ok == 0
    assert "Total chunks          : 12" in report_ok
    assert "Top 10 longest chunks:" in report_ok

    # Chunk exceeding 512 tokens triggers non-zero exit code
    too_long = [*ok_chunks, _make_chunk(99, 520)]
    report_fail, code_fail = evaluate_chunk_tokens(too_long, tok)
    assert code_fail == 1
    assert "Chunks > 480 tokens   : 1" in report_fail
    assert "Chunks > 512 tokens   : 1" in report_fail
    assert "doc_99.md" in report_fail


def test_resolve_embed_model_and_in_memory_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("EMBED_MODEL=example/test-embed\n", encoding="utf-8")
    assert resolve_embed_model(env_file) == "example/test-embed"

    monkeypatch.delenv("EMBED_MODEL", raising=False)
    empty_env = tmp_path / ".empty.env"
    empty_env.write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError):
        resolve_embed_model(empty_env)

    folder = tmp_path / "data" / "raw" / "unstructured" / "pub"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "guide.md").write_text(
        "---\ntitle: Sample\n---\n\n"
        "Enterprise onboarding procedures cover security training, laptop configuration, "
        "account provisioning, badge registration, handbook review, manager introductions, "
        "policy acknowledgements, and first-week team orientation milestones.",
        encoding="utf-8",
    )
    cfg = CorpusConfig(
        corpus_name="tok_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={"emp": ["public"]},
        structured_sources=[],
        refusal_score_threshold=0.3,
        chunk_size=384,
        chunk_overlap=48,
    )
    collected = collect_corpus_chunks(cfg, root=tmp_path)
    assert len(collected) == 1
    assert not (tmp_path / "data" / "processed").exists()
