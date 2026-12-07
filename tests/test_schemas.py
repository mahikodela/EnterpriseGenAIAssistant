"""Unit tests for src/schemas.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.config import clear_config_cache
from src.schemas import (
    AnswerResponse,
    Chunk,
    Citation,
    QueryRequest,
    RetrievedChunk,
)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_config_cache()


def test_chunk_and_retrieved_chunk_roundtrip() -> None:
    chunk = Chunk(
        id="doc1_0",
        text="Sample policy text.",
        source="docs/policy.pdf",
        page=2,
        section="Overview",
        doc_type="pdf",
        access_level="internal",
        content_hash="abc123",
        metadata={"lang": "en"},
    )
    retrieved = RetrievedChunk(chunk=chunk, score=0.87, retriever="dense")
    assert retrieved.chunk.access_level == "internal"
    assert retrieved.score == pytest.approx(0.87)

    with pytest.raises(ValidationError):
        Chunk(
            id="bad",
            text="Text",
            source="src",
            doc_type="txt",
            access_level="restricted",  # type: ignore[arg-type]
            content_hash="hash",
        )


def test_citation_and_answer_response() -> None:
    citation = Citation(
        index=1,
        source="docs/guide.md",
        page=None,
        section="Intro",
        snippet="Relevant snippet",
    )
    response = AnswerResponse(
        answer="Grounded answer [1].",
        citations=[citation],
        refused=False,
        refusal_reason=None,
        confidence=0.92,
        trace_id="trace-001",
        latency_ms=145.5,
    )
    assert response.citations[0].index == 1
    assert response.refused is False


def test_query_request_validates_role_against_corpus_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    req = QueryRequest(
        question="What is the retention policy?",
        role="employee",
        session_id="sess-1",
        history=[{"role": "user", "content": "hi"}],
    )
    assert req.role == "employee"

    with pytest.raises(ValidationError):
        QueryRequest(question="What is the retention policy?", role="unknown_role")

    custom_yaml = tmp_path / "custom_corpus.yaml"
    custom_yaml.write_text(
        yaml.safe_dump(
            {
                "corpus_name": "custom",
                "raw_paths": {"unstructured": [], "structured": []},
                "folder_to_access_level": {},
                "roles": {"analyst": ["public", "internal"]},
                "structured_sources": [],
                "refusal_score_threshold": 0.3,
                "chunk_size": 300,
                "chunk_overlap": 30,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CORPUS_CONFIG_PATH", str(custom_yaml))
    clear_config_cache()

    custom_req = QueryRequest(question="Summarize metrics", role="analyst")
    assert custom_req.role == "analyst"

    with pytest.raises(ValidationError):
        QueryRequest(question="Summarize metrics", role="employee")
