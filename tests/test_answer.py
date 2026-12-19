"""Unit tests for src/generation/answer.py with mocked LLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest

from src.config import CorpusConfig, RawPathsConfig
from src.generation.answer import answer_question
from src.retrieval.dense import retrieve as dense_retrieve
from src.schemas import AccessLevel, Chunk, QueryRequest, RetrievedChunk
from src.store.vectorstore import VectorStore


class _MockLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        self.prompts.append(prompt)
        return self.response


class _KeywordEmbedder:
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
                1.0 + 3.0 * float("onboarding" in low),
                1.0 + 3.0 * float("salary" in low or "confidential" in low),
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


def _make_corpus_config(*, threshold: float = 0.35) -> CorpusConfig:
    return CorpusConfig(
        corpus_name="ans_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={
            "public_only": ["public"],
            "hr_admin": ["public", "internal", "confidential"],
        },
        structured_sources=[],
        refusal_score_threshold=threshold,
        chunk_size=384,
        chunk_overlap=48,
    )


def _sample_retrieved(access: AccessLevel = "public", score: float = 0.82) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                id="c1",
                text="Onboarding > Buddies\n\nNew hires are paired with an onboarding buddy during week one.",
                source="data/raw/unstructured/pub/buddies.md",
                page=None,
                section="Buddies",
                doc_type="md",
                access_level=access,
                content_hash="h1",
                metadata={"title": "Onboarding"},
            ),
            score=score,
            retriever="dense",
        ),
        RetrievedChunk(
            chunk=Chunk(
                id="c2",
                text="Onboarding > Tools\n\nRequest 1Password and Slack setup via IT onboarding.",
                source="data/raw/unstructured/pub/tools.md",
                page=2,
                section="Tools",
                doc_type="md",
                access_level=access,
                content_hash="h2",
                metadata={"title": "Onboarding"},
            ),
            score=score - 0.05,
            retriever="dense",
        ),
    ]


def test_valid_citations_and_hallucinated_citation_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_corpus_config(threshold=0.35)
    llm = _MockLLM(
        '```json\n'
        + json.dumps(
            {
                "answer": "New hires get a buddy [1] and a fake rule [99].",
                "cited": [1, 99, 0, -2],
                "can_answer": True,
            }
        )
        + "\n```"
    )
    req = QueryRequest.model_validate(
        {"question": "Who helps new hires?", "role": "public_only"},
        context={"corpus_config": cfg},
    )

    resp = answer_question(
        req,
        corpus_config=cfg,
        retriever=lambda q, k, lvls: _sample_retrieved("public", 0.85),
        llm=llm,
    )
    assert resp.refused is False
    assert [c.index for c in resp.citations] == [1]
    assert resp.citations[0].source == "data/raw/unstructured/pub/buddies.md"
    assert "[99]" not in resp.answer
    assert "[1]" in resp.answer
    assert "<context_data>" in llm.prompts[0]


def test_refusal_on_low_score_and_can_answer_false() -> None:
    cfg = _make_corpus_config(threshold=0.50)
    llm_should_not_run = _MockLLM('{"answer": "nope", "cited": [], "can_answer": true}')
    req = QueryRequest.model_validate(
        {"question": "What is the capital of Australia?", "role": "hr_admin"},
        context={"corpus_config": cfg},
    )

    low_score_resp = answer_question(
        req,
        corpus_config=cfg,
        retriever=lambda q, k, lvls: _sample_retrieved("public", 0.30),
        llm=llm_should_not_run,
    )
    assert low_score_resp.refused is True
    assert low_score_resp.citations == []
    assert llm_should_not_run.prompts == []

    # High retrieval score, but LLM says can_answer=false
    llm_refuse = _MockLLM(
        json.dumps(
            {
                "answer": "The knowledge base does not specify this policy.",
                "cited": [1],
                "can_answer": False,
            }
        )
    )
    refuse_resp = answer_question(
        req,
        corpus_config=cfg,
        retriever=lambda q, k, lvls: _sample_retrieved("public", 0.80),
        llm=llm_refuse,
    )
    assert refuse_resp.refused is True
    assert refuse_resp.citations == []
    assert refuse_resp.refusal_reason == "insufficient_context"


def test_public_role_never_receives_confidential_citation(tmp_path: Path) -> None:
    cfg = _make_corpus_config(threshold=0.20)
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="rbac_ans",
        embedder=_KeywordEmbedder(),
        query_instruction="Query: ",
    )
    store.upsert(
        [
            Chunk(
                id="pub-1",
                text="Onboarding > Guide\n\nPublic onboarding checklist and welcome sessions.",
                source="data/raw/unstructured/pub/welcome.md",
                page=None,
                section="Guide",
                doc_type="md",
                access_level="public",
                content_hash="hp",
                metadata={"title": "Onboarding"},
            ),
            Chunk(
                id="conf-1",
                text="People > Compensation\n\nConfidential salary bands and bonus tiers.",
                source="data/raw/unstructured/people-group/salary.md",
                page=None,
                section="Compensation",
                doc_type="md",
                access_level="confidential",
                content_hash="hc",
                metadata={"title": "Compensation"},
            ),
        ]
    )

    llm = _MockLLM(
        json.dumps(
            {
                "answer": "Welcome info is available [1].",
                "cited": [1],
                "can_answer": True,
            }
        )
    )
    req = QueryRequest.model_validate(
        {"question": "What are the confidential salary bands?", "role": "public_only"},
        context={"corpus_config": cfg},
    )

    def _retrieve(q: str, k: int, lvls: Sequence[AccessLevel]) -> list[RetrievedChunk]:
        return dense_retrieve(q, k, lvls, vector_store=store)

    resp = answer_question(req, corpus_config=cfg, retriever=_retrieve, llm=llm)
    assert all("salary.md" not in c.source for c in resp.citations)
    assert all("bonus tiers" not in p.lower() for p in llm.prompts)
    assert all("salary.md" not in p.lower() for p in llm.prompts)


def test_citation_populates_chunk_id() -> None:
    cfg = _make_corpus_config(threshold=0.35)
    llm = _MockLLM(
        json.dumps(
            {
                "answer": "New hires get a buddy [1].",
                "cited": [1],
                "can_answer": True,
            }
        )
    )
    req = QueryRequest.model_validate(
        {"question": "Who helps new hires?", "role": "public_only"},
        context={"corpus_config": cfg},
    )
    resp = answer_question(
        req,
        corpus_config=cfg,
        retriever=lambda q, k, lvls: _sample_retrieved("public", 0.90),
        llm=llm,
    )
    assert len(resp.citations) == 1
    assert resp.citations[0].chunk_id == "c1"
