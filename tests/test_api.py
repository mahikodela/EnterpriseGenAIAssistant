"""Unit tests for FastAPI endpoints in src/api/main.py."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import build_pipeline, create_app
from src.config import CorpusConfig, RawPathsConfig
from src.schemas import AnswerResponse, Chunk
from src.store.vectorstore import VectorStore


class _FakeEmbedder:
    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        return [[1.0, 0.0] for _ in sentences]


class _FakeLLM:
    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        return json.dumps(
            {
                "answer": "Employees get onboarding buddy guidance [1].",
                "cited": [1],
                "can_answer": True,
            }
        )


def test_api_health_roles_and_query(tmp_path: Path, monkeypatch) -> None:
    cfg = CorpusConfig(
        corpus_name="api_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={"employee": ["public", "internal"], "hr_admin": ["public", "internal", "confidential"]},
        structured_sources=[],
        refusal_score_threshold=0.2,
        chunk_size=384,
        chunk_overlap=48,
    )
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="api_chunks",
        embedder=_FakeEmbedder(),
        query_instruction="",
    )
    store.upsert(
        [
            Chunk(
                id="c1",
                text="Onboarding > Buddies\n\nBuddies help new employees during week one.",
                source="data/raw/unstructured/pub/buddies.md",
                page=None,
                section="Buddies",
                doc_type="md",
                access_level="public",
                content_hash="h1",
                metadata={"title": "Onboarding"},
            )
        ]
    )

    # Point QueryRequest's role validator at the same test corpus config
    import src.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "get_corpus_config", lambda: cfg)

    pipeline = build_pipeline(corpus_config=cfg, vector_store=store, llm=_FakeLLM())
    client = TestClient(create_app(pipeline))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "corpus_name": "api_test",
        "indexed_chunks": 1,
    }

    roles = client.get("/roles")
    assert roles.status_code == 200
    assert roles.json()["roles"] == cfg.roles

    resp = client.post(
        "/query",
        json={"question": "How do buddies help?", "role": "employee"},
    )
    assert resp.status_code == 200
    parsed = AnswerResponse.model_validate(resp.json())
    assert parsed.refused is False
    assert len(parsed.citations) == 1
    assert parsed.latency_ms >= 0.0
    uuid.UUID(parsed.trace_id)

    bad_role = client.post(
        "/query",
        json={"question": "How do buddies help?", "role": "invalid_role"},
    )
    assert bad_role.status_code == 422
