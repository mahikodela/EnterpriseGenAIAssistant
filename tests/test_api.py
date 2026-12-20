"""Unit tests for FastAPI endpoints in src/api/main.py."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import build_pipeline, create_app
from src.config import CorpusConfig, DemoUserConfig, RawPathsConfig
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


def test_api_health_roles_and_query(tmp_path: Path) -> None:
    cfg = CorpusConfig(
        corpus_name="api_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={
            "employee": ["public", "internal"],
            "hr_admin": ["public", "internal", "confidential"],
        },
        demo_users=[
            DemoUserConfig(username="emp_u", password="Emp@123", role="employee"),
            DemoUserConfig(username="hr_u", password="Hr@123", role="hr_admin"),
        ],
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

    pipeline = build_pipeline(
        corpus_config=cfg,
        vector_store=store,
        llm=_FakeLLM(),
        auth_db_path=tmp_path / "users.db",
        auth_secret="unit-test-secret-key-at-least-32-bytes",
    )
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
    assert roles.json()["roles"] == list(cfg.roles.keys())
    assert roles.json()["guest_role"] == "employee"

    # CORS allows configured UI origin only
    allowed_cors = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert allowed_cors.headers.get("access-control-allow-origin") == "http://localhost:8501"
    disallowed_cors = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in disallowed_cors.headers

    # Guest query (no Authorization header) works with lowest-privilege role
    resp = client.post(
        "/query",
        json={"question": "How do buddies help?"},
    )
    assert resp.status_code == 200
    parsed = AnswerResponse.model_validate(resp.json())
    assert parsed.refused is False
    assert len(parsed.citations) == 1
    assert parsed.latency_ms >= 0.0
    uuid.UUID(parsed.trace_id)

    # Empty question still returns 422
    bad_req = client.post("/query", json={"question": ""})
    assert bad_req.status_code == 422


def test_build_pipeline_fallbacks_enabled_only_when_requested(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEN_MODEL", "primary-m")
    monkeypatch.setenv("GEN_MODEL_FALLBACKS", "fb-m1, fb-m2, primary-m")
    monkeypatch.setenv("JUDGE_MODEL", "judge-m")
    monkeypatch.setenv("EMBED_MODEL", "embed-m")
    monkeypatch.setenv("RERANK_MODEL", "rerank-m")
    monkeypatch.setenv("AUTH_SECRET", "test-only-auth-secret-at-least-32-bytes-long")
    monkeypatch.setenv("PROMPT_CANARY", "test-canary-secret-value")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))

    import src.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "DEFAULT_ENV_PATH", tmp_path / ".missing.env")
    cfg_mod.clear_config_cache()

    cfg = CorpusConfig(
        corpus_name="fb_pipe",
        raw_paths=RawPathsConfig(unstructured=[], structured=[]),
        folder_to_access_level={},
        roles={"employee": ["public"]},
        demo_users=[DemoUserConfig(username="e", password="p", role="employee")],
        structured_sources=[],
        refusal_score_threshold=0.5,
        chunk_size=384,
        chunk_overlap=48,
    )
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="fb_chunks",
        embedder=_FakeEmbedder(),
        query_instruction="",
    )

    eval_pipe = build_pipeline("dense_only", corpus_config=cfg, vector_store=store)
    assert eval_pipe.llm.fallback_models == ()  # type: ignore[attr-defined]

    api_pipe = build_pipeline(
        "dense_only",
        corpus_config=cfg,
        vector_store=store,
        enable_model_fallbacks=True,
    )
    assert api_pipe.llm.fallback_models == ("fb-m1", "fb-m2")  # type: ignore[attr-defined]
