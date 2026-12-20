"""Unit tests for src/generation/llm.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.generation.llm import LLMClient, reset_rate_limiter


class _RateLimitError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _FakeModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=str(outcome))


def _make_fake_sdk(outcomes: list[object]) -> tuple[SimpleNamespace, _FakeModels]:
    models = _FakeModels(outcomes)
    return SimpleNamespace(models=models), models


def test_llm_disk_cache_keyed_by_model_and_prompt(tmp_path: Path) -> None:
    reset_rate_limiter()
    sdk, models = _make_fake_sdk(['{"answer": "first"}', '{"answer": "second"}'])
    client = LLMClient(
        api_key="test-key",
        model="model-a",
        cache_dir=tmp_path / "llm_cache",
        client=sdk,
    )

    out1 = client.generate("What is onboarding?")
    out2 = client.generate("What is onboarding?")
    assert out1 == '{"answer": "first"}'
    assert out2 == '{"answer": "first"}'
    assert len(models.calls) == 1

    # Different model name misses cache and calls SDK again
    out3 = client.generate("What is onboarding?", model="model-b")
    assert out3 == '{"answer": "second"}'
    assert len(models.calls) == 2


def test_llm_exponential_backoff_on_429_and_503(tmp_path: Path) -> None:
    reset_rate_limiter()
    sleeps: list[float] = []
    sdk, models = _make_fake_sdk(
        [
            _RateLimitError(429, "429 RESOURCE_EXHAUSTED"),
            _RateLimitError(503, "503 UNAVAILABLE"),
            "recovered-ok",
        ]
    )
    client = LLMClient(
        api_key="test-key",
        model="model-a",
        cache_dir=tmp_path / "llm_cache",
        client=sdk,
        base_backoff=0.5,
        max_retries=3,
        sleep_fn=sleeps.append,
    )

    result = client.generate("Retry test", use_cache=False)
    assert result == "recovered-ok"
    assert len(models.calls) == 3
    assert len(sleeps) == 2
    assert sleeps[0] < sleeps[1]

    # Non-retryable 400 error fails fast without backoff
    reset_rate_limiter()
    bad_sdk, bad_models = _make_fake_sdk([_RateLimitError(400, "400 INVALID_ARGUMENT")])
    bad_client = LLMClient(
        api_key="test-key",
        model="model-a",
        cache_dir=tmp_path / "llm_cache",
        client=bad_sdk,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(_RateLimitError):
        bad_client.generate("Bad request", use_cache=False)
    assert len(bad_models.calls) == 1


def test_llm_global_rpm_throttle(tmp_path: Path) -> None:
    reset_rate_limiter()
    clock = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    sdk, _ = _make_fake_sdk(["r1", "r2", "r3"])
    client = LLMClient(
        api_key="test-key",
        model="model-a",
        cache_dir=tmp_path / "llm_cache",
        rpm_limit=2,
        client=sdk,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )

    assert client.generate("p1", use_cache=False) == "r1"
    assert client.generate("p2", use_cache=False) == "r2"
    assert sleeps == []
    assert client.generate("p3", use_cache=False) == "r3"
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(60.0)


def test_llm_fails_fast_on_daily_quota_and_rejects_empty_or_blocked_responses(
    tmp_path: Path,
) -> None:
    reset_rate_limiter()
    sleeps: list[float] = []
    quota_sdk, quota_models = _make_fake_sdk(
        [
            _RateLimitError(
                429,
                "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            )
        ]
    )
    quota_client = LLMClient(
        api_key="test-key",
        model="model-a",
        cache_dir=tmp_path / "llm_cache",
        client=quota_sdk,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(_RateLimitError):
        quota_client.generate("Daily quota test", use_cache=False)
    assert len(quota_models.calls) == 1
    assert sleeps == []

    # Blocked/empty response raises ValueError without caching
    class _BlockedModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            return SimpleNamespace(
                text=None,
                candidates=[SimpleNamespace(finish_reason="SAFETY", content=None)],
            )

    blocked_client = LLMClient(
        api_key="test-key",
        model="model-a",
        cache_dir=tmp_path / "llm_cache",
        client=SimpleNamespace(models=_BlockedModels()),
    )
    with pytest.raises(ValueError, match="blocked or empty"):
        blocked_client.generate("Blocked prompt")
    assert list((tmp_path / "llm_cache").glob("*.json")) == []

    # Invalid JSON when response_mime_type='application/json' is NOT cached
    bad_json_sdk, _ = _make_fake_sdk(["not json {{{"])
    json_client = LLMClient(
        api_key="test-key",
        model="model-a",
        cache_dir=tmp_path / "llm_cache",
        client=bad_json_sdk,
    )
    assert json_client.generate("Prompt", response_mime_type="application/json") == "not json {{{"
    assert list((tmp_path / "llm_cache").glob("*.json")) == []


def test_llm_fallback_models_record_model_used_and_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    from src.config import CorpusConfig, DemoUserConfig, RawPathsConfig
    from src.generation.answer import answer_question
    from src.schemas import Chunk, QueryRequest, RetrievedChunk

    reset_rate_limiter()
    sdk, models = _make_fake_sdk(
        [
            _RateLimitError(
                429,
                "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            ),
            '{"answer": "Fallback worked [1].", "cited": [1], "can_answer": true}',
        ]
    )
    llm = LLMClient(
        api_key="test-key",
        model="primary-model",
        fallback_models=["fallback-model-1", "fallback-model-2"],
        cache_dir=tmp_path / "llm_cache",
        client=sdk,
    )
    cfg = CorpusConfig(
        corpus_name="fb_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={"employee": ["public"]},
        demo_users=[DemoUserConfig(username="e", password="p", role="employee")],
        structured_sources=[],
        refusal_score_threshold=0.2,
        chunk_size=384,
        chunk_overlap=48,
    )
    req = QueryRequest.model_validate(
        {"question": "Test fallback?", "role": "employee"},
        context={"corpus_config": cfg},
    )
    retrieved = [
        RetrievedChunk(
            chunk=Chunk(
                id="c1",
                text="Guide > Info\n\nFallback model verification content.",
                source="data/raw/unstructured/pub/guide.md",
                page=None,
                section="Info",
                doc_type="md",
                access_level="public",
                content_hash="h1",
                metadata={"title": "Guide"},
            ),
            score=0.9,
            retriever="dense",
        )
    ]

    with caplog.at_level(logging.INFO):
        resp = answer_question(
            req,
            corpus_config=cfg,
            retriever=lambda _q, _k, _lvls: retrieved,
            llm=llm,
        )

    assert resp.refused is False
    assert resp.model_used == "fallback-model-1"
    assert resp.metadata["model"] == "fallback-model-1"
    assert [c["model"] for c in models.calls] == ["primary-model", "fallback-model-1"]
    assert "fallback-model-1" in caplog.text


def test_thinking_output_caps_instrumentation_retry_budget_and_truncated_json(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    from google.genai import types
    from src.api.main import build_pipeline
    from src.config import CorpusConfig, DemoUserConfig, RawPathsConfig, clear_config_cache
    from src.obs.tracing import TraceStore
    from src.schemas import Chunk, QueryRequest, RetrievedChunk

    reset_rate_limiter()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEN_MODEL", "gemini-3.5-flash")
    monkeypatch.setenv("JUDGE_MODEL", "test-judge")
    monkeypatch.setenv("EMBED_MODEL", "test-embed")
    monkeypatch.setenv("RERANK_MODEL", "test-rerank")
    monkeypatch.setenv("AUTH_SECRET", "test-only-auth-secret-at-least-32-bytes-long")
    monkeypatch.setenv("PROMPT_CANARY", "test_canary_instr_1234")
    monkeypatch.setenv("GEN_THINKING_LEVEL", "minimal")
    monkeypatch.setenv("GEN_MAX_OUTPUT_TOKENS", "3072")
    monkeypatch.setenv("LLM_MAX_RETRY_SECONDS", "5")
    clear_config_cache()

    secret_prompt_marker = "SECRET_PROMPT_TEXT_MUST_NEVER_BE_LOGGED"
    sdk_calls: list[dict[str, object]] = []

    class _InstrModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            sdk_calls.append({"model": model, "contents": contents, "config": config})
            if len(sdk_calls) == 1:
                raise _RateLimitError(503, "503 UNAVAILABLE")
            return SimpleNamespace(
                text='{"answer": "Buddies help new hires [1].", "cited": [1], "can_answer": true}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100,
                    candidates_token_count=20,
                    thoughts_token_count=45,
                    total_token_count=165,
                ),
            )

    clock = [1000.0]

    def _fake_mono() -> float:
        return clock[0]

    def _fake_sleep(secs: float) -> None:
        clock[0] += secs

    llm = LLMClient(
        cache_dir=tmp_path / "llm_cache",
        client=SimpleNamespace(models=_InstrModels()),
        base_backoff=1.0,
        sleep_fn=_fake_sleep,
        monotonic_fn=_fake_mono,
    )
    cfg = CorpusConfig(
        corpus_name="cap_test",
        raw_paths=RawPathsConfig(unstructured=[str(tmp_path)], structured=[]),
        folder_to_access_level={"pub": "public"},
        roles={"employee": ["public"]},
        demo_users=[DemoUserConfig(username="e", password="p", role="employee")],
        structured_sources=[],
        refusal_score_threshold=0.2,
        chunk_size=384,
        chunk_overlap=48,
    )
    chunk = Chunk(
        id="c1",
        text=f"Onboarding > Buddies\n\n{secret_prompt_marker} Buddies help new hires.",
        source="pub/buddies.md",
        section="Buddies",
        doc_type="md",
        access_level="public",
        content_hash="h1",
        metadata={"title": "Onboarding"},
    )
    traces_db = tmp_path / "traces.db"
    pipe = build_pipeline(
        "dense_only",
        corpus_config=cfg,
        vector_store=SimpleNamespace(count=lambda: 1, embed_model="fake-embed"),  # type: ignore[arg-type]
        llm=llm,
        auth_db_path=tmp_path / "auth.db",
        auth_secret="test-only-auth-secret-at-least-32-bytes-long",
        traces_db_path=traces_db,
        prompt_canary="test_canary_instr_1234",
    )
    pipe.retriever = lambda _q, _k, _lvls: [
        RetrievedChunk(chunk=chunk, score=0.9, retriever="dense")
    ]

    with caplog.at_level(logging.INFO):
        req = QueryRequest.model_validate(
            {"question": "How do buddies help?", "role": "employee"},
            context={"corpus_config": cfg},
        )
        resp = pipe.query(req)

    assert resp.refused is False
    gen_cfg = sdk_calls[0]["config"]
    assert gen_cfg.max_output_tokens == 3072  # type: ignore[attr-defined]
    assert gen_cfg.thinking_config is not None  # type: ignore[attr-defined]
    assert gen_cfg.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL  # type: ignore[attr-defined]
    assert resp.metadata["attempts"] == 2
    assert resp.metadata["backoff_seconds"] >= 1.0
    assert "attempts=2" in caplog.text
    assert "thinking_tokens=45" in caplog.text
    assert secret_prompt_marker not in caplog.text
    assert "test_canary_instr_1234" not in caplog.text

    trace_row = TraceStore(traces_db).get_trace_row(resp.trace_id)
    assert trace_row is not None
    assert trace_row["attempts"] == 2
    assert trace_row["backoff_seconds"] >= 1.0
    assert trace_row["thinking_tokens"] == 45

    # Total retry budget exceeded -> quick llm_unavailable refusal
    budget_clock = [0.0]

    def _slow_mono() -> float:
        budget_clock[0] += 0.2
        return budget_clock[0]

    def _budget_sleep(secs: float) -> None:
        budget_clock[0] += secs

    timeout_sdk, _ = _make_fake_sdk(
        [_RateLimitError(503, "503 UNAVAILABLE") for _ in range(5)]
    )
    capped_llm = LLMClient(
        api_key="test-key",
        model="gemini-3.5-flash",
        cache_dir=tmp_path / "llm_cache2",
        client=timeout_sdk,
        base_backoff=2.0,
        max_retries=4,
        max_retry_seconds=3.0,
        sleep_fn=_budget_sleep,
        monotonic_fn=_slow_mono,
    )
    pipe.llm = capped_llm
    cap_resp = pipe.query(req)
    assert cap_resp.refused is True
    assert cap_resp.refusal_reason == "llm_unavailable"
    assert capped_llm.last_call_metrics["attempts"] == 2
    assert capped_llm.last_call_metrics["backoff_seconds"] <= 2.5
    assert budget_clock[0] < 4.2

    # Truncated JSON output due to output cap -> invalid_llm_json refusal (never crashes)
    trunc_sdk, _ = _make_fake_sdk(['{"answer": "Partial answer cut mid-sen'])
    pipe.llm = LLMClient(
        api_key="test-key",
        model="gemini-3.5-flash",
        cache_dir=tmp_path / "llm_cache3",
        client=trunc_sdk,
    )
    trunc_resp = pipe.query(req)
    assert trunc_resp.refused is True
    assert trunc_resp.refusal_reason == "invalid_llm_json"
