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


def _make_sample_corpus_and_chunks() -> tuple[object, list[object]]:
    from src.config import CorpusConfig, DemoUserConfig, RawPathsConfig
    from src.schemas import Chunk, RetrievedChunk

    cfg = CorpusConfig(
        corpus_name="backup_chain_test",
        raw_paths=RawPathsConfig(unstructured=[], structured=[]),
        folder_to_access_level={"pub": "public"},
        roles={"employee": ["public"]},
        demo_users=[DemoUserConfig(username="e", password="p", role="employee")],
        structured_sources=[],
        refusal_score_threshold=0.2,
        chunk_size=384,
        chunk_overlap=48,
    )
    retrieved = [
        RetrievedChunk(
            chunk=Chunk(
                id="c1",
                text="Handbook > Leave\n\nEmployees receive 20 days of paid annual leave.",
                source="pub/leave.md",
                page=None,
                section="Leave",
                doc_type="md",
                access_level="public",
                content_hash="h1",
                metadata={"title": "Leave"},
            ),
            score=0.92,
            retriever="dense",
        )
    ]
    return cfg, retrieved


def test_primary_429_and_daily_quota_skip_fall_through_to_fallback_gemini(
    tmp_path: Path,
) -> None:
    reset_rate_limiter()
    # 1) Non-daily 429 on primary exhausts primary retries and falls through to fallback-g1
    sdk_429, models_429 = _make_fake_sdk(
        [
            _RateLimitError(429, "429 RESOURCE_EXHAUSTED"),
            _RateLimitError(429, "429 RESOURCE_EXHAUSTED"),
            '{"answer": "Fallback handled 429 [1].", "cited": [1], "can_answer": true}',
        ]
    )
    sleeps: list[float] = []
    client_429 = LLMClient(
        api_key="test-key",
        model="primary-g",
        fallback_models=("fallback-g1",),
        cache_dir=tmp_path / "c1",
        client=sdk_429,
        max_retries=1,
        base_backoff=0.05,
        sleep_fn=sleeps.append,
    )
    text, used, cached, _ = client_429.generate_with_metadata(
        "Leave question", response_mime_type="application/json"
    )
    assert '"Fallback handled 429 [1]."' in text
    assert used == "fallback-g1"
    assert cached is False
    assert [c["model"] for c in models_429.calls] == ["primary-g", "primary-g", "fallback-g1"]
    assert len(sleeps) == 1

    # 2) Daily-quota error skips retries completely (0 sleeps, 1 call on primary)
    reset_rate_limiter()
    daily_sleeps: list[float] = []
    sdk_daily, models_daily = _make_fake_sdk(
        [
            _RateLimitError(
                429,
                "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            ),
            '{"answer": "Daily fallback [1].", "cited": [1], "can_answer": true}',
        ]
    )
    client_daily = LLMClient(
        api_key="test-key",
        model="primary-g",
        fallback_models=("fallback-g1",),
        cache_dir=tmp_path / "c2",
        client=sdk_daily,
        max_retries=4,
        sleep_fn=daily_sleeps.append,
    )
    _, used_daily, _, _ = client_daily.generate_with_metadata(
        "Leave question daily", response_mime_type="application/json"
    )
    assert used_daily == "fallback-g1"
    assert daily_sleeps == []
    assert [c["model"] for c in models_daily.calls] == ["primary-g", "fallback-g1"]


def test_backup_provider_answers_drops_hallucinated_citations_hides_keys_and_traces_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    import httpx
    from src.api.main import build_pipeline
    from src.obs.tracing import TraceStore
    from src.schemas import QueryRequest

    reset_rate_limiter()
    cfg, retrieved = _make_sample_corpus_and_chunks()
    backup_secret = "sk-backup-super-secret-value-9999"
    primary_secret = "gemini-primary-secret-value-8888"
    backup_url = "https://backup-endpoint.example.test/v1/secret-path"

    # Both primary and fallback Gemini models fail (daily quota + timeout)
    sdk, sdk_models = _make_fake_sdk(
        [
            _RateLimitError(429, "429 RESOURCE_EXHAUSTED PERDAY"),
            TimeoutError("Request timed out"),
        ]
    )
    post_calls: list[dict[str, object]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, object], timeout: object) -> httpx.Response:
        post_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        req = httpx.Request("POST", url)
        # Backup returns a hallucinated citation [99] alongside valid citation [1]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"answer": "Annual leave is 20 days [1][99].", "cited": [1, 99], "can_answer": true}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 18, "total_tokens": 68},
            },
            request=req,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("GEMINI_API_KEY", primary_secret)
    monkeypatch.setenv("GEN_MODEL", "primary-g")
    monkeypatch.setenv("GEN_FALLBACK_MODELS", "fallback-g")
    monkeypatch.setenv("JUDGE_MODEL", "judge-g")
    monkeypatch.setenv("EMBED_MODEL", "embed-m")
    monkeypatch.setenv("RERANK_MODEL", "rerank-m")
    monkeypatch.setenv("AUTH_SECRET", "test-only-auth-secret-at-least-32-bytes-long")
    monkeypatch.setenv("PROMPT_CANARY", "test_canary_backup_1234")
    monkeypatch.setenv("BACKUP_LLM_ENABLED", "true")
    monkeypatch.setenv("BACKUP_LLM_BASE_URL", backup_url)
    monkeypatch.setenv("BACKUP_LLM_API_KEY", backup_secret)
    monkeypatch.setenv("BACKUP_LLM_MODEL", "backup-compat-model")

    llm = LLMClient(
        api_key=primary_secret,
        model="primary-g",
        fallback_models=("fallback-g",),
        backup_enabled=True,
        backup_base_url=backup_url,
        backup_api_key=backup_secret,
        backup_model="backup-compat-model",
        cache_dir=tmp_path / "backup_cache",
        max_retries=0,
        client=sdk,
    )
    traces_db = tmp_path / "traces.db"
    pipe = build_pipeline(
        "dense_only",
        corpus_config=cfg,  # type: ignore[arg-type]
        vector_store=SimpleNamespace(count=lambda: 1, embed_model="fake-embed"),  # type: ignore[arg-type]
        llm=llm,
        auth_db_path=tmp_path / "auth.db",
        auth_secret="test-only-auth-secret-at-least-32-bytes-long",
        traces_db_path=traces_db,
        prompt_canary="test_canary_backup_1234",
    )
    pipe.retriever = lambda _q, _k, _lvls: retrieved  # type: ignore[assignment]

    with caplog.at_level(logging.INFO):
        req = QueryRequest.model_validate(
            {"question": "How much annual leave?", "role": "employee"},
            context={"corpus_config": cfg},
        )
        resp = pipe.query(req)

    assert resp.refused is False
    assert resp.model_used == "backup-compat-model"
    # Hallucinated citation [99] dropped; only [1] kept
    assert [c.index for c in resp.citations] == [1]
    assert "[99]" not in resp.answer
    assert "[1]" in resp.answer

    # Request appended /chat/completions and requested JSON output
    assert len(post_calls) == 1
    assert post_calls[0]["url"] == f"{backup_url}/chat/completions"
    assert post_calls[0]["headers"] == {
        "Authorization": f"Bearer {backup_secret}",
        "Content-Type": "application/json",
    }
    sent_json = post_calls[0]["json"]
    assert isinstance(sent_json, dict)
    assert sent_json["model"] == "backup-compat-model"
    assert sent_json["response_format"] == {"type": "json_object"}
    assert [c["model"] for c in sdk_models.calls] == ["primary-g", "fallback-g"]

    # Trace records backup model_used and usage without leaking secrets
    row = TraceStore(traces_db).get_trace_row(resp.trace_id)
    assert row is not None
    assert row["model_used"] == "backup-compat-model"
    assert row["total_tokens"] == 68
    assert backup_secret not in repr(row)
    assert primary_secret not in repr(row)
    assert backup_secret not in caplog.text
    assert primary_secret not in caplog.text
    assert "secret-path" not in caplog.text
    assert "backup-compat-model" in caplog.text

    # Subsequent identical request hits disk cache with 0 outbound calls (even though primary is in cooldown)
    calls_before_cache = llm.uncached_calls
    cached_resp = pipe.query(req)
    assert cached_resp.refused is False
    assert cached_resp.model_used == "backup-compat-model"
    assert llm.uncached_calls == calls_before_cache


def test_backup_disabled_and_misconfigured_yield_llm_unavailable_safely(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    from src.generation.answer import answer_question
    from src.schemas import QueryRequest

    reset_rate_limiter()
    cfg, retrieved = _make_sample_corpus_and_chunks()

    # 1) Backup disabled -> all primary models failing yields llm_unavailable (never caches failure)
    sdk_disabled, _ = _make_fake_sdk([_RateLimitError(429, "429 RESOURCE_EXHAUSTED PERDAY")])
    llm_disabled = LLMClient(
        api_key="test-key",
        model="primary-g",
        backup_enabled=False,
        cache_dir=tmp_path / "cache_disabled",
        client=sdk_disabled,
    )
    req = QueryRequest.model_validate(
        {"question": "Leave policy?", "role": "employee"},
        context={"corpus_config": cfg},
    )
    resp_disabled = answer_question(
        req,
        corpus_config=cfg,  # type: ignore[arg-type]
        retriever=lambda _q, _k, _lvls: retrieved,  # type: ignore[assignment]
        llm=llm_disabled,
    )
    assert resp_disabled.refused is True
    assert resp_disabled.refusal_reason == "llm_unavailable"
    assert list((tmp_path / "cache_disabled").glob("*.json")) == []

    # 2) Backup enabled=true but missing API_KEY / MODEL / BASE_URL -> logs warning, treated as disabled
    reset_rate_limiter()
    sdk_mis, _ = _make_fake_sdk([_RateLimitError(429, "429 RESOURCE_EXHAUSTED PERDAY")])
    with caplog.at_level(logging.WARNING):
        llm_mis = LLMClient(
            api_key="test-key",
            model="primary-g",
            backup_enabled=True,
            backup_base_url="https://backup.example.test/v1",
            backup_api_key="",
            backup_model="",
            cache_dir=tmp_path / "cache_mis",
            client=sdk_mis,
        )
    assert llm_mis.backup_enabled is False
    assert "treating backup LLM provider as disabled" in caplog.text
    resp_mis = answer_question(
        req,
        corpus_config=cfg,  # type: ignore[arg-type]
        retriever=lambda _q, _k, _lvls: retrieved,  # type: ignore[assignment]
        llm=llm_mis,
    )
    assert resp_mis.refused is True
    assert resp_mis.refusal_reason == "llm_unavailable"


def test_cooldown_skips_exhausted_model_and_respects_shared_retry_budget(
    tmp_path: Path,
) -> None:
    reset_rate_limiter()
    clock = [100.0]

    def fake_mono() -> float:
        return clock[0]

    def fake_sleep(secs: float) -> None:
        clock[0] += secs

    # Exhaust primary-g with daily quota; second request skips primary-g immediately during cooldown
    sdk_cd, models_cd = _make_fake_sdk(
        [
            _RateLimitError(429, "429 RESOURCE_EXHAUSTED PERDAY"),
            '{"answer": "Fallback 1.", "cited": [1], "can_answer": true}',
            '{"answer": "Fallback 2.", "cited": [1], "can_answer": true}',
            '{"answer": "Primary recovered.", "cited": [1], "can_answer": true}',
        ]
    )
    client = LLMClient(
        api_key="test-key",
        model="primary-g",
        fallback_models=("fallback-g",),
        cooldown_seconds=600.0,
        cache_dir=tmp_path / "cd_cache",
        client=sdk_cd,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    _, m1, _, _ = client.generate_with_metadata("Q1")
    assert m1 == "fallback-g"
    assert [c["model"] for c in models_cd.calls] == ["primary-g", "fallback-g"]

    # 100s later (< 600s cooldown): primary-g is skipped with ZERO calls to it
    clock[0] += 100.0
    _, m2, _, _ = client.generate_with_metadata("Q2")
    assert m2 == "fallback-g"
    assert [c["model"] for c in models_cd.calls] == ["primary-g", "fallback-g", "fallback-g"]

    # After 600s cooldown expires: primary-g is tried again
    clock[0] += 550.0
    _, m3, _, _ = client.generate_with_metadata("Q3")
    assert m3 == "primary-g"

    # Shared retry budget across the whole chain stops once budget is spent
    reset_rate_limiter()
    budget_clock = [0.0]

    def b_mono() -> float:
        budget_clock[0] += 0.1
        return budget_clock[0]

    def b_sleep(secs: float) -> None:
        budget_clock[0] += secs

    sdk_budget, budget_models = _make_fake_sdk(
        [_RateLimitError(503, "503 UNAVAILABLE") for _ in range(10)]
    )
    budget_client = LLMClient(
        api_key="test-key",
        model="primary-g",
        fallback_models=("fallback-g1", "fallback-g2"),
        cooldown_seconds=0.0,
        max_retry_seconds=3.5,
        max_retries=1,
        base_backoff=1.0,
        cache_dir=tmp_path / "budget_cache",
        client=sdk_budget,
        sleep_fn=b_sleep,
        monotonic_fn=b_mono,
    )
    with pytest.raises(TimeoutError, match="retry budget"):
        budget_client.generate_with_metadata("Budget question")
    assert budget_client.last_call_metrics["backoff_seconds"] <= 3.5
    assert [c["model"] for c in budget_models.calls] == [
        "primary-g",
        "primary-g",
        "fallback-g1",
        "fallback-g1",
    ]
    assert budget_clock[0] <= 4.5


def test_judge_path_uses_fallback_chain_and_app_startup_logs_backup_status(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    from fastapi.testclient import TestClient
    from src.api.main import build_pipeline, create_app
    from src.config import clear_config_cache
    from src.eval.judge import JudgeClient

    reset_rate_limiter()
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key-secret")
    monkeypatch.setenv("GEN_MODEL", "primary-gen")
    monkeypatch.setenv("GEN_FALLBACK_MODELS", "fallback-gen-1")
    monkeypatch.setenv("JUDGE_MODEL", "primary-judge")
    monkeypatch.setenv("EMBED_MODEL", "test-embed")
    monkeypatch.setenv("RERANK_MODEL", "test-rerank")
    monkeypatch.setenv("AUTH_SECRET", "test-only-auth-secret-at-least-32-bytes-long")
    monkeypatch.setenv("PROMPT_CANARY", "test_canary_judge_1234")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("BACKUP_LLM_ENABLED", "true")
    monkeypatch.setenv("BACKUP_LLM_BASE_URL", "https://backup.example.test/v1/secret")
    monkeypatch.setenv("BACKUP_LLM_API_KEY", "backup-key-must-never-log")
    monkeypatch.setenv("BACKUP_LLM_MODEL", "backup-judge-model")
    import src.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "DEFAULT_ENV_PATH", tmp_path / ".missing.env")
    clear_config_cache()

    # JudgeClient default construction picks up GEN_FALLBACK_MODELS & backup config
    sdk_judge, judge_models = _make_fake_sdk(
        [
            _RateLimitError(429, "429 RESOURCE_EXHAUSTED PERDAY"),
            '{"faithfulness": {"score": 1.0, "reason": "Supported"}, "relevancy": {"score": 1.0, "reason": "Relevant"}}',
        ]
    )
    judge_llm = LLMClient(
        fallback_models=("fallback-gen-1",),
        cache_dir=tmp_path / "judge_cache",
        client=sdk_judge,
    )
    judge = JudgeClient(llm=judge_llm, delay_seconds=0.0)
    f_score, r_score = judge.judge_answer("Q?", "Ans [1].", ["Context"])
    assert f_score.score == 1.0
    assert r_score.score == 1.0
    assert [c["model"] for c in judge_models.calls] == ["primary-judge", "fallback-gen-1"]

    # Default JudgeClient(llm=None) wires EnvConfig fallbacks + backup automatically
    default_judge = JudgeClient(delay_seconds=0.0)
    assert isinstance(default_judge.llm, LLMClient)
    assert default_judge.llm.fallback_models == ("fallback-gen-1",)
    assert default_judge.llm.backup_enabled is True
    assert default_judge.llm.backup_model == "backup-judge-model"

    # Startup lifespan logs backup enabled/configured without exposing key or URL path
    cfg, _ = _make_sample_corpus_and_chunks()
    pipe = build_pipeline(
        "dense_only",
        corpus_config=cfg,  # type: ignore[arg-type]
        vector_store=SimpleNamespace(count=lambda: 0, embed_model="fake-embed"),  # type: ignore[arg-type]
        enable_model_fallbacks=True,
        auth_db_path=tmp_path / "app_auth.db",
        traces_db_path=tmp_path / "app_traces.db",
    )
    with caplog.at_level(logging.INFO):
        app = create_app(pipeline=pipe)
        with TestClient(app):
            pass

    assert "Startup LLM backup status: enabled=True, configured=True, model=backup-judge-model" in caplog.text
    assert "backup-key-must-never-log" not in caplog.text
    assert "secret" not in caplog.text


def test_openai_compatible_mode_ignores_gemini_validates_startup_and_drops_hallucinated_citations(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    import httpx
    from fastapi.testclient import TestClient
    import src.config as cfg_mod
    import src.generation.llm as llm_mod
    from src.api.main import build_pipeline, create_app
    from src.config import clear_config_cache, load_env_config
    from src.eval.judge import JudgeClient
    from src.obs.tracing import TraceStore
    from src.schemas import QueryRequest

    reset_rate_limiter()
    cfg, retrieved = _make_sample_corpus_and_chunks()
    backup_key = "gsk_super_secret_groq_key_12345"
    backup_url = "https://api.example.test/openai/secret-path/v1"
    backup_model = "openai/gpt-oss-120b"

    def _forbid_genai(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("google.genai.Client must never be constructed in openai_compatible mode")

    monkeypatch.setattr(llm_mod.genai, "Client", _forbid_genai)
    monkeypatch.setattr(cfg_mod, "DEFAULT_ENV_PATH", tmp_path / ".missing.env")

    # 1) Invalid LLM_PROVIDER rejected
    monkeypatch.setenv("LLM_PROVIDER", "invalid_provider")
    monkeypatch.setenv("EMBED_MODEL", "embed-m")
    monkeypatch.setenv("RERANK_MODEL", "rerank-m")
    monkeypatch.setenv("AUTH_SECRET", "test-only-auth-secret-at-least-32-bytes-long")
    monkeypatch.setenv("PROMPT_CANARY", "test_canary_groq_1234")
    clear_config_cache()
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        load_env_config(tmp_path / ".missing.env")

    # 2) Missing BACKUP_LLM_* fails at startup with missing var names and NO secret values
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEN_MODEL", "")
    monkeypatch.setenv("GEN_FALLBACK_MODELS", "")
    monkeypatch.setenv("JUDGE_MODEL", "")
    monkeypatch.setenv("BACKUP_LLM_ENABLED", "false")
    monkeypatch.setenv("BACKUP_LLM_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("BACKUP_LLM_API_KEY", backup_key)
    monkeypatch.setenv("BACKUP_LLM_MODEL", "")
    clear_config_cache()
    with pytest.raises(ValueError) as exc_info:
        with TestClient(create_app()):
            pass
    msg = str(exc_info.value)
    assert "BACKUP_LLM_MODEL" in msg
    assert backup_key not in msg

    # 3) Empty GEMINI_API_KEY / GEN_MODEL / JUDGE_MODEL succeeds when BACKUP_LLM_* are all set
    monkeypatch.setenv("BACKUP_LLM_BASE_URL", backup_url)
    monkeypatch.setenv("BACKUP_LLM_API_KEY", backup_key)
    monkeypatch.setenv("BACKUP_LLM_MODEL", backup_model)
    monkeypatch.setenv("BACKUP_LLM_REASONING_EFFORT", "")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    traces_db = tmp_path / "traces.db"
    monkeypatch.setenv("TRACES_DB_PATH", str(traces_db))
    clear_config_cache()

    post_calls: list[dict[str, object]] = []

    def fake_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: object
    ) -> httpx.Response:
        post_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"answer": "Leave is 20 days [1][42].", "cited": [1, 42], "can_answer": true}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
            },
            request=req,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    cache_dir = tmp_path / "groq_cache"
    llm = LLMClient(cache_dir=cache_dir)
    assert llm.provider == "openai_compatible"
    assert llm.model == backup_model
    assert llm.has_active_api_key is True

    pipe = build_pipeline(
        "dense_only",
        corpus_config=cfg,  # type: ignore[arg-type]
        vector_store=SimpleNamespace(count=lambda: 0, embed_model="fake-embed"),  # type: ignore[arg-type]
        llm=llm,
        auth_db_path=tmp_path / "auth.db",
        traces_db_path=traces_db,
        prompt_canary="test_canary_groq_1234",
    )
    pipe.retriever = lambda _q, _k, _lvls: retrieved  # type: ignore[assignment]

    with caplog.at_level(logging.INFO):
        with TestClient(create_app(pipeline=pipe)):
            pass
        req = QueryRequest.model_validate(
            {"question": "How much annual leave?", "role": "employee"},
            context={"corpus_config": cfg},
        )
        resp = pipe.query(req)

    assert resp.refused is False
    assert resp.model_used == backup_model
    assert [c.index for c in resp.citations] == [1]
    assert "[42]" not in resp.answer
    assert len(post_calls) == 1
    assert post_calls[0]["url"] == f"{backup_url}/chat/completions"
    assert "reasoning_effort" not in post_calls[0]["json"]  # type: ignore[operator]
    assert "Startup LLM provider: mode=openai_compatible, model=openai/gpt-oss-120b, key_set=True" in caplog.text
    assert backup_model in caplog.text
    assert backup_key not in caplog.text
    assert "secret-path" not in caplog.text

    # Trace records model_used without any secrets
    row = TraceStore(traces_db).get_trace_row(resp.trace_id)
    assert row is not None
    assert row["model_used"] == backup_model
    assert backup_key not in repr(row)

    # Cache hit returns with ZERO outbound HTTP calls
    calls_before_cache = llm.uncached_calls
    cached_resp = pipe.query(req)
    assert cached_resp.refused is False
    assert cached_resp.model_used == backup_model
    assert llm.uncached_calls == calls_before_cache
    assert len(post_calls) == 1

    # Judge path uses the exact same single provider and sends reasoning_effort when configured
    monkeypatch.setenv("BACKUP_LLM_REASONING_EFFORT", "low")
    clear_config_cache()
    judge_calls: list[dict[str, object]] = []

    def fake_judge_post(
        url: str, *, headers: dict[str, str], json: dict[str, object], timeout: object
    ) -> httpx.Response:
        judge_calls.append({"url": url, "json": json})
        req_obj = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"faithfulness": {"score": 1.0, "reason": "Supported"}, "relevancy": {"score": 1.0, "reason": "Relevant"}}'
                        }
                    }
                ]
            },
            request=req_obj,
        )

    monkeypatch.setattr(httpx, "post", fake_judge_post)
    judge = JudgeClient(delay_seconds=0.0)
    assert judge.judge_model == backup_model
    f_score, r_score = judge.judge_answer("Q?", "Ans [1].", ["Context"])
    assert f_score.score == 1.0 and r_score.score == 1.0
    assert len(judge_calls) == 1
    assert judge_calls[0]["json"]["model"] == backup_model  # type: ignore[index]
    assert judge_calls[0]["json"]["reasoning_effort"] == "low"  # type: ignore[index]


def test_openai_compatible_retries_budget_and_response_format_rejection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging
    import httpx
    from src.generation.answer import answer_question
    from src.schemas import QueryRequest

    reset_rate_limiter()
    cfg, retrieved = _make_sample_corpus_and_chunks()
    req = QueryRequest.model_validate(
        {"question": "How much annual leave?", "role": "employee"},
        context={"corpus_config": cfg},
    )

    # 1) 429 retries within LLM_MAX_RETRY_SECONDS budget, then returns llm_unavailable
    clock = [0.0]

    def fake_mono() -> float:
        clock[0] += 0.2
        return clock[0]

    def fake_sleep(secs: float) -> None:
        clock[0] += secs

    retry_attempts: list[int] = []

    def always_429(url: str, **_: object) -> httpx.Response:
        retry_attempts.append(1)
        http_req = httpx.Request("POST", url)
        return httpx.Response(429, text="rate limited", request=http_req)

    monkeypatch.setattr(httpx, "post", always_429)
    retry_llm = LLMClient(
        provider="openai_compatible",
        backup_base_url="https://api.example.test/v1",
        backup_api_key="gsk_retry_secret",
        backup_model="groq-model",
        cache_dir=tmp_path / "retry_cache",
        max_retries=4,
        base_backoff=1.0,
        max_retry_seconds=2.5,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    resp_429 = answer_question(
        req,
        corpus_config=cfg,  # type: ignore[arg-type]
        retriever=lambda _q, _k, _lvls: retrieved,  # type: ignore[assignment]
        llm=retry_llm,
    )
    assert resp_429.refused is True
    assert resp_429.refusal_reason == "llm_unavailable"
    assert len(retry_attempts) == 2
    assert clock[0] <= 3.0

    # 2) response_format rejection logs status code only and takes invalid_llm_json path (not cached)
    def reject_rf(url: str, **_: object) -> httpx.Response:
        http_req = httpx.Request("POST", url)
        return httpx.Response(
            400,
            json={"error": {"message": "Unsupported parameter: response_format json_object"}},
            request=http_req,
        )

    monkeypatch.setattr(httpx, "post", reject_rf)
    rf_llm = LLMClient(
        provider="openai_compatible",
        backup_base_url="https://api.example.test/v1",
        backup_api_key="gsk_rf_secret",
        backup_model="groq-model",
        cache_dir=tmp_path / "rf_cache",
    )
    with caplog.at_level(logging.WARNING):
        resp_rf = answer_question(
            req,
            corpus_config=cfg,  # type: ignore[arg-type]
            retriever=lambda _q, _k, _lvls: retrieved,  # type: ignore[assignment]
            llm=rf_llm,
        )
    assert resp_rf.refused is True
    assert resp_rf.refusal_reason == "invalid_llm_json"
    assert "status=400" in caplog.text
    assert "Unsupported parameter" not in caplog.text
    assert "gsk_rf_secret" not in caplog.text
    assert list((tmp_path / "rf_cache").glob("*.json")) == []


