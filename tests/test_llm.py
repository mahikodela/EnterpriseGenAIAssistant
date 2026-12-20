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
