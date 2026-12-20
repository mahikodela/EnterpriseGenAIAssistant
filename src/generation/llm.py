"""Single Gemini LLM gateway with disk caching, exponential backoff, RPM throttle, and optional fallbacks."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from google import genai
from google.genai import types

from src.config import PROJECT_ROOT, get_env_config

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR: Path = PROJECT_ROOT / "cache" / "llm"
DEFAULT_RPM_LIMIT: int = 15
DEFAULT_MAX_RETRIES: int = 4
DEFAULT_BASE_BACKOFF_SECONDS: float = 1.0
DEFAULT_MAX_BACKOFF_SECONDS: float = 30.0
DEFAULT_MAX_RETRY_SECONDS: float = 45.0
DEFAULT_MAX_OUTPUT_TOKENS: int = 2048
DEFAULT_THINKING_LEVEL: str = "low"
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503})

_THROTTLE_LOCK = threading.Lock()
_REQUEST_TIMESTAMPS: deque[float] = deque()
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def reset_rate_limiter() -> None:
    """Clear global RPM throttle history (useful in unit tests)."""
    with _THROTTLE_LOCK:
        _REQUEST_TIMESTAMPS.clear()


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True if an exception indicates daily Free Tier quota exhaustion."""
    upper = str(exc).upper()
    return "GENERATEREQUESTSPERDAY" in upper or "PERDAY" in upper


def _is_retryable_error(exc: Exception) -> bool:
    if is_daily_quota_error(exc):
        return False
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in RETRYABLE_STATUS_CODES:
            return True
    upper = str(exc).upper()
    return any(
        marker in upper
        for marker in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "RATE LIMIT")
    )


def _is_valid_json_object(raw_text: str) -> bool:
    cleaned = raw_text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return False
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return False
    return isinstance(parsed, dict)


def _extract_response_text(response: Any) -> str:
    if isinstance(response, str):
        if not response.strip():
            raise ValueError("LLM response was empty")
        return response
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    candidates = getattr(response, "candidates", None) or []
    parts_out: list[str] = []
    finish_reasons: list[str] = []
    for cand in candidates:
        finish_reason = getattr(cand, "finish_reason", None)
        if finish_reason is not None:
            finish_reasons.append(str(finish_reason))
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str):
                parts_out.append(part_text)
    combined = "".join(parts_out)
    if combined.strip():
        return combined
    if finish_reasons:
        raise ValueError(f"LLM response blocked or empty (finish_reason={finish_reasons[0]})")
    raise ValueError("LLM response contained no text content")


def _extract_token_usage(response: Any) -> dict[str, int] | None:
    """Extract input/output/total token counts from Gemini response metadata when available."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    if isinstance(usage, dict):
        in_tok = usage.get("prompt_token_count")
        out_tok = usage.get("candidates_token_count")
        think_tok = usage.get("thoughts_token_count")
        tot_tok = usage.get("total_token_count")
    else:
        in_tok = getattr(usage, "prompt_token_count", None)
        out_tok = getattr(usage, "candidates_token_count", None)
        think_tok = getattr(usage, "thoughts_token_count", None)
        tot_tok = getattr(usage, "total_token_count", None)
    result: dict[str, int] = {}
    if in_tok is not None:
        result["input_tokens"] = int(in_tok)
    if out_tok is not None:
        result["output_tokens"] = int(out_tok)
    if think_tok is not None:
        result["thinking_tokens"] = int(think_tok)
    if tot_tok is not None:
        result["total_tokens"] = int(tot_tok)
    elif in_tok is not None and out_tok is not None:
        result["total_tokens"] = int(in_tok) + int(out_tok) + (int(think_tok) if think_tok is not None else 0)
    return result or None


class LLMClient:
    """Gemini LLM client enforcing disk caching, RPM throttling, and backoff."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: Sequence[str] = (),
        cache_dir: Path | str | None = None,
        rpm_limit: int = DEFAULT_RPM_LIMIT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_backoff: float = DEFAULT_BASE_BACKOFF_SECONDS,
        max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
        max_retry_seconds: float | None = None,
        max_output_tokens: int | None = None,
        thinking_level: str | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        env_cfg = None
        if api_key is None or model is None or max_retry_seconds is None or max_output_tokens is None or thinking_level is None:
            try:
                env_cfg = get_env_config()
            except ValueError:
                if api_key is None or model is None:
                    raise
        self._api_key = api_key if api_key is not None else env_cfg.GEMINI_API_KEY  # type: ignore[union-attr]
        self._model = model if model is not None else env_cfg.GEN_MODEL  # type: ignore[union-attr]
        self._fallback_models = tuple(
            m.strip() for m in fallback_models if m.strip() and m.strip() != self._model
        )
        self._cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self._rpm_limit = rpm_limit
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._max_retry_seconds = (
            float(max_retry_seconds)
            if max_retry_seconds is not None
            else (
                float(env_cfg.LLM_MAX_RETRY_SECONDS)
                if env_cfg is not None
                else DEFAULT_MAX_RETRY_SECONDS
            )
        )
        self._max_output_tokens = (
            int(max_output_tokens)
            if max_output_tokens is not None
            else (
                int(env_cfg.GEN_MAX_OUTPUT_TOKENS)
                if env_cfg is not None
                else DEFAULT_MAX_OUTPUT_TOKENS
            )
        )
        raw_thinking = (
            thinking_level
            if thinking_level is not None
            else (
                env_cfg.GEN_THINKING_LEVEL
                if env_cfg is not None
                else DEFAULT_THINKING_LEVEL
            )
        )
        cleaned_thinking = str(raw_thinking).strip().lower()
        self._thinking_level: str | None = (
            None if cleaned_thinking in {"", "none", "off"} else cleaned_thinking
        )
        self._client = client
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._counter_lock = threading.Lock()
        self._uncached_calls: int = 0
        self.last_call_metrics: dict[str, Any] = {}

    @property
    def model(self) -> str:
        """Configured primary generation model name."""
        return self._model

    @property
    def fallback_models(self) -> tuple[str, ...]:
        """Configured fallback models tried only on daily quota exhaustion."""
        return self._fallback_models

    @property
    def uncached_calls(self) -> int:
        """Number of outbound non-cached SDK calls attempted by this client."""
        with self._counter_lock:
            return self._uncached_calls

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    @staticmethod
    def cache_key(model_name: str, prompt: str) -> str:
        """Compute SHA-256 key from model name and prompt."""
        payload = f"{model_name}\n{prompt}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def is_cached(self, prompt: str, *, model: str | None = None) -> bool:
        """Return True if an exact (model, prompt) response is cached on disk."""
        target_model = model or self._model
        return self._read_cache(self.cache_key(target_model, prompt)) is not None

    def read_cached(self, prompt: str, *, model: str | None = None) -> str | None:
        """Read cached text for (model, prompt) without making any API call."""
        target_model = model or self._model
        return self._read_cache(self.cache_key(target_model, prompt))

    def _read_cache(self, key: str) -> str | None:
        path = self._cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        text = data.get("text") if isinstance(data, dict) else None
        return text if isinstance(text, str) and text.strip() else None

    def _write_cache(self, key: str, model_name: str, text: str) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_dir / f"{key}.json"
        tmp = path.with_suffix(".json.tmp")
        payload = {
            "model": model_name,
            "cache_key": key,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "text": text,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _wait_for_rpm_slot(self) -> None:
        if self._rpm_limit <= 0:
            return
        while True:
            wait_seconds = 0.0
            with _THROTTLE_LOCK:
                now = self._monotonic()
                while _REQUEST_TIMESTAMPS and (now - _REQUEST_TIMESTAMPS[0]) >= 60.0:
                    _REQUEST_TIMESTAMPS.popleft()
                if len(_REQUEST_TIMESTAMPS) < self._rpm_limit:
                    _REQUEST_TIMESTAMPS.append(now)
                    return
                wait_seconds = max(0.01, 60.0 - (now - _REQUEST_TIMESTAMPS[0]))
            self._sleep(wait_seconds)

    def _build_generation_config(
        self,
        *,
        temperature: float,
        response_mime_type: str | None,
    ) -> types.GenerateContentConfig:
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if response_mime_type is not None:
            config_kwargs["response_mime_type"] = response_mime_type
        if self._max_output_tokens > 0:
            config_kwargs["max_output_tokens"] = self._max_output_tokens
        if self._thinking_level is not None and hasattr(types, "ThinkingConfig"):
            thinking_enum = getattr(types, "ThinkingLevel", None)
            upper_level = self._thinking_level.upper()
            if thinking_enum is not None and hasattr(thinking_enum, upper_level):
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=getattr(thinking_enum, upper_level)
                )
        return types.GenerateContentConfig(**config_kwargs)

    def _record_and_log_call(
        self,
        *,
        model_name: str,
        cached: bool,
        attempts: int,
        backoff_seconds: float,
        final_attempt_seconds: float,
        usage: dict[str, int] | None,
    ) -> None:
        in_tok = usage.get("input_tokens") if usage else None
        out_tok = usage.get("output_tokens") if usage else None
        think_tok = usage.get("thinking_tokens") if usage else None
        self.last_call_metrics = {
            "model": model_name,
            "cached": cached,
            "attempts": attempts,
            "backoff_seconds": round(backoff_seconds, 3),
            "final_attempt_seconds": round(final_attempt_seconds, 3),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
        }
        logger.info(
            "LLM call completed (model=%s, cached=%s, attempts=%d, backoff_seconds=%.3f, "
            "final_attempt_seconds=%.3f, input_tokens=%s, output_tokens=%s, thinking_tokens=%s)",
            model_name,
            cached,
            attempts,
            backoff_seconds,
            final_attempt_seconds,
            in_tok,
            out_tok,
            think_tok,
        )

    def _call_sdk_with_usage(
        self,
        model_name: str,
        prompt: str,
        *,
        temperature: float,
        response_mime_type: str | None,
    ) -> tuple[str, dict[str, int] | None]:
        with self._counter_lock:
            self._uncached_calls += 1
        client = self._get_client()
        config = self._build_generation_config(
            temperature=temperature,
            response_mime_type=response_mime_type,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        return _extract_response_text(response), _extract_token_usage(response)

    def _call_sdk(
        self,
        model_name: str,
        prompt: str,
        *,
        temperature: float,
        response_mime_type: str | None,
    ) -> str:
        text, _ = self._call_sdk_with_usage(
            model_name,
            prompt,
            temperature=temperature,
            response_mime_type=response_mime_type,
        )
        return text

    def _generate_single_model_with_meta(
        self,
        model_name: str,
        prompt: str,
        *,
        temperature: float,
        response_mime_type: str | None,
        use_cache: bool,
    ) -> tuple[str, bool, dict[str, int] | None]:
        key = self.cache_key(model_name, prompt)
        if use_cache:
            cached = self._read_cache(key)
            if cached is not None:
                self._record_and_log_call(
                    model_name=model_name,
                    cached=True,
                    attempts=0,
                    backoff_seconds=0.0,
                    final_attempt_seconds=0.0,
                    usage=None,
                )
                return cached, True, None

        call_start = self._monotonic()
        attempts = 0
        backoff_seconds = 0.0
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            self._wait_for_rpm_slot()
            attempts += 1
            attempt_start = self._monotonic()
            try:
                text, usage = self._call_sdk_with_usage(
                    model_name,
                    prompt,
                    temperature=temperature,
                    response_mime_type=response_mime_type,
                )
                final_attempt_seconds = max(0.0, self._monotonic() - attempt_start)
                if use_cache:
                    if (
                        response_mime_type == "application/json"
                        and not _is_valid_json_object(text)
                    ):
                        logger.warning(
                            "Skipping LLM disk cache write for invalid JSON output (model=%s)",
                            model_name,
                        )
                    else:
                        self._write_cache(key, model_name, text)
                self._record_and_log_call(
                    model_name=model_name,
                    cached=False,
                    attempts=attempts,
                    backoff_seconds=backoff_seconds,
                    final_attempt_seconds=final_attempt_seconds,
                    usage=usage,
                )
                return text, False, usage
            except Exception as exc:  # noqa: BLE001 — inspect SDK error codes cleanly
                last_exc = exc
                attempt_elapsed = max(0.0, self._monotonic() - attempt_start)
                total_elapsed = max(0.0, self._monotonic() - call_start)
                if not _is_retryable_error(exc) or attempt >= self._max_retries:
                    self._record_and_log_call(
                        model_name=model_name,
                        cached=False,
                        attempts=attempts,
                        backoff_seconds=backoff_seconds,
                        final_attempt_seconds=attempt_elapsed,
                        usage=None,
                    )
                    raise
                raw_delay = min(
                    self._max_backoff,
                    self._base_backoff * (2**attempt) + random.uniform(0.0, 0.25),
                )
                remaining_budget = self._max_retry_seconds - total_elapsed
                if remaining_budget <= 0.0 or raw_delay > remaining_budget:
                    self._record_and_log_call(
                        model_name=model_name,
                        cached=False,
                        attempts=attempts,
                        backoff_seconds=backoff_seconds,
                        final_attempt_seconds=attempt_elapsed,
                        usage=None,
                    )
                    raise TimeoutError(
                        f"LLM retry budget ({self._max_retry_seconds:.1f}s) exceeded after "
                        f"{attempts} attempt(s)"
                    ) from exc
                logger.warning(
                    "Retryable LLM error on model=%s (attempt %d/%d): %s; sleeping %.2fs",
                    model_name,
                    attempt + 1,
                    self._max_retries,
                    type(exc).__name__,
                    raw_delay,
                )
                self._sleep(raw_delay)
                backoff_seconds += raw_delay

        assert last_exc is not None
        raise last_exc

    def _generate_single_model(
        self,
        model_name: str,
        prompt: str,
        *,
        temperature: float,
        response_mime_type: str | None,
        use_cache: bool,
    ) -> str:
        text, _, _ = self._generate_single_model_with_meta(
            model_name,
            prompt,
            temperature=temperature,
            response_mime_type=response_mime_type,
            use_cache=use_cache,
        )
        return text

    def generate_with_metadata(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> tuple[str, str, bool, dict[str, int] | None]:
        """Generate text and return (text, actual_model_used, cached, token_usage)."""
        primary_model = model or self._model
        candidates = (
            (primary_model,)
            if model is not None or not self._fallback_models
            else (primary_model, *self._fallback_models)
        )

        last_exc: Exception | None = None
        for idx, candidate in enumerate(candidates):
            try:
                text, cached, usage = self._generate_single_model_with_meta(
                    candidate,
                    prompt,
                    temperature=temperature,
                    response_mime_type=response_mime_type,
                    use_cache=use_cache,
                )
                if idx > 0:
                    logger.info("LLM request succeeded using fallback model=%s", candidate)
                return text, candidate, cached, usage
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if is_daily_quota_error(exc) and idx + 1 < len(candidates):
                    logger.warning(
                        "Daily quota reached on model=%s; trying fallback model=%s",
                        candidate,
                        candidates[idx + 1],
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def generate_with_model(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> tuple[str, str]:
        """Generate text and return (text, actual_model_used)."""
        text, candidate, _, _ = self.generate_with_metadata(
            prompt,
            model=model,
            temperature=temperature,
            response_mime_type=response_mime_type,
            use_cache=use_cache,
        )
        return text, candidate

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        """Generate text via Gemini with disk caching, RPM throttle, and backoff."""
        text, _ = self.generate_with_model(
            prompt,
            model=model,
            temperature=temperature,
            response_mime_type=response_mime_type,
            use_cache=use_cache,
        )
        return text
