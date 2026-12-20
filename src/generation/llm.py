"""Single LLM gateway with disk caching, exponential backoff, RPM throttle, cooldowns, and fallback chain."""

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

import httpx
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
DEFAULT_MODEL_COOLDOWN_SECONDS: float = 600.0
DEFAULT_MAX_OUTPUT_TOKENS: int = 2048
DEFAULT_THINKING_LEVEL: str = "low"
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503, 504})

_THROTTLE_LOCK = threading.Lock()
_REQUEST_TIMESTAMPS: deque[float] = deque()
_COOLDOWN_LOCK = threading.Lock()
_MODEL_COOLDOWNS: dict[str, float] = {}
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class BackupLLMError(Exception):
    """Sanitized exception raised when the optional backup provider fails."""

    def __init__(self, status_code: int | None, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = status_code


def reset_model_cooldowns() -> None:
    """Clear in-memory model cooldown expirations (useful in unit tests)."""
    with _COOLDOWN_LOCK:
        _MODEL_COOLDOWNS.clear()


def reset_rate_limiter() -> None:
    """Clear global RPM throttle history and model cooldowns (useful in unit tests)."""
    with _THROTTLE_LOCK:
        _REQUEST_TIMESTAMPS.clear()
    reset_model_cooldowns()


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True if an exception indicates daily quota exhaustion."""
    upper = str(exc).upper()
    return "GENERATEREQUESTSPERDAY" in upper or "PERDAY" in upper


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return True
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val == 504:
            return True
    combined = f"{type(exc).__name__} {exc}".upper()
    return any(
        marker in combined
        for marker in ("TIMEOUT", "TIMED OUT", "DEADLINE_EXCEEDED", "504")
    )


def _is_retryable_error(exc: Exception) -> bool:
    if is_daily_quota_error(exc):
        return False
    if _is_timeout_error(exc):
        return True
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in RETRYABLE_STATUS_CODES:
            return True
    upper = str(exc).upper()
    return any(
        marker in upper
        for marker in (
            "429",
            "503",
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "RATE LIMIT",
            "QUOTA",
        )
    )


def _is_fallthrough_error(exc: Exception) -> bool:
    return is_daily_quota_error(exc) or _is_retryable_error(exc)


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
    """Extract input/output/total token counts from SDK response metadata when available."""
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
        result["total_tokens"] = int(in_tok) + int(out_tok) + (
            int(think_tok) if think_tok is not None else 0
        )
    return result or None


def _extract_openai_response_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Backup LLM response payload was not a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Backup LLM response contained no choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        joined = "".join(parts)
        if joined.strip():
            return joined
    raise ValueError("Backup LLM response contained no text content")


def _extract_openai_token_usage(payload: Any) -> dict[str, int] | None:
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return None
    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")
    tot_tok = usage.get("total_tokens")
    result: dict[str, int] = {}
    if in_tok is not None:
        result["input_tokens"] = int(in_tok)
    if out_tok is not None:
        result["output_tokens"] = int(out_tok)
    if tot_tok is not None:
        result["total_tokens"] = int(tot_tok)
    elif in_tok is not None and out_tok is not None:
        result["total_tokens"] = int(in_tok) + int(out_tok)
    return result or None


class LLMClient:
    """LLM gateway enforcing disk caching, RPM throttle, backoff, cooldowns, and fallbacks."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: Sequence[str] = (),
        enable_backup_provider: bool = True,
        backup_enabled: bool | None = None,
        backup_base_url: str | None = None,
        backup_api_key: str | None = None,
        backup_model: str | None = None,
        reasoning_effort: str | None = None,
        cooldown_seconds: float | None = None,
        cache_dir: Path | str | None = None,
        rpm_limit: int = DEFAULT_RPM_LIMIT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_backoff: float = DEFAULT_BASE_BACKOFF_SECONDS,
        max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
        max_retry_seconds: float | None = None,
        max_output_tokens: int | None = None,
        thinking_level: str | None = None,
        client: Any | None = None,
        http_post_fn: Callable[..., httpx.Response] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        resolved_provider_hint = provider.strip().lower() if provider is not None else None
        if resolved_provider_hint is None and client is not None:
            resolved_provider_hint = "gemini"

        env_cfg = None
        need_env = (
            resolved_provider_hint is None
            or max_retry_seconds is None
            or cooldown_seconds is None
            or max_output_tokens is None
            or (
                resolved_provider_hint == "openai_compatible"
                and (
                    backup_base_url is None
                    or backup_api_key is None
                    or backup_model is None
                    or reasoning_effort is None
                )
            )
            or (
                resolved_provider_hint != "openai_compatible"
                and (
                    api_key is None
                    or model is None
                    or thinking_level is None
                    or (enable_backup_provider and backup_enabled is None)
                )
            )
        )
        if need_env:
            try:
                env_cfg = get_env_config()
            except ValueError:
                if (
                    resolved_provider_hint == "openai_compatible"
                    and (backup_base_url is None or backup_api_key is None or backup_model is None)
                ):
                    raise
                if (
                    resolved_provider_hint != "openai_compatible"
                    and (api_key is None or model is None)
                ):
                    raise

        resolved_provider = (
            resolved_provider_hint
            if resolved_provider_hint is not None
            else (env_cfg.LLM_PROVIDER if env_cfg is not None else "gemini")
        )
        if resolved_provider not in {"gemini", "openai_compatible"}:
            raise ValueError(
                f"Invalid LLM_PROVIDER {resolved_provider!r}. Expected 'gemini' or 'openai_compatible'."
            )
        self._provider: str = resolved_provider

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
        self._cooldown_seconds = (
            float(cooldown_seconds)
            if cooldown_seconds is not None
            else (
                float(env_cfg.LLM_MODEL_COOLDOWN_SECONDS)
                if env_cfg is not None
                else DEFAULT_MODEL_COOLDOWN_SECONDS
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

        raw_base_url = (
            backup_base_url
            if backup_base_url is not None
            else (env_cfg.BACKUP_LLM_BASE_URL if env_cfg is not None else "")
        )
        raw_backup_key = (
            backup_api_key
            if backup_api_key is not None
            else (env_cfg.BACKUP_LLM_API_KEY if env_cfg is not None else "")
        )
        raw_backup_model = (
            backup_model
            if backup_model is not None
            else (env_cfg.BACKUP_LLM_MODEL if env_cfg is not None else "")
        )
        raw_reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else (env_cfg.BACKUP_LLM_REASONING_EFFORT if env_cfg is not None else "")
        )

        self._backup_base_url = str(raw_base_url).strip().rstrip("/")
        self._backup_api_key = str(raw_backup_key).strip()
        self._backup_model = str(raw_backup_model).strip()
        self._reasoning_effort = str(raw_reasoning_effort).strip()

        if self._provider == "openai_compatible":
            missing_single: list[str] = []
            if not self._backup_base_url:
                missing_single.append("BACKUP_LLM_BASE_URL")
            if not self._backup_api_key:
                missing_single.append("BACKUP_LLM_API_KEY")
            if not self._backup_model:
                missing_single.append("BACKUP_LLM_MODEL")
            if missing_single:
                raise ValueError(
                    "LLM_PROVIDER=openai_compatible requires non-empty setting(s): "
                    + ", ".join(missing_single)
                )
            self._api_key = ""
            self._model = self._backup_model
            self._fallback_models = ()
            self._thinking_level = None
            self._backup_requested = True
            self._backup_enabled = True
        else:
            self._api_key = (
                api_key if api_key is not None else env_cfg.GEMINI_API_KEY  # type: ignore[union-attr]
            )
            self._model = model if model is not None else env_cfg.GEN_MODEL  # type: ignore[union-attr]
            self._fallback_models = tuple(
                dict.fromkeys(
                    m.strip() for m in fallback_models if m.strip() and m.strip() != self._model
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
            self._thinking_level = (
                None if cleaned_thinking in {"", "none", "off"} else cleaned_thinking
            )

            # Optional OpenAI-compatible backup provider resolution (never log keys or full URLs).
            requested_backup = (
                bool(backup_enabled)
                if backup_enabled is not None
                else (
                    False
                    if client is not None
                    else (bool(env_cfg.BACKUP_LLM_ENABLED) if env_cfg is not None else False)
                )
            )
            self._backup_requested = bool(enable_backup_provider and requested_backup)
            self._backup_enabled = False
            if self._backup_requested:
                missing_opt: list[str] = []
                if not self._backup_base_url:
                    missing_opt.append("BACKUP_LLM_BASE_URL")
                if not self._backup_api_key:
                    missing_opt.append("BACKUP_LLM_API_KEY")
                if not self._backup_model:
                    missing_opt.append("BACKUP_LLM_MODEL")
                if missing_opt:
                    logger.warning(
                        "BACKUP_LLM_ENABLED is true but %s is empty; treating backup LLM provider as disabled.",
                        ", ".join(missing_opt),
                    )
                else:
                    self._backup_enabled = True

        self._client = client
        self._http_post = http_post_fn
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._counter_lock = threading.Lock()
        self._uncached_calls: int = 0
        self.last_call_metrics: dict[str, Any] = {}

    @property
    def provider(self) -> str:
        """Configured LLM provider mode ('gemini' or 'openai_compatible')."""
        return self._provider

    @property
    def has_active_api_key(self) -> bool:
        """Return True if the active provider mode has a non-empty API key configured."""
        return bool(
            self._backup_api_key if self._provider == "openai_compatible" else self._api_key
        )

    @property
    def model(self) -> str:
        """Configured primary generation model name."""
        return self._model

    @property
    def fallback_models(self) -> tuple[str, ...]:
        """Configured fallback Gemini models tried after the primary model."""
        return self._fallback_models

    @property
    def backup_enabled(self) -> bool:
        """True only when the optional backup provider is enabled and validly configured."""
        return self._backup_enabled

    @property
    def backup_model(self) -> str | None:
        """Configured backup provider model name when validly configured, else None."""
        return self._backup_model if self._backup_enabled else None

    @property
    def uncached_calls(self) -> int:
        """Number of outbound non-cached LLM calls attempted by this client."""
        with self._counter_lock:
            return self._uncached_calls

    def _get_client(self) -> Any:
        if self._provider == "openai_compatible":
            raise RuntimeError("Gemini client is disabled when LLM_PROVIDER=openai_compatible")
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
        target_model = self._model if self._provider == "openai_compatible" else (model or self._model)
        return self._read_cache(self.cache_key(target_model, prompt)) is not None

    def read_cached(self, prompt: str, *, model: str | None = None) -> str | None:
        """Read cached text for (model, prompt) without making any API call."""
        target_model = self._model if self._provider == "openai_compatible" else (model or self._model)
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

    def _cooldown_key(self, provider: str, model_name: str) -> str:
        if provider == "backup":
            scope = f"backup:{self._backup_base_url}"
        elif self._client is not None:
            scope = f"sdk:{id(self._client)}"
        else:
            key_digest = hashlib.sha256(self._api_key.encode("utf-8")).hexdigest()[:8]
            scope = f"api:{key_digest}"
        return f"{provider}:{scope}:{model_name}"

    def _is_in_cooldown(self, cooldown_key: str) -> bool:
        if self._cooldown_seconds <= 0.0:
            return False
        with _COOLDOWN_LOCK:
            expires_at = _MODEL_COOLDOWNS.get(cooldown_key)
            if expires_at is None:
                return False
            now = self._monotonic()
            if now >= expires_at:
                _MODEL_COOLDOWNS.pop(cooldown_key, None)
                return False
            return True

    def _mark_exhausted(self, cooldown_key: str) -> None:
        if self._cooldown_seconds <= 0.0:
            return
        expires_at = self._monotonic() + self._cooldown_seconds
        with _COOLDOWN_LOCK:
            _MODEL_COOLDOWNS[cooldown_key] = expires_at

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

    def _call_backup_with_usage(
        self,
        model_name: str,
        prompt: str,
        *,
        temperature: float,
        response_mime_type: str | None,
        remaining_budget: float,
    ) -> tuple[str, dict[str, int] | None]:
        with self._counter_lock:
            self._uncached_calls += 1
        endpoint = f"{self._backup_base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if self._max_output_tokens > 0:
            payload["max_tokens"] = self._max_output_tokens
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        if response_mime_type == "application/json":
            payload["response_format"] = {"type": "json_object"}

        timeout_total = max(0.5, min(self._max_retry_seconds, remaining_budget))
        timeout = httpx.Timeout(timeout=timeout_total, connect=min(10.0, timeout_total))
        post_fn = self._http_post if self._http_post is not None else httpx.post
        try:
            response = post_fn(
                endpoint,
                headers={
                    "Authorization": f"Bearer {self._backup_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException:
            raise TimeoutError("Backup LLM request timed out") from None
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            body_lower = ""
            try:
                body_lower = exc.response.text.lower()
            except Exception:  # noqa: BLE001
                body_lower = ""
            if (
                response_mime_type == "application/json"
                and code in {400, 422}
                and ("response_format" in body_lower or "json_object" in body_lower)
            ):
                logger.warning(
                    "OpenAI-compatible LLM rejected JSON response_format parameter (status=%d)",
                    code,
                )
                return "invalid_llm_json", None
            raise BackupLLMError(code, f"Backup LLM HTTP error (status={code})") from None
        except httpx.HTTPError as exc:
            raise BackupLLMError(
                None, f"Backup LLM transport error ({type(exc).__name__})"
            ) from None
        except json.JSONDecodeError:
            raise ValueError("Backup LLM returned non-JSON HTTP body") from None

        return _extract_openai_response_text(data), _extract_openai_token_usage(data)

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

    def _build_candidates(self, primary_model: str) -> list[tuple[str, str]]:
        if self._provider == "openai_compatible":
            return [("backup", self._backup_model)]
        candidates: list[tuple[str, str]] = [("primary", primary_model)]
        seen_primary = {primary_model}
        for fb in self._fallback_models:
            if fb not in seen_primary:
                seen_primary.add(fb)
                candidates.append(("primary", fb))
        if self._backup_enabled and self._backup_model:
            candidates.append(("backup", self._backup_model))
        return candidates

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
        candidates = self._build_candidates(primary_model)

        chain_start = self._monotonic()
        chain_attempts = 0
        chain_backoff = 0.0
        last_exc: Exception | None = None
        last_candidate = primary_model
        last_attempt_elapsed = 0.0

        for idx, (provider, candidate) in enumerate(candidates):
            key = self.cache_key(candidate, prompt)
            if use_cache:
                cached = self._read_cache(key)
                if cached is not None:
                    self._record_and_log_call(
                        model_name=candidate,
                        cached=True,
                        attempts=0,
                        backoff_seconds=0.0,
                        final_attempt_seconds=0.0,
                        usage=None,
                    )
                    return cached, candidate, True, None

            cd_key = self._cooldown_key(provider, candidate)
            if self._provider == "gemini" and self._is_in_cooldown(cd_key):
                logger.info("Skipping LLM model=%s during active cooldown", candidate)
                continue

            has_next = idx + 1 < len(candidates)
            for attempt in range(self._max_retries + 1):
                if idx > 0 and attempt == 0:
                    elapsed_before_attempt = max(0.0, self._monotonic() - chain_start)
                    remaining_for_attempt = self._max_retry_seconds - elapsed_before_attempt
                    if remaining_for_attempt <= 0.0:
                        self._record_and_log_call(
                            model_name=last_candidate,
                            cached=False,
                            attempts=chain_attempts,
                            backoff_seconds=chain_backoff,
                            final_attempt_seconds=last_attempt_elapsed,
                            usage=None,
                        )
                        raise TimeoutError(
                            f"LLM retry budget ({self._max_retry_seconds:.1f}s) exceeded after "
                            f"{chain_attempts} attempt(s)"
                        ) from last_exc

                if provider == "primary":
                    self._wait_for_rpm_slot()

                chain_attempts += 1
                attempt_start = self._monotonic()
                try:
                    if provider == "backup":
                        budget_left = max(
                            0.1,
                            self._max_retry_seconds - max(0.0, attempt_start - chain_start),
                        )
                        text, usage = self._call_backup_with_usage(
                            candidate,
                            prompt,
                            temperature=temperature,
                            response_mime_type=response_mime_type,
                            remaining_budget=budget_left,
                        )
                    else:
                        text, usage = self._call_sdk_with_usage(
                            candidate,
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
                                candidate,
                            )
                        else:
                            self._write_cache(key, candidate, text)
                    self._record_and_log_call(
                        model_name=candidate,
                        cached=False,
                        attempts=chain_attempts,
                        backoff_seconds=chain_backoff,
                        final_attempt_seconds=final_attempt_seconds,
                        usage=usage,
                    )
                    if idx > 0:
                        logger.info("LLM request succeeded using fallback model=%s", candidate)
                    return text, candidate, False, usage
                except Exception as exc:  # noqa: BLE001 — inspect SDK/HTTP errors cleanly
                    last_exc = exc
                    last_candidate = candidate
                    failure_now = self._monotonic()
                    last_attempt_elapsed = max(0.0, failure_now - attempt_start)
                    total_elapsed = max(0.0, failure_now - chain_start)

                    if is_daily_quota_error(exc):
                        if self._provider == "gemini":
                            self._mark_exhausted(cd_key)
                        if has_next:
                            logger.warning(
                                "Daily quota reached on model=%s; skipping retries and trying next fallback",
                                candidate,
                            )
                            break
                        self._record_and_log_call(
                            model_name=candidate,
                            cached=False,
                            attempts=chain_attempts,
                            backoff_seconds=chain_backoff,
                            final_attempt_seconds=last_attempt_elapsed,
                            usage=None,
                        )
                        raise

                    if not _is_fallthrough_error(exc):
                        self._record_and_log_call(
                            model_name=candidate,
                            cached=False,
                            attempts=chain_attempts,
                            backoff_seconds=chain_backoff,
                            final_attempt_seconds=last_attempt_elapsed,
                            usage=None,
                        )
                        raise

                    raw_delay = min(
                        self._max_backoff,
                        self._base_backoff * (2**attempt) + random.uniform(0.0, 0.25),
                    )
                    remaining_budget = self._max_retry_seconds - total_elapsed
                    if (
                        attempt < self._max_retries
                        and remaining_budget > 0.0
                        and raw_delay <= remaining_budget
                    ):
                        logger.warning(
                            "Retryable LLM error on model=%s (attempt %d/%d): %s; sleeping %.2fs",
                            candidate,
                            attempt + 1,
                            self._max_retries,
                            type(exc).__name__,
                            raw_delay,
                        )
                        self._sleep(raw_delay)
                        chain_backoff += raw_delay
                        continue

                    # Retries exhausted or sleep would exceed remaining budget on this model
                    if self._provider == "gemini":
                        self._mark_exhausted(cd_key)
                    if has_next and remaining_budget > 0.0:
                        logger.warning(
                            "LLM model=%s unavailable (%s); falling through to next model",
                            candidate,
                            type(exc).__name__,
                        )
                        break

                    self._record_and_log_call(
                        model_name=candidate,
                        cached=False,
                        attempts=chain_attempts,
                        backoff_seconds=chain_backoff,
                        final_attempt_seconds=last_attempt_elapsed,
                        usage=None,
                    )
                    if remaining_budget <= 0.0 or (
                        attempt < self._max_retries and raw_delay > remaining_budget
                    ):
                        raise TimeoutError(
                            f"LLM retry budget ({self._max_retry_seconds:.1f}s) exceeded after "
                            f"{chain_attempts} attempt(s)"
                        ) from exc
                    raise

        if last_exc is not None:
            self._record_and_log_call(
                model_name=last_candidate,
                cached=False,
                attempts=chain_attempts,
                backoff_seconds=chain_backoff,
                final_attempt_seconds=last_attempt_elapsed,
                usage=None,
            )
            raise last_exc

        self._record_and_log_call(
            model_name=primary_model,
            cached=False,
            attempts=0,
            backoff_seconds=0.0,
            final_attempt_seconds=0.0,
            usage=None,
        )
        raise RuntimeError("All configured LLM models are temporarily in cooldown.")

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
        """Generate text via configured LLM chain with disk caching, RPM throttle, and backoff."""
        text, _ = self.generate_with_model(
            prompt,
            model=model,
            temperature=temperature,
            response_mime_type=response_mime_type,
            use_cache=use_cache,
        )
        return text
