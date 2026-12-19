"""In-memory per-process login rate limiter.

Note: State is stored in process memory and is not shared across multiple
API worker processes.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from typing import Callable

MAX_FAILED_ATTEMPTS: int = 5
RATE_LIMIT_WINDOW_SECONDS: int = 300


class LoginRateLimiter:
    """Per-process sliding-window failed-login limiter keyed by lowercased username."""

    def __init__(
        self,
        *,
        max_failures: int = MAX_FAILED_ATTEMPTS,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._max_failures = max_failures
        self._window_seconds = window_seconds
        self._now = now_fn
        self._lock = threading.Lock()
        self._attempts: dict[str, deque[float]] = defaultdict(deque)

    @staticmethod
    def _normalize_username(username: str) -> str:
        return username.strip().lower()

    def _prune(self, key: str, now: float) -> deque[float]:
        queue = self._attempts[key]
        cutoff = now - self._window_seconds
        while queue and queue[0] <= cutoff:
            queue.popleft()
        return queue

    def check_retry_after(self, username: str) -> int | None:
        """Return Retry-After seconds if username is rate-limited, else None."""
        key = self._normalize_username(username)
        now = self._now()
        with self._lock:
            queue = self._prune(key, now)
            if len(queue) >= self._max_failures:
                remaining = self._window_seconds - (now - queue[0])
                return max(1, math.ceil(remaining))
            return None

    def record_failure(self, username: str) -> None:
        """Record a failed login timestamp for the lowercased username."""
        key = self._normalize_username(username)
        now = self._now()
        with self._lock:
            self._prune(key, now)
            self._attempts[key].append(now)

    def reset(self, username: str) -> None:
        """Clear failed login history after a successful login."""
        key = self._normalize_username(username)
        with self._lock:
            self._attempts.pop(key, None)
