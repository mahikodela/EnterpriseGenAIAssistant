"""SQLite tracing, user feedback persistence, and aggregated operational metrics."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sqlite3
import statistics
from typing import Any, Sequence

from src.config import PROJECT_ROOT
from src.schemas import (
    FeedbackRating,
    FeedbackResponse,
    MetricsSummaryResponse,
    StageLatencySummary,
    TraceSummaryItem,
)

logger = logging.getLogger(__name__)

DEFAULT_TRACES_DB_PATH: Path = PROJECT_ROOT / "data" / "processed" / "traces.db"
GUARDRAIL_REFUSAL_REASONS: frozenset[str] = frozenset(
    {"blocked_input", "prompt_leak", "secret_leak", "ungrounded"}
)
PRESERVED_REFUSAL_REASONS: frozenset[str] = frozenset(
    {
        "blocked_input",
        "prompt_leak",
        "secret_leak",
        "ungrounded",
        "llm_unavailable",
        "insufficient_context",
        "invalid_llm_json",
    }
)


def normalize_refusal_reason(reason: str) -> str:
    """Normalize raw refusal_reason strings for dashboard breakdown charts."""
    cleaned = reason.strip()
    if cleaned.startswith("top_score"):
        return "low_retrieval_score"
    if cleaned in PRESERVED_REFUSAL_REASONS:
        return cleaned
    return "other"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    role TEXT NOT NULL,
    config_name TEXT NOT NULL,
    redacted_question TEXT NOT NULL,
    retrieved_chunks_json TEXT NOT NULL,
    guardrail_flags_json TEXT NOT NULL,
    refusal_reason TEXT,
    model_used TEXT,
    cached INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER,
    output_tokens INTEGER,
    thinking_tokens INTEGER,
    total_tokens INTEGER,
    attempts INTEGER,
    backoff_seconds REAL,
    stage_latencies_json TEXT NOT NULL,
    total_latency_ms REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    trace_id TEXT PRIMARY KEY REFERENCES traces(trace_id) ON DELETE CASCADE,
    rating TEXT NOT NULL CHECK(rating IN ('up', 'down')),
    comment TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if pct == 50.0:
        return float(statistics.median(sorted_values))
    idx = min(
        len(sorted_values) - 1,
        max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1),
    )
    return float(sorted_values[idx])


class TraceStore:
    """Thread-safe SQLite storage for per-query traces, feedback, and metrics."""

    def __init__(self, db_path: Path | str = DEFAULT_TRACES_DB_PATH) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(traces)").fetchall()
            }
            for col_name, col_type in (
                ("model_used", "TEXT"),
                ("thinking_tokens", "INTEGER"),
                ("attempts", "INTEGER"),
                ("backoff_seconds", "REAL"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE traces ADD COLUMN {col_name} {col_type}")
            conn.commit()

    @property
    def db_path(self) -> Path:
        """Resolved SQLite trace database file path."""
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def write_trace(
        self,
        *,
        trace_id: str,
        role: str,
        config_name: str,
        redacted_question: str,
        retrieved_chunks: Sequence[dict[str, Any]],
        guardrail_flags: Sequence[str],
        refusal_reason: str | None,
        model_used: str | None,
        cached: bool,
        input_tokens: int | None,
        output_tokens: int | None,
        total_tokens: int | None,
        thinking_tokens: int | None = None,
        attempts: int | None = None,
        backoff_seconds: float | None = None,
        stage_latencies_ms: dict[str, float],
        total_latency_ms: float,
        timestamp: str | None = None,
    ) -> None:
        """Insert or replace one sanitized trace row in SQLite."""
        ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traces (
                    trace_id, timestamp, role, config_name, redacted_question,
                    retrieved_chunks_json, guardrail_flags_json, refusal_reason,
                    model_used, cached, input_tokens, output_tokens, thinking_tokens,
                    total_tokens, attempts, backoff_seconds, stage_latencies_json,
                    total_latency_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    role = excluded.role,
                    config_name = excluded.config_name,
                    redacted_question = excluded.redacted_question,
                    retrieved_chunks_json = excluded.retrieved_chunks_json,
                    guardrail_flags_json = excluded.guardrail_flags_json,
                    refusal_reason = excluded.refusal_reason,
                    model_used = excluded.model_used,
                    cached = excluded.cached,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    thinking_tokens = excluded.thinking_tokens,
                    total_tokens = excluded.total_tokens,
                    attempts = excluded.attempts,
                    backoff_seconds = excluded.backoff_seconds,
                    stage_latencies_json = excluded.stage_latencies_json,
                    total_latency_ms = excluded.total_latency_ms
                """,
                (
                    trace_id,
                    ts,
                    role,
                    config_name,
                    redacted_question,
                    json.dumps(list(retrieved_chunks), ensure_ascii=False),
                    json.dumps(list(guardrail_flags), ensure_ascii=False),
                    refusal_reason,
                    model_used,
                    1 if cached else 0,
                    input_tokens,
                    output_tokens,
                    thinking_tokens,
                    total_tokens,
                    attempts,
                    backoff_seconds,
                    json.dumps(stage_latencies_ms, sort_keys=True),
                    float(total_latency_ms),
                ),
            )
            conn.commit()

    def log_trace_safely(self, **kwargs: Any) -> bool:
        """Write trace row, logging a warning instead of raising on DB errors."""
        try:
            self.write_trace(**kwargs)
            return True
        except Exception as exc:  # noqa: BLE001 — observability must never break /query
            logger.warning(
                "Failed to write query trace (trace_id=%s, error=%s): %s",
                kwargs.get("trace_id"),
                type(exc).__name__,
                exc,
            )
            return False

    def trace_exists(self, trace_id: str) -> bool:
        """Return True if *trace_id* exists in the traces table."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM traces WHERE trace_id = ? LIMIT 1",
                (trace_id,),
            ).fetchone()
        return row is not None

    def upsert_feedback(
        self,
        *,
        trace_id: str,
        rating: FeedbackRating,
        comment: str | None = None,
    ) -> FeedbackResponse | None:
        """Store or replace feedback for an existing trace_id; returns None if trace missing."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cleaned_comment = comment.strip() if comment and comment.strip() else None
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM traces WHERE trace_id = ? LIMIT 1",
                (trace_id,),
            ).fetchone()
            if exists is None:
                return None

            conn.execute(
                """
                INSERT INTO feedback (trace_id, rating, comment, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    rating = excluded.rating,
                    comment = excluded.comment,
                    updated_at = excluded.updated_at
                """,
                (trace_id, rating, cleaned_comment, now, now),
            )
            conn.commit()
        return FeedbackResponse(
            trace_id=trace_id,
            rating=rating,
            comment=cleaned_comment,
            updated_at=now,
        )

    def get_trace_row(self, trace_id: str) -> dict[str, Any] | None:
        """Fetch raw trace row as a dict (primarily for unit tests)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_metrics_summary(self) -> MetricsSummaryResponse:
        """Aggregate trace and feedback metrics cleanly (returns empty summary when no traces exist)."""
        with self._connect() as conn:
            trace_rows = conn.execute(
                """
                SELECT rowid, trace_id, timestamp, role, guardrail_flags_json,
                       refusal_reason, model_used, cached, total_tokens,
                       stage_latencies_json, total_latency_ms
                FROM traces
                ORDER BY rowid DESC
                """
            ).fetchall()
            feedback_rows = conn.execute(
                "SELECT rating FROM feedback"
            ).fetchall()

        request_count = len(trace_rows)
        if request_count == 0:
            feedback_count = len(feedback_rows)
            up_count = sum(1 for r in feedback_rows if r["rating"] == "up")
            return MetricsSummaryResponse(
                request_count=0,
                stage_latencies={},
                refusal_rate=0.0,
                refusals_by_reason={},
                guardrail_block_rate=0.0,
                cache_hit_rate=0.0,
                avg_tokens=None,
                thumbs_up_ratio=round(up_count / feedback_count, 4) if feedback_count else None,
                feedback_count=feedback_count,
                last_20_traces=[],
            )

        stage_buckets: dict[str, list[float]] = {}
        refusals_by_reason: Counter[str] = Counter()
        refusal_count = 0
        guardrail_block_count = 0
        llm_attempted_count = 0
        cached_count = 0
        token_values: list[int] = []

        for row in trace_rows:
            reason = row["refusal_reason"]
            if reason is not None:
                refusal_count += 1
                refusals_by_reason[normalize_refusal_reason(str(reason))] += 1

            flags = json.loads(row["guardrail_flags_json"] or "[]")
            if (reason in GUARDRAIL_REFUSAL_REASONS) or any(
                str(f).startswith(("input_block:", "output_block:")) for f in flags
            ):
                guardrail_block_count += 1

            if row["model_used"] is not None or bool(row["cached"]):
                llm_attempted_count += 1
                if bool(row["cached"]):
                    cached_count += 1

            if row["total_tokens"] is not None:
                token_values.append(int(row["total_tokens"]))

            stages = json.loads(row["stage_latencies_json"] or "{}")
            for stage_name, val in stages.items():
                stage_buckets.setdefault(str(stage_name), []).append(float(val))
            stage_buckets.setdefault("total", []).append(float(row["total_latency_ms"]))

        stage_latencies = {
            stage: StageLatencySummary(
                p50_ms=round(_percentile(sorted(vals), 50.0), 2),
                p95_ms=round(_percentile(sorted(vals), 95.0), 2),
                count=len(vals),
            )
            for stage, vals in sorted(stage_buckets.items())
            if vals
        }

        feedback_count = len(feedback_rows)
        up_count = sum(1 for r in feedback_rows if r["rating"] == "up")

        last_20 = [
            TraceSummaryItem(
                trace_id=str(row["trace_id"]),
                timestamp=str(row["timestamp"]),
                role=str(row["role"]),
                refusal_reason=row["refusal_reason"],
                latency_ms=round(float(row["total_latency_ms"]), 2),
            )
            for row in trace_rows[:20]
        ]

        return MetricsSummaryResponse(
            request_count=request_count,
            stage_latencies=stage_latencies,
            refusal_rate=round(refusal_count / request_count, 4),
            refusals_by_reason=dict(sorted(refusals_by_reason.items())),
            guardrail_block_rate=round(guardrail_block_count / request_count, 4),
            cache_hit_rate=round(cached_count / llm_attempted_count, 4)
            if llm_attempted_count > 0
            else 0.0,
            avg_tokens=round(sum(token_values) / len(token_values), 2)
            if token_values
            else None,
            thumbs_up_ratio=round(up_count / feedback_count, 4)
            if feedback_count > 0
            else None,
            feedback_count=feedback_count,
            last_20_traces=last_20,
        )
