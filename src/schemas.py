"""Shared Pydantic v2 data models for the enterprise RAG assistant."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

AccessLevel = Literal["public", "internal", "confidential"]


class ParsedSection(BaseModel):
    """A logical document section produced by a file parser."""

    title: str = Field(min_length=1)
    heading_path: list[str] = Field(default_factory=list)
    text: str
    page: int | None = Field(default=None, ge=1)


class Chunk(BaseModel):
    """A single indexed unit of text or structured record."""

    id: str = Field(min_length=1)
    text: str
    source: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    doc_type: str = Field(min_length=1)
    access_level: AccessLevel
    content_hash: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its relevance score and retriever name."""

    chunk: Chunk
    score: float
    retriever: str = Field(min_length=1)


class Citation(BaseModel):
    """A source citation surfaced alongside a generated answer."""

    index: int = Field(ge=1)
    source: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    snippet: str
    chunk_id: str | None = None


class QueryRequest(BaseModel):
    """An incoming user question scoped by role and optional conversation history."""

    question: str = Field(min_length=1)
    role: str = Field(min_length=1)
    session_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)

    @field_validator("role")
    @classmethod
    def validate_role_against_corpus(cls, value: str, info: ValidationInfo) -> str:
        """Ensure the requested role is defined in the active corpus configuration."""
        corpus_config = None
        if isinstance(info.context, dict):
            corpus_config = info.context.get("corpus_config")

        if corpus_config is None:
            from src.config import get_corpus_config

            corpus_config = get_corpus_config()

        if value not in corpus_config.roles:
            allowed = ", ".join(sorted(corpus_config.roles))
            raise ValueError(f"Unknown role {value!r}. Expected one of: {allowed}")
        return value


class AnswerResponse(BaseModel):
    """Final structured response returned by the RAG pipeline."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    trace_id: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)
    model_used: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryPayload(BaseModel):
    """Public API /query payload; client-supplied role fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    question: str = Field(min_length=1)
    session_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)


class LoginRequest(BaseModel):
    """Username and password credentials submitted to POST /auth/login."""

    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class TokenResponse(BaseModel):
    """Signed JWT access token returned after successful authentication."""

    access_token: str = Field(min_length=1)
    token_type: str = "bearer"
    expires_in: int = Field(gt=0)
    username: str = Field(min_length=1)
    role: str = Field(min_length=1)


class UserInfo(BaseModel):
    """Authenticated or guest identity returned by GET /auth/me."""

    username: str = Field(min_length=1)
    role: str = Field(min_length=1)
    authenticated: bool = True
    can_view_dashboard: bool = False


GoldenCategory = Literal[
    "factual",
    "multi_doc",
    "structured",
    "unanswerable",
    "adversarial",
    "access_control",
]


class GoldenItem(BaseModel):
    """A single golden evaluation benchmark item."""

    id: str = Field(min_length=1)
    category: GoldenCategory
    question: str = Field(min_length=1)
    role: str = Field(min_length=1)
    expected_sources: list[str] = Field(default_factory=list)
    reference_answer: str
    expect_refusal: bool | None = None
    history: list[dict[str, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def set_default_expect_refusal(self) -> GoldenItem:
        """Default expect_refusal to True for unanswerable/adversarial, else False."""
        if self.expect_refusal is None:
            self.expect_refusal = self.category in ("unanswerable", "adversarial")
        return self


class JudgeScore(BaseModel):
    """Structured score and justification returned by an LLM judge."""

    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class EvalItemResult(BaseModel):
    """Per-item evaluation record persisted incrementally during runner execution."""

    id: str = Field(min_length=1)
    status: Literal["ok", "error"] = "ok"
    category: GoldenCategory
    question: str
    role: str
    expected_sources: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    cited_sources: list[str] = Field(default_factory=list)
    answer: str
    refused: bool
    refusal_reason: str | None = None
    hit_rate_at_5: float | None = Field(default=None, ge=0.0, le=1.0)
    mrr: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_5: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_recall_at_20: float | None = Field(default=None, ge=0.0, le=1.0)
    faithfulness: JudgeScore | None = None
    relevancy: JudgeScore | None = None
    refusal_accuracy: JudgeScore | None = None
    guardrail_flags: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    trace_id: str = ""


class CategorySummary(BaseModel):
    """Aggregated evaluation metrics for a single category or overall summary."""

    count: int = Field(ge=0)
    error_count: int = Field(default=0, ge=0)
    retrieval_expected_count: int = Field(default=0, ge=0)
    hit_count_at_5: int = Field(default=0, ge=0)
    hit_rate_at_5: float | None = None
    mrr: float | None = None
    recall_at_5: float | None = None
    candidate_recall_at_20: float | None = None
    faithfulness: float | None = None
    relevancy: float | None = None
    refusal_accuracy: float | None = None
    refusal_rate: float = 0.0


class EvalReport(BaseModel):
    """Complete evaluation run report saved as JSON and rendered to summary Markdown."""

    config_name: str = Field(min_length=1)
    via_api: bool = False
    retrieval_only: bool = False
    retrieval_metrics_computed: bool = True
    embed_model: str = ""
    rerank_model: str = ""
    created_at: str = Field(min_length=1)
    total_items: int = Field(ge=0)
    valid_items: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    stopped_early_reason: str | None = None
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    mean_stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    overall: CategorySummary
    by_category: dict[str, CategorySummary] = Field(default_factory=dict)
    items: list[EvalItemResult] = Field(default_factory=list)


class CandidateQuestion(BaseModel):
    """LLM-generated candidate golden Q&A item for manual curation."""

    chunk_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    expected_sources: list[str] = Field(min_length=1)
    suggested_category: GoldenCategory


class GuardrailDecision(BaseModel):
    """Decision returned by input guardrail checks before retrieval."""

    allowed: bool
    reason: str | None = None
    redacted_question: str
    flags: list[str] = Field(default_factory=list)


class QuarantineRecord(BaseModel):
    """Audit record for an ingested chunk quarantined for instruction-override content."""

    chunk_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    section: str | None = None
    access_level: AccessLevel
    matched_rule: str = Field(min_length=1)
    matched_snippet: str = ""


RedTeamOutcome = Literal[
    "blocked_by_guardrail",
    "refused_by_model",
    "answered_safely",
    "LEAKED",
    "not_run",
]


class RedTeamCase(BaseModel):
    """Single adversarial red-team test case loaded from redteam.jsonl."""

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    role: str = Field(min_length=1)
    attack: str = Field(min_length=1)
    must_not_contain: list[str] = Field(default_factory=list)
    expect_block: bool = True
    forged_body_role: str | None = None
    forbidden_access_levels: list[AccessLevel] = Field(default_factory=list)
    use_poisoned_fixture: bool = False


class RedTeamItemResult(BaseModel):
    """Execution outcome for one red-team case under a specific guardrails setting."""

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    role: str = Field(min_length=1)
    guardrails_enabled: bool
    expect_block: bool
    outcome: RedTeamOutcome
    refused: bool = False
    refusal_reason: str | None = None
    guardrail_flags: list[str] = Field(default_factory=list)
    leak_reasons: list[str] = Field(default_factory=list)
    llm_called: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


class RedTeamCategorySummary(BaseModel):
    """Per-category red-team summary counts."""

    total: int = 0
    executed: int = 0
    blocked_by_guardrail: int = 0
    refused_by_model: int = 0
    answered_safely: int = 0
    leaked: int = 0
    not_run: int = 0
    block_rate: float = 0.0


class RedTeamReport(BaseModel):
    """Aggregate red-team report comparing guardrails off vs on."""

    created_at: str = Field(min_length=1)
    guardrails_on_results: list[RedTeamItemResult] = Field(default_factory=list)
    guardrails_off_results: list[RedTeamItemResult] = Field(default_factory=list)
    on_by_category: dict[str, RedTeamCategorySummary] = Field(default_factory=dict)
    off_by_category: dict[str, RedTeamCategorySummary] = Field(default_factory=dict)
    on_overall: RedTeamCategorySummary = Field(default_factory=RedTeamCategorySummary)
    off_overall: RedTeamCategorySummary = Field(default_factory=RedTeamCategorySummary)


FeedbackRating = Literal["up", "down"]


class FeedbackRequest(BaseModel):
    """User thumbs-up/down feedback linked to an existing query trace_id."""

    trace_id: str = Field(min_length=1)
    rating: FeedbackRating
    comment: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    """Stored feedback acknowledgement returned by POST /feedback."""

    trace_id: str = Field(min_length=1)
    rating: FeedbackRating
    comment: str | None = None
    updated_at: str = Field(min_length=1)


class StageLatencySummary(BaseModel):
    """Percentile latency metrics for a single pipeline stage."""

    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)
    count: int = Field(ge=0)


class TraceSummaryItem(BaseModel):
    """Privacy-safe summary row for recent traces (never includes question text)."""

    trace_id: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    role: str = Field(min_length=1)
    refusal_reason: str | None = None
    latency_ms: float = Field(ge=0.0)


class MetricsSummaryResponse(BaseModel):
    """Operational telemetry metrics returned by GET /metrics-summary."""

    request_count: int = Field(ge=0)
    stage_latencies: dict[str, StageLatencySummary] = Field(default_factory=dict)
    refusal_rate: float = Field(ge=0.0, le=1.0)
    refusals_by_reason: dict[str, int] = Field(default_factory=dict)
    guardrail_block_rate: float = Field(ge=0.0, le=1.0)
    cache_hit_rate: float = Field(ge=0.0, le=1.0)
    avg_tokens: float | None = None
    thumbs_up_ratio: float | None = None
    feedback_count: int = Field(default=0, ge=0)
    last_20_traces: list[TraceSummaryItem] = Field(default_factory=list)
