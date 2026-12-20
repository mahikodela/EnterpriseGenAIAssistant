"""FastAPI application exposing /auth/*, /query, /health, and /roles."""

from __future__ import annotations

import logging
import os
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, AsyncIterator, Callable, Sequence

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from src.auth.deps import AuthContext, get_current_role, get_current_user_info
from src.auth.ratelimit import LoginRateLimiter
from src.auth.store import UserStore
from src.auth.tokens import (
    TOKEN_EXPIRY_SECONDS,
    create_access_token,
    validate_auth_secret,
)
from src.config import CorpusConfig, get_corpus_config, get_env_config
from src.generation.answer import (
    LLMGenerator,
    QueryRewriterFn,
    RetrieverFn,
    _extract_dense_gate_score,
    answer_question,
)
from src.generation.llm import LLMClient
from src.obs.tracing import DEFAULT_TRACES_DB_PATH, TraceStore
from src.retrieval.bm25 import BM25Index
from src.retrieval.dense import retrieve as dense_retrieve
from src.retrieval.hybrid import retrieve_with_stages as hybrid_retrieve_with_stages
from src.retrieval.rerank import Reranker
from src.retrieval.rewrite import rewrite as rewrite_query
from src.schemas import (
    AccessLevel,
    AnswerResponse,
    FeedbackRequest,
    FeedbackResponse,
    LoginRequest,
    MetricsSummaryResponse,
    QueryPayload,
    QueryRequest,
    RetrievedChunk,
    TokenResponse,
    UserInfo,
)
from src.store.vectorstore import VectorStore

logger = logging.getLogger(__name__)


SUPPORTED_PIPELINE_CONFIGS: tuple[str, ...] = (
    "dense_only",
    "hybrid",
    "hybrid_rerank",
    "hybrid_rerank_rewrite",
)
DEFAULT_API_CONFIG: str = "hybrid_rerank"


class FeedbackRateLimiter:
    """In-memory per-process sliding-window rate limiter for POST /feedback."""

    def __init__(
        self,
        *,
        max_requests: int = 30,
        window_seconds: int = 60,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._now = now_fn
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = {}

    def check_and_record(self, key: str) -> int | None:
        """Record a feedback request or return Retry-After seconds if rate-limited."""
        normalized = key.strip().lower() or "anonymous"
        now = self._now()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._events.setdefault(normalized, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(bucket[0] + self._window_seconds - now + 0.999))
                return retry_after
            bucket.append(now)
            return None


@dataclass
class RetrievalStageOutput:
    """Intermediate and final outputs from running a pipeline's retrieval stages."""

    results: list[RetrievedChunk]
    fused_pool: list[RetrievedChunk]
    stage_latencies_ms: dict[str, float]


@dataclass
class RAGPipeline:
    """Assembled RAG and authentication components exposed to API routes."""

    corpus_config: CorpusConfig
    vector_store: VectorStore
    llm: LLMGenerator | None
    retriever: RetrieverFn
    auth_context: AuthContext | None = None
    top_k: int = 5
    config_name: str = "dense_only"
    query_rewriter: QueryRewriterFn | None = None
    _stage_retriever: Any = field(default=None, repr=False)
    _default_retriever: RetrieverFn | None = field(default=None, repr=False)
    _reranker: Reranker | None = field(default=None, repr=False)
    embed_model: str = ""
    rerank_model: str = ""
    guardrails_enabled: bool = True
    prompt_canary: str = field(default="", repr=False)
    secrets: tuple[str, ...] = field(default=(), repr=False)
    trace_store: TraceStore | None = None
    feedback_limiter: FeedbackRateLimiter = field(default_factory=FeedbackRateLimiter)

    def warm_up(self) -> None:
        """Pre-load local embedding and reranker models with zero LLM calls."""
        embedder = getattr(self.vector_store, "_embedder", None)
        encode_fn = getattr(embedder, "encode", None)
        if callable(encode_fn):
            encode_fn(["warmup"], show_progress_bar=False)
        if self._reranker is not None and getattr(self._reranker, "_predict_fn", None) is None:
            self._reranker._get_model()
        warm_role = self.corpus_config.lowest_privilege_role()
        self.retrieve_with_stages("warmup", role=warm_role, k=1)

    def retrieve_with_stages(
        self,
        question: str,
        *,
        role: str,
        history: Sequence[dict[str, str]] = (),
        k: int | None = None,
    ) -> RetrievalStageOutput:
        """Run retrieval stages for *question* under *role*, recording stage timings."""
        allowed_levels = self.corpus_config.roles[role]
        active_k = self.top_k if k is None else k
        if (
            self._stage_retriever is not None
            and (self._default_retriever is None or self.retriever is self._default_retriever)
        ):
            return self._stage_retriever(question, active_k, allowed_levels, history)

        dense_start = time.perf_counter()
        results = self.retriever(question, active_k, allowed_levels)
        dense_ms = round((time.perf_counter() - dense_start) * 1000.0, 2)
        return RetrievalStageOutput(
            results=results,
            fused_pool=list(results),
            stage_latencies_ms={"dense": dense_ms},
        )

    def query(self, request: QueryRequest) -> AnswerResponse:
        """Execute end-to-end grounded retrieval, answer generation, and safe trace logging."""
        stage_latencies: dict[str, float] = {}
        pool_dense_scores: list[float] = []
        trace_sink: dict[str, Any] = {}

        def _timed_retrieve(
            q: str, limit: int, allowed_levels: Sequence[AccessLevel]
        ) -> list[RetrievedChunk]:
            if (
                self._stage_retriever is not None
                and (self._default_retriever is None or self.retriever is self._default_retriever)
            ):
                stage_out = self._stage_retriever(
                    q, limit, allowed_levels, (), run_rewrite=False
                )
                stage_latencies.update(stage_out.stage_latencies_ms)
                pool_dense = _extract_dense_gate_score(stage_out.fused_pool)
                if pool_dense > 0.0:
                    pool_dense_scores.append(pool_dense)
                return stage_out.results
            ret_start = time.perf_counter()
            results = self.retriever(q, limit, allowed_levels)
            stage_latencies["dense" if self.config_name == "dense_only" else "retrieval"] = round(
                (time.perf_counter() - ret_start) * 1000.0, 2
            )
            return results

        def _timed_rewriter(q: str, hist: Sequence[dict[str, str]]) -> str:
            if self.query_rewriter is None:
                return q
            rw_start = time.perf_counter()
            rewritten = self.query_rewriter(q, hist)
            stage_latencies["rewrite"] = round((time.perf_counter() - rw_start) * 1000.0, 2)
            return rewritten

        response = answer_question(
            request,
            corpus_config=self.corpus_config,
            retriever=_timed_retrieve,
            query_rewriter=_timed_rewriter if self.query_rewriter is not None else None,
            llm=self.llm,
            k=self.top_k,
            guardrails_enabled=self.guardrails_enabled,
            prompt_canary=self.prompt_canary,
            secrets=self.secrets,
            trace_sink=trace_sink,
            retrieval_stage_latencies=stage_latencies,
            retrieval_dense_scores=pool_dense_scores,
        )
        if self.trace_store is not None and trace_sink:
            self.trace_store.log_trace_safely(
                config_name=self.config_name,
                **trace_sink,
            )
        return response


def build_pipeline(
    config_name: str = "dense_only",
    *,
    corpus_config: CorpusConfig | None = None,
    vector_store: VectorStore | None = None,
    bm25_index: BM25Index | None = None,
    reranker: Reranker | None = None,
    llm: LLMGenerator | None = None,
    auth_context: AuthContext | None = None,
    auth_db_path: Path | str | None = None,
    auth_secret: str | None = None,
    traces_db_path: Path | str | None = None,
    trace_store: TraceStore | None = None,
    rate_limiter: LoginRateLimiter | None = None,
    feedback_limiter: FeedbackRateLimiter | None = None,
    enable_model_fallbacks: bool = False,
    skip_llm: bool = False,
    skip_auth: bool = False,
    guardrails_enabled: bool | None = None,
    prompt_canary: str | None = None,
    top_k: int = 5,
) -> RAGPipeline:
    """Assemble corpus config, retrievers, LLM client, guardrails, and optional auth context."""
    if config_name not in SUPPORTED_PIPELINE_CONFIGS:
        supported = ", ".join(repr(name) for name in SUPPORTED_PIPELINE_CONFIGS)
        raise ValueError(
            f"Unknown pipeline config {config_name!r}. Supported configs: {supported}."
        )
    cfg = corpus_config if corpus_config is not None else get_corpus_config()
    active_guardrails = cfg.guardrails_enabled if guardrails_enabled is None else guardrails_enabled
    store = vector_store if vector_store is not None else VectorStore()

    need_llm = not skip_llm and llm is None
    need_auth = not skip_auth and auth_context is None and (auth_db_path is None or auth_secret is None)
    need_canary = active_guardrails and prompt_canary is None and not skip_llm
    try:
        env_cfg = get_env_config()
    except ValueError:
        if need_llm or need_auth or need_canary:
            raise
        env_cfg = None  # type: ignore[assignment]

    if prompt_canary is not None:
        resolved_canary = prompt_canary.strip()
    elif env_cfg is not None:
        resolved_canary = env_cfg.PROMPT_CANARY.strip()
    else:
        resolved_canary = ""

    if active_guardrails and not skip_llm and len(resolved_canary) < 8:
        raise RuntimeError(
            "PROMPT_CANARY is missing or too short (minimum 8 characters); "
            "configure PROMPT_CANARY in .env before starting the assistant."
        )

    llm_client: LLMGenerator | None
    if llm is not None:
        llm_client = llm
    elif need_llm:
        fallbacks = env_cfg.gen_model_fallbacks if enable_model_fallbacks else ()
        llm_client = LLMClient(
            fallback_models=fallbacks,
            enable_backup_provider=enable_model_fallbacks,
        )
    else:
        llm_client = None

    resolved_auth_context: AuthContext | None = auth_context
    if resolved_auth_context is None and not skip_auth:
        if need_auth:
            resolved_secret = validate_auth_secret(env_cfg.AUTH_SECRET)
        else:
            resolved_secret = validate_auth_secret(
                auth_secret if auth_secret is not None else env_cfg.AUTH_SECRET
            )
        resolved_db = Path(auth_db_path) if auth_db_path is not None else env_cfg.auth_db_path
        user_store = UserStore(resolved_db)
        user_store.seed_demo_users(cfg.demo_users)
        resolved_auth_context = AuthContext(
            user_store=user_store,
            corpus_config=cfg,
            auth_secret=resolved_secret,
            rate_limiter=rate_limiter if rate_limiter is not None else LoginRateLimiter(),
        )

    def _dense_fn(
        query: str, limit: int, allowed_levels: Sequence[AccessLevel]
    ) -> list[RetrievedChunk]:
        return dense_retrieve(query, limit, allowed_levels, vector_store=store)

    active_bm25 = bm25_index if bm25_index is not None else (
        BM25Index() if config_name != "dense_only" else None
    )
    uses_rerank = config_name in ("hybrid_rerank", "hybrid_rerank_rewrite")
    active_reranker = reranker if reranker is not None else (
        Reranker() if uses_rerank else None
    )
    uses_rewrite = config_name == "hybrid_rerank_rewrite"

    def _rewrite(question: str, history: Sequence[dict[str, str]]) -> str:
        if not history or llm_client is None:
            return question
        return rewrite_query(question, history, llm=llm_client)

    active_rewriter: QueryRewriterFn | None = _rewrite if uses_rewrite else None

    def _stage_retrieve(
        question: str,
        limit: int,
        allowed_levels: Sequence[AccessLevel],
        history: Sequence[dict[str, str]] = (),
        *,
        run_rewrite: bool = True,
    ) -> RetrievalStageOutput:
        search_query = question
        stage_latencies: dict[str, float] = {}
        if uses_rewrite and run_rewrite:
            rw_start = time.perf_counter()
            search_query = _rewrite(question, history)
            stage_latencies["rewrite"] = round((time.perf_counter() - rw_start) * 1000.0, 2)

        if config_name == "dense_only":
            dense_start = time.perf_counter()
            dense_results = _dense_fn(search_query, limit, allowed_levels)
            stage_latencies["dense"] = round((time.perf_counter() - dense_start) * 1000.0, 2)
            return RetrievalStageOutput(
                results=dense_results,
                fused_pool=list(dense_results),
                stage_latencies_ms=stage_latencies,
            )

        hybrid_out = hybrid_retrieve_with_stages(
            search_query,
            limit,
            allowed_levels,
            dense_fn=_dense_fn,
            bm25_index=active_bm25,
            candidate_k=cfg.hybrid_candidate_k,
            rrf_k=cfg.rrf_k,
        )
        stage_latencies.update(hybrid_out.stage_latencies_ms)
        if not uses_rerank or active_reranker is None:
            return RetrievalStageOutput(
                results=hybrid_out.results,
                fused_pool=hybrid_out.fused_pool,
                stage_latencies_ms=stage_latencies,
            )

        rerank_start = time.perf_counter()
        reranked = active_reranker.rerank(
            search_query,
            hybrid_out.fused_pool,
            top_k=limit,
            max_candidates=cfg.rerank_candidates,
        )
        stage_latencies["rerank"] = round((time.perf_counter() - rerank_start) * 1000.0, 2)
        return RetrievalStageOutput(
            results=reranked,
            fused_pool=hybrid_out.fused_pool,
            stage_latencies_ms=stage_latencies,
        )

    def _retrieve(
        query: str, limit: int, allowed_levels: Sequence[AccessLevel]
    ) -> list[RetrievedChunk]:
        if config_name == "dense_only":
            return _dense_fn(query, limit, allowed_levels)
        hybrid_out = hybrid_retrieve_with_stages(
            query,
            limit,
            allowed_levels,
            dense_fn=_dense_fn,
            bm25_index=active_bm25,
            candidate_k=cfg.hybrid_candidate_k,
            rrf_k=cfg.rrf_k,
        )
        if not uses_rerank or active_reranker is None:
            return hybrid_out.results
        return active_reranker.rerank(
            query,
            hybrid_out.fused_pool,
            top_k=limit,
            max_candidates=cfg.rerank_candidates,
        )

    collected_secrets: list[str] = []
    if resolved_auth_context is not None:
        collected_secrets.append(resolved_auth_context.auth_secret)
    if env_cfg is not None:
        collected_secrets.extend(
            [
                env_cfg.AUTH_SECRET,
                env_cfg.GEMINI_API_KEY,
                env_cfg.BACKUP_LLM_API_KEY,
            ]
        )
    unique_secrets = tuple(dict.fromkeys(s for s in collected_secrets if s and s.strip()))

    resolved_traces_db = (
        Path(traces_db_path)
        if traces_db_path is not None
        else (env_cfg.traces_db_path if env_cfg is not None else DEFAULT_TRACES_DB_PATH)
    )
    resolved_trace_store = (
        trace_store if trace_store is not None else TraceStore(resolved_traces_db)
    )

    return RAGPipeline(
        corpus_config=cfg,
        vector_store=store,
        llm=llm_client,
        retriever=_retrieve,
        auth_context=resolved_auth_context,
        top_k=top_k,
        config_name=config_name,
        query_rewriter=active_rewriter,
        _stage_retriever=_stage_retrieve,
        _default_retriever=_retrieve,
        _reranker=active_reranker,
        embed_model=(
            getattr(store, "embed_model", "")
            or (env_cfg.EMBED_MODEL if env_cfg is not None else "")
        ),
        rerank_model=active_reranker.model_name if active_reranker is not None else "",
        guardrails_enabled=active_guardrails,
        prompt_canary=resolved_canary,
        secrets=unique_secrets,
        trace_store=resolved_trace_store,
        feedback_limiter=feedback_limiter if feedback_limiter is not None else FeedbackRateLimiter(),
    )


def _resolve_ui_origin(ui_origin: str | None) -> str:
    if ui_origin and ui_origin.strip():
        return ui_origin.strip().rstrip("/")
    env_origin = os.getenv("UI_ORIGIN", "").strip()
    return (env_origin or "http://localhost:8501").rstrip("/")


def create_app(
    pipeline: RAGPipeline | None = None,
    *,
    config_name: str = DEFAULT_API_CONFIG,
    ui_origin: str | None = None,
) -> FastAPI:
    """Create the FastAPI app, validating AUTH_SECRET, seeding auth DB, and warming local models."""
    holder: dict[str, RAGPipeline | None] = {"pipeline": pipeline}

    def get_pipeline() -> RAGPipeline:
        if holder["pipeline"] is None:
            holder["pipeline"] = build_pipeline(
                config_name=config_name, enable_model_fallbacks=True
            )
        return holder["pipeline"]  # type: ignore[return-value]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        active = get_pipeline()
        try:
            active.warm_up()
        except Exception as exc:  # noqa: BLE001 — log warning rather than crashing if test store is empty
            logger.warning("Startup warm-up skipped (%s)", type(exc).__name__)
        llm_obj = active.llm
        if llm_obj is not None:
            provider_mode = getattr(llm_obj, "provider", "gemini")
            active_model = getattr(llm_obj, "model", None) or "none"
            key_set = bool(getattr(llm_obj, "has_active_api_key", False))
            logger.info(
                "Startup LLM provider: mode=%s, model=%s, key_set=%s",
                provider_mode,
                active_model,
                key_set,
            )
            if hasattr(llm_obj, "backup_enabled"):
                logger.info(
                    "Startup LLM backup status: enabled=%s, configured=%s, model=%s",
                    bool(getattr(llm_obj, "_backup_requested", False)),
                    bool(getattr(llm_obj, "backup_enabled", False)),
                    getattr(llm_obj, "backup_model", None) or "none",
                )
        yield

    application = FastAPI(
        title="Enterprise RAG Assistant",
        version="0.2.0",
        lifespan=lifespan,
    )
    application.state.get_pipeline = get_pipeline

    allowed_origin = _resolve_ui_origin(ui_origin)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[allowed_origin],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @application.get("/health")
    def health() -> dict[str, Any]:
        active = get_pipeline()
        return {
            "status": "ok",
            "config": active.config_name,
            "corpus_name": active.corpus_config.corpus_name,
            "indexed_chunks": active.vector_store.count(),
        }

    @application.get("/roles")
    def roles() -> dict[str, Any]:
        active = get_pipeline()
        return {
            "roles": list(active.corpus_config.roles.keys()),
            "guest_role": active.corpus_config.lowest_privilege_role(),
        }

    @application.post("/auth/login", response_model=TokenResponse)
    def login(credentials: LoginRequest) -> TokenResponse:
        active = get_pipeline()
        auth_ctx = active.auth_context

        retry_after = auth_ctx.rate_limiter.check_retry_after(credentials.username)
        if retry_after is not None:
            logger.warning(
                "Login rate limit exceeded for username=%r",
                credentials.username.strip().lower(),
            )
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        user = auth_ctx.user_store.verify_credentials(
            credentials.username.strip(), credentials.password
        )
        if user is None or user.role not in active.corpus_config.roles:
            auth_ctx.rate_limiter.record_failure(credentials.username)
            logger.warning(
                "Failed login attempt for username=%r",
                credentials.username.strip().lower(),
            )
            raise HTTPException(status_code=401, detail="Invalid username or password")

        auth_ctx.rate_limiter.reset(user.username)
        token = create_access_token(
            user.username, user.role, secret=auth_ctx.auth_secret
        )
        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=TOKEN_EXPIRY_SECONDS,
            username=user.username,
            role=user.role,
        )

    @application.get("/auth/me", response_model=UserInfo)
    def auth_me(user_info: UserInfo = Depends(get_current_user_info)) -> UserInfo:
        return user_info

    @application.post("/query", response_model=AnswerResponse)
    def query(
        payload: QueryPayload,
        role: str = Depends(get_current_role),
    ) -> AnswerResponse:
        active = get_pipeline()
        internal_request = QueryRequest.model_validate(
            {
                "question": payload.question,
                "role": role,
                "session_id": payload.session_id,
                "history": payload.history,
            },
            context={"corpus_config": active.corpus_config},
        )
        return active.query(internal_request)

    @application.post("/feedback", response_model=FeedbackResponse)
    def feedback(
        payload: FeedbackRequest,
        request: Request,
        user_info: UserInfo = Depends(get_current_user_info),
    ) -> FeedbackResponse:
        active = get_pipeline()
        if active.trace_store is None:
            raise HTTPException(status_code=503, detail="Trace storage is unavailable.")
        client_host = request.client.host if request.client else "unknown"
        rate_key = f"{user_info.username}:{client_host}"
        retry_after = active.feedback_limiter.check_and_record(rate_key)
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail="Too many feedback submissions. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        stored = active.trace_store.upsert_feedback(
            trace_id=payload.trace_id,
            rating=payload.rating,
            comment=payload.comment,
        )
        if stored is None:
            raise HTTPException(status_code=404, detail="Trace ID not found.")
        return stored

    @application.get("/metrics-summary", response_model=MetricsSummaryResponse)
    def metrics_summary(
        user_info: UserInfo = Depends(get_current_user_info),
    ) -> MetricsSummaryResponse:
        if not user_info.authenticated:
            raise HTTPException(status_code=401, detail="Authentication required.")
        active = get_pipeline()
        if user_info.role not in active.corpus_config.dashboard_roles:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to view operational metrics.",
            )
        if active.trace_store is None:
            return TraceStore().get_metrics_summary()
        return active.trace_store.get_metrics_summary()

    return application


app: FastAPI = create_app()
