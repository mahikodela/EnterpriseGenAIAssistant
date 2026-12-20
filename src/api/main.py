"""FastAPI application exposing /auth/*, /query, /health, and /roles."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from fastapi import Depends, FastAPI, HTTPException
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
from src.generation.answer import LLMGenerator, RetrieverFn, answer_question
from src.generation.llm import LLMClient
from src.retrieval.dense import retrieve as dense_retrieve
from src.schemas import (
    AccessLevel,
    AnswerResponse,
    LoginRequest,
    QueryPayload,
    QueryRequest,
    RetrievedChunk,
    TokenResponse,
    UserInfo,
)
from src.store.vectorstore import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RAGPipeline:
    """Assembled RAG and authentication components exposed to API routes."""

    corpus_config: CorpusConfig
    vector_store: VectorStore
    llm: LLMGenerator
    retriever: RetrieverFn
    auth_context: AuthContext
    top_k: int = 5

    def query(self, request: QueryRequest) -> AnswerResponse:
        """Execute end-to-end grounded retrieval and answer generation."""
        return answer_question(
            request,
            corpus_config=self.corpus_config,
            retriever=self.retriever,
            llm=self.llm,
            k=self.top_k,
        )


def build_pipeline(
    config_name: str = "dense_only",
    *,
    corpus_config: CorpusConfig | None = None,
    vector_store: VectorStore | None = None,
    llm: LLMGenerator | None = None,
    auth_context: AuthContext | None = None,
    auth_db_path: Path | str | None = None,
    auth_secret: str | None = None,
    rate_limiter: LoginRateLimiter | None = None,
    enable_model_fallbacks: bool = False,
    top_k: int = 5,
) -> RAGPipeline:
    """Assemble corpus config, VectorStore, LLM client, and seeded auth context."""
    if config_name != "dense_only":
        raise ValueError(
            f"Unknown pipeline config {config_name!r}. Supported configs: 'dense_only'."
        )
    cfg = corpus_config if corpus_config is not None else get_corpus_config()
    store = vector_store if vector_store is not None else VectorStore()

    need_env = (
        llm is None
        or (auth_context is None and (auth_db_path is None or auth_secret is None))
    )
    env_cfg = get_env_config() if need_env else None
    if llm is not None:
        llm_client: LLMGenerator = llm
    else:
        fallbacks = env_cfg.gen_model_fallbacks if (enable_model_fallbacks and env_cfg is not None) else ()
        llm_client = LLMClient(fallback_models=fallbacks)

    if auth_context is None:
        resolved_secret = validate_auth_secret(
            auth_secret if auth_secret is not None else env_cfg.AUTH_SECRET  # type: ignore[union-attr]
        )
        resolved_db = (
            Path(auth_db_path)
            if auth_db_path is not None
            else env_cfg.auth_db_path  # type: ignore[union-attr]
        )
        user_store = UserStore(resolved_db)
        user_store.seed_demo_users(cfg.demo_users)
        auth_context = AuthContext(
            user_store=user_store,
            corpus_config=cfg,
            auth_secret=resolved_secret,
            rate_limiter=rate_limiter if rate_limiter is not None else LoginRateLimiter(),
        )

    def _retrieve(
        query: str, k: int, allowed_levels: Sequence[AccessLevel]
    ) -> list[RetrievedChunk]:
        return dense_retrieve(query, k, allowed_levels, vector_store=store)

    return RAGPipeline(
        corpus_config=cfg,
        vector_store=store,
        llm=llm_client,
        retriever=_retrieve,
        auth_context=auth_context,
        top_k=top_k,
    )


def _resolve_ui_origin(ui_origin: str | None) -> str:
    if ui_origin and ui_origin.strip():
        return ui_origin.strip().rstrip("/")
    env_origin = os.getenv("UI_ORIGIN", "").strip()
    return (env_origin or "http://localhost:8501").rstrip("/")


def create_app(
    pipeline: RAGPipeline | None = None,
    *,
    ui_origin: str | None = None,
) -> FastAPI:
    """Create the FastAPI app, validating AUTH_SECRET and seeding auth DB at startup."""
    holder: dict[str, RAGPipeline | None] = {"pipeline": pipeline}

    def get_pipeline() -> RAGPipeline:
        if holder["pipeline"] is None:
            holder["pipeline"] = build_pipeline(enable_model_fallbacks=True)
        return holder["pipeline"]  # type: ignore[return-value]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        get_pipeline()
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

    return application


app: FastAPI = create_app()
