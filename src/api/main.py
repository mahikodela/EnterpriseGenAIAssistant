"""FastAPI application exposing /query, /health, and /roles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from fastapi import FastAPI

from src.config import CorpusConfig, get_corpus_config
from src.generation.answer import LLMGenerator, RetrieverFn, answer_question
from src.generation.llm import LLMClient
from src.retrieval.dense import retrieve as dense_retrieve
from src.schemas import AccessLevel, AnswerResponse, QueryRequest, RetrievedChunk
from src.store.vectorstore import VectorStore


@dataclass
class RAGPipeline:
    """Assembled RAG components exposed to API routes."""

    corpus_config: CorpusConfig
    vector_store: VectorStore
    llm: LLMGenerator
    retriever: RetrieverFn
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
    *,
    corpus_config: CorpusConfig | None = None,
    vector_store: VectorStore | None = None,
    llm: LLMGenerator | None = None,
    top_k: int = 5,
) -> RAGPipeline:
    """Assemble corpus config, VectorStore, dense retriever, and LLM client."""
    cfg = corpus_config if corpus_config is not None else get_corpus_config()
    store = vector_store if vector_store is not None else VectorStore()
    llm_client = llm if llm is not None else LLMClient()

    def _retrieve(
        query: str, k: int, allowed_levels: Sequence[AccessLevel]
    ) -> list[RetrievedChunk]:
        return dense_retrieve(query, k, allowed_levels, vector_store=store)

    return RAGPipeline(
        corpus_config=cfg,
        vector_store=store,
        llm=llm_client,
        retriever=_retrieve,
        top_k=top_k,
    )


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create the FastAPI app, optionally injecting a pre-built pipeline for tests."""
    application = FastAPI(title="Enterprise RAG Assistant", version="0.1.0")
    holder: dict[str, RAGPipeline | None] = {"pipeline": pipeline}

    def get_pipeline() -> RAGPipeline:
        if holder["pipeline"] is None:
            holder["pipeline"] = build_pipeline()
        return holder["pipeline"]  # type: ignore[return-value]

    @application.get("/health")
    def health() -> dict[str, Any]:
        active = get_pipeline()
        return {
            "status": "ok",
            "corpus_name": active.corpus_config.corpus_name,
            "indexed_chunks": active.vector_store.count(),
        }

    @application.get("/roles")
    def roles() -> dict[str, dict[str, list[AccessLevel]]]:
        active = get_pipeline()
        return {"roles": active.corpus_config.roles}

    @application.post("/query", response_model=AnswerResponse)
    def query(request: QueryRequest) -> AnswerResponse:
        active = get_pipeline()
        return active.query(request)

    return application


app: FastAPI = create_app()
