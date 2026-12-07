"""Shared Pydantic v2 data models for the enterprise RAG assistant."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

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
