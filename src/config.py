"""Configuration loading and validation for .env and corpus.yaml."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.schemas import AccessLevel

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH: Path = PROJECT_ROOT / ".env"
DEFAULT_CORPUS_CONFIG_PATH: Path = PROJECT_ROOT / "corpus.yaml"


class EnvConfig(BaseModel):
    """Validated environment configuration loaded from .env and process env."""

    model_config = ConfigDict(extra="ignore")

    GEMINI_API_KEY: str = Field(min_length=1)
    GEN_MODEL: str = Field(min_length=1)
    JUDGE_MODEL: str = Field(min_length=1)
    EMBED_MODEL: str = Field(min_length=1)
    RERANK_MODEL: str = Field(min_length=1)
    EMBED_QUERY_INSTRUCTION: str = ""
    CHROMA_DIR: str = Field(default="chroma_db", min_length=1)

    @field_validator("CHROMA_DIR", mode="before")
    @classmethod
    def default_chroma_dir_if_blank(cls, value: Any) -> Any:
        """Fallback to default chroma_db if CHROMA_DIR is unset or blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "chroma_db"
        return value

    @field_validator(
        "GEMINI_API_KEY",
        "GEN_MODEL",
        "JUDGE_MODEL",
        "EMBED_MODEL",
        "RERANK_MODEL",
        "CHROMA_DIR",
        mode="before",
    )
    @classmethod
    def strip_required_strings(cls, value: Any) -> Any:
        """Strip whitespace so blank environment values fail min_length checks."""
        if isinstance(value, str):
            return value.strip()
        return value

    @property
    def chroma_path(self) -> Path:
        """Resolved Path for the Chroma persistent directory."""
        raw = Path(self.CHROMA_DIR)
        return raw if raw.is_absolute() else PROJECT_ROOT / raw


class RawPathsConfig(BaseModel):
    """Input directories for unstructured and structured corpus sources."""

    unstructured: list[str] = Field(default_factory=list)
    structured: list[str] = Field(default_factory=list)


class StructuredSourceConfig(BaseModel):
    """Definition of a structured SQLite or CSV data source."""

    name: str = Field(min_length=1)
    type: Literal["sqlite", "csv"]
    path: str = Field(min_length=1)
    access_level: AccessLevel | None = None


class CorpusConfig(BaseModel):
    """Validated corpus configuration loaded from corpus.yaml."""

    corpus_name: str = Field(min_length=1)
    raw_paths: RawPathsConfig
    folder_to_access_level: dict[str, AccessLevel]
    roles: dict[str, list[AccessLevel]]
    structured_sources: list[StructuredSourceConfig] = Field(default_factory=list)
    structured_access_level: AccessLevel = "internal"
    table_descriptions: dict[str, str] = Field(default_factory=dict)
    summary_row_threshold: int = Field(default=50, ge=1)
    refusal_score_threshold: float = Field(ge=0.0, le=1.0)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)

    @field_validator("corpus_name")
    @classmethod
    def validate_corpus_name(cls, value: str) -> str:
        """Ensure corpus_name is safe to use as a directory name."""
        cleaned = value.strip()
        if not cleaned or any(sep in cleaned for sep in ("/", "\\", "..")):
            raise ValueError(f"Invalid corpus_name {value!r}")
        return cleaned

    @field_validator("roles")
    @classmethod
    def validate_roles(
        cls, value: dict[str, list[AccessLevel]]
    ) -> dict[str, list[AccessLevel]]:
        """Ensure at least one role is defined and every role has access levels."""
        if not value:
            raise ValueError("roles must define at least one role")
        for role_name, levels in value.items():
            if not role_name.strip():
                raise ValueError("role names must be non-empty")
            if not levels:
                raise ValueError(f"role {role_name!r} must grant at least one access level")
        return value

    @model_validator(mode="after")
    def validate_chunking(self) -> CorpusConfig:
        """Ensure chunk_overlap is strictly smaller than chunk_size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than chunk_size ({self.chunk_size})"
            )
        return self

    @property
    def golden_dir(self) -> Path:
        """Directory where golden evaluation datasets live for this corpus."""
        return PROJECT_ROOT / "data" / "golden" / self.corpus_name


def load_env_config(env_path: Path | str | None = None) -> EnvConfig:
    """Load and validate environment settings from .env and os.environ."""
    resolved_path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    file_values: dict[str, str] = {}
    if resolved_path.exists():
        raw_values = dotenv_values(resolved_path)
        file_values = {k: v for k, v in raw_values.items() if v is not None}

    merged: dict[str, str] = {**file_values, **os.environ}
    return EnvConfig.model_validate(merged)


def load_corpus_config(config_path: Path | str | None = None) -> CorpusConfig:
    """Load and validate corpus.yaml into a CorpusConfig model."""
    env_override = os.getenv("CORPUS_CONFIG_PATH")
    resolved_path = (
        Path(config_path)
        if config_path is not None
        else Path(env_override)
        if env_override
        else DEFAULT_CORPUS_CONFIG_PATH
    )
    if not resolved_path.exists():
        raise FileNotFoundError(f"Corpus config file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {resolved_path}, got {type(data).__name__}")

    return CorpusConfig.model_validate(data)


@lru_cache(maxsize=1)
def get_env_config() -> EnvConfig:
    """Return cached EnvConfig instance."""
    return load_env_config()


@lru_cache(maxsize=1)
def get_corpus_config() -> CorpusConfig:
    """Return cached CorpusConfig instance."""
    return load_corpus_config()


def clear_config_cache() -> None:
    """Clear cached environment and corpus configurations."""
    get_env_config.cache_clear()
    get_corpus_config.cache_clear()
