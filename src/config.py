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

    LLM_PROVIDER: Literal["gemini", "openai_compatible"] = "gemini"
    GEMINI_API_KEY: str = ""
    GEN_MODEL: str = ""
    GEN_FALLBACK_MODELS: str = ""
    GEN_MODEL_FALLBACKS: str = ""
    GEN_THINKING_LEVEL: str = "low"
    GEN_MAX_OUTPUT_TOKENS: int = Field(default=2048, gt=0)
    LLM_MAX_RETRY_SECONDS: float = Field(default=45.0, gt=0)
    LLM_MODEL_COOLDOWN_SECONDS: float = Field(default=600.0, ge=0.0)
    BACKUP_LLM_ENABLED: bool = False
    BACKUP_LLM_BASE_URL: str = ""
    BACKUP_LLM_API_KEY: str = ""
    BACKUP_LLM_MODEL: str = ""
    BACKUP_LLM_REASONING_EFFORT: str = ""
    JUDGE_MODEL: str = ""
    EMBED_MODEL: str = Field(min_length=1)
    RERANK_MODEL: str = Field(min_length=1)
    EMBED_QUERY_INSTRUCTION: str = ""
    CHROMA_DIR: str = Field(default="chroma_db", min_length=1)
    AUTH_SECRET: str = Field(min_length=32)
    AUTH_DB_PATH: str = Field(default="data/processed/auth.db", min_length=1)
    TRACES_DB_PATH: str = Field(default="data/processed/traces.db", min_length=1)
    PROMPT_CANARY: str = Field(min_length=8)
    UI_ORIGIN: str = Field(default="http://localhost:8501", min_length=1)

    @field_validator("CHROMA_DIR", mode="before")
    @classmethod
    def default_chroma_dir_if_blank(cls, value: Any) -> Any:
        """Fallback to default chroma_db if CHROMA_DIR is unset or blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "chroma_db"
        return value

    @field_validator("AUTH_DB_PATH", mode="before")
    @classmethod
    def default_auth_db_path_if_blank(cls, value: Any) -> Any:
        """Fallback to default data/processed/auth.db if AUTH_DB_PATH is blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "data/processed/auth.db"
        return value

    @field_validator("TRACES_DB_PATH", mode="before")
    @classmethod
    def default_traces_db_path_if_blank(cls, value: Any) -> Any:
        """Fallback to default data/processed/traces.db if TRACES_DB_PATH is blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "data/processed/traces.db"
        return value

    @field_validator("GEN_THINKING_LEVEL", mode="before")
    @classmethod
    def validate_thinking_level(cls, value: Any) -> str:
        """Normalize GEN_THINKING_LEVEL to a valid Gemini thinking level or 'none'."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "low"
        cleaned = str(value).strip().lower()
        allowed = {"minimal", "low", "medium", "high", "xhigh", "none", "off"}
        if cleaned not in allowed:
            raise ValueError(
                f"Invalid GEN_THINKING_LEVEL {value!r}. Expected one of: {sorted(allowed)}"
            )
        return cleaned

    @field_validator("GEN_MAX_OUTPUT_TOKENS", mode="before")
    @classmethod
    def default_max_output_tokens_if_blank(cls, value: Any) -> Any:
        """Fallback to 2048 if GEN_MAX_OUTPUT_TOKENS is unset or blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return 2048
        return value

    @field_validator("LLM_MAX_RETRY_SECONDS", mode="before")
    @classmethod
    def default_max_retry_seconds_if_blank(cls, value: Any) -> Any:
        """Fallback to 45.0 if LLM_MAX_RETRY_SECONDS is unset or blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return 45.0
        return value

    @field_validator("LLM_MODEL_COOLDOWN_SECONDS", mode="before")
    @classmethod
    def default_model_cooldown_seconds_if_blank(cls, value: Any) -> Any:
        """Fallback to 600.0 if LLM_MODEL_COOLDOWN_SECONDS is unset or blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return 600.0
        return value

    @field_validator("LLM_PROVIDER", mode="before")
    @classmethod
    def validate_llm_provider(cls, value: Any) -> str:
        """Normalize LLM_PROVIDER, defaulting blank to 'gemini'."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "gemini"
        cleaned = str(value).strip().lower()
        if cleaned not in {"gemini", "openai_compatible"}:
            raise ValueError(
                f"Invalid LLM_PROVIDER {value!r}. Expected 'gemini' or 'openai_compatible'."
            )
        return cleaned

    @field_validator("BACKUP_LLM_ENABLED", mode="before")
    @classmethod
    def default_backup_llm_enabled_if_blank(cls, value: Any) -> Any:
        """Fallback to False if BACKUP_LLM_ENABLED is unset or blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return False
        return value

    @field_validator("UI_ORIGIN", mode="before")
    @classmethod
    def default_ui_origin_if_blank(cls, value: Any) -> Any:
        """Fallback to default Streamlit local origin if UI_ORIGIN is blank."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "http://localhost:8501"
        return value

    @field_validator(
        "GEMINI_API_KEY",
        "GEN_MODEL",
        "GEN_FALLBACK_MODELS",
        "GEN_MODEL_FALLBACKS",
        "BACKUP_LLM_BASE_URL",
        "BACKUP_LLM_API_KEY",
        "BACKUP_LLM_MODEL",
        "BACKUP_LLM_REASONING_EFFORT",
        "JUDGE_MODEL",
        "EMBED_MODEL",
        "RERANK_MODEL",
        "CHROMA_DIR",
        "AUTH_SECRET",
        "AUTH_DB_PATH",
        "TRACES_DB_PATH",
        "PROMPT_CANARY",
        "UI_ORIGIN",
        mode="before",
    )
    @classmethod
    def strip_required_strings(cls, value: Any) -> Any:
        """Strip whitespace so blank environment values fail min_length checks."""
        if isinstance(value, str):
            return value.strip()
        return value

    @model_validator(mode="after")
    def validate_provider_requirements(self) -> EnvConfig:
        """Enforce provider-specific required env settings without exposing values."""
        if self.LLM_PROVIDER == "openai_compatible":
            missing: list[str] = []
            if not self.BACKUP_LLM_BASE_URL.strip():
                missing.append("BACKUP_LLM_BASE_URL")
            if not self.BACKUP_LLM_API_KEY.strip():
                missing.append("BACKUP_LLM_API_KEY")
            if not self.BACKUP_LLM_MODEL.strip():
                missing.append("BACKUP_LLM_MODEL")
            if missing:
                raise ValueError(
                    "LLM_PROVIDER=openai_compatible requires non-empty setting(s): "
                    + ", ".join(missing)
                )
            return self

        missing_gemini: list[str] = []
        if not self.GEMINI_API_KEY.strip():
            missing_gemini.append("GEMINI_API_KEY")
        if not self.GEN_MODEL.strip():
            missing_gemini.append("GEN_MODEL")
        if not self.JUDGE_MODEL.strip():
            missing_gemini.append("JUDGE_MODEL")
        if missing_gemini:
            raise ValueError(
                "LLM_PROVIDER=gemini requires non-empty setting(s): "
                + ", ".join(missing_gemini)
            )
        return self

    @property
    def chroma_path(self) -> Path:
        """Resolved Path for the Chroma persistent directory."""
        raw = Path(self.CHROMA_DIR)
        return raw if raw.is_absolute() else PROJECT_ROOT / raw

    @property
    def auth_db_path(self) -> Path:
        """Resolved Path for the SQLite user authentication database."""
        raw = Path(self.AUTH_DB_PATH)
        return raw if raw.is_absolute() else PROJECT_ROOT / raw

    @property
    def traces_db_path(self) -> Path:
        """Resolved Path for the SQLite trace & feedback database."""
        raw = Path(self.TRACES_DB_PATH)
        return raw if raw.is_absolute() else PROJECT_ROOT / raw

    @property
    def gen_model_fallbacks(self) -> list[str]:
        """Optional ordered fallback generation models from GEN_FALLBACK_MODELS (or GEN_MODEL_FALLBACKS)."""
        if self.LLM_PROVIDER == "openai_compatible":
            return []
        raw_combined = ",".join(
            part for part in (self.GEN_FALLBACK_MODELS, self.GEN_MODEL_FALLBACKS) if part.strip()
        )
        seen: set[str] = {self.GEN_MODEL} if self.GEN_MODEL else set()
        fallbacks: list[str] = []
        for raw_item in raw_combined.split(","):
            candidate = raw_item.strip()
            if candidate and candidate not in seen:
                seen.add(candidate)
                fallbacks.append(candidate)
        return fallbacks

    def backup_llm_status(self) -> tuple[bool, bool, list[str]]:
        """Return (enabled, configured_valid, missing_fields) for the optional backup LLM."""
        if not self.BACKUP_LLM_ENABLED:
            return (False, False, [])
        missing: list[str] = []
        if not self.BACKUP_LLM_BASE_URL.strip():
            missing.append("BACKUP_LLM_BASE_URL")
        if not self.BACKUP_LLM_API_KEY.strip():
            missing.append("BACKUP_LLM_API_KEY")
        if not self.BACKUP_LLM_MODEL.strip():
            missing.append("BACKUP_LLM_MODEL")
        return (True, len(missing) == 0, missing)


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


class DemoUserConfig(BaseModel):
    """Demo account definition loaded from corpus.yaml."""

    username: str = Field(min_length=1)
    password: str = Field(min_length=1)
    role: str = Field(min_length=1)


_ACCESS_LEVEL_RANK: dict[AccessLevel, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
}


class CorpusConfig(BaseModel):
    """Validated corpus configuration loaded from corpus.yaml."""

    corpus_name: str = Field(min_length=1)
    raw_paths: RawPathsConfig
    folder_to_access_level: dict[str, AccessLevel]
    roles: dict[str, list[AccessLevel]]
    demo_users: list[DemoUserConfig] = Field(default_factory=list)
    structured_sources: list[StructuredSourceConfig] = Field(default_factory=list)
    structured_access_level: AccessLevel = "internal"
    table_descriptions: dict[str, str] = Field(default_factory=dict)
    summary_row_threshold: int = Field(default=50, ge=1)
    refusal_score_threshold: float = Field(ge=0.0, le=1.0)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    hybrid_candidate_k: int = Field(default=30, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank_candidates: int = Field(default=20, gt=0)
    rerank_top_k: int = Field(default=5, gt=0)
    guardrails_enabled: bool = True
    dashboard_roles: list[str] = Field(default_factory=list)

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
        """Ensure chunk_overlap < chunk_size and demo_users reference valid roles."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than chunk_size ({self.chunk_size})"
            )
        seen_users: set[str] = set()
        for demo_user in self.demo_users:
            if demo_user.username in seen_users:
                raise ValueError(f"Duplicate demo user username {demo_user.username!r}")
            seen_users.add(demo_user.username)
            if demo_user.role not in self.roles:
                allowed = ", ".join(sorted(self.roles))
                raise ValueError(
                    f"Demo user {demo_user.username!r} references unknown role "
                    f"{demo_user.role!r}. Expected one of: {allowed}"
                )
        for dash_role in self.dashboard_roles:
            if dash_role not in self.roles:
                allowed = ", ".join(sorted(self.roles))
                raise ValueError(
                    f"dashboard_roles references unknown role {dash_role!r}. Expected one of: {allowed}"
                )
        return self

    def lowest_privilege_role(self) -> str:
        """Return the role with the smallest set of allowed access levels (tie-break by role name)."""
        ranked = [
            (
                len(set(levels)),
                max(_ACCESS_LEVEL_RANK[lvl] for lvl in levels),
                role_name,
            )
            for role_name, levels in self.roles.items()
        ]
        ranked.sort()
        return ranked[0][2]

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
