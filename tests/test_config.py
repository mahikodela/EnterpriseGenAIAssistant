"""Unit tests for src/config.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.config import (
    CorpusConfig,
    clear_config_cache,
    get_corpus_config,
    load_corpus_config,
    load_env_config,
)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_config_cache()


def test_load_repo_corpus_config() -> None:
    config = load_corpus_config()
    assert isinstance(config, CorpusConfig)
    assert config.corpus_name
    assert config.chunk_overlap < config.chunk_size
    assert (
        config.golden_dir
        == Path(__file__).resolve().parent.parent / "data" / "golden" / config.corpus_name
    )


def test_load_custom_corpus_config_and_golden_dir(tmp_path: Path) -> None:
    yaml_path = tmp_path / "corpus.yaml"
    payload = {
        "corpus_name": "acme_docs",
        "raw_paths": {"unstructured": ["raw/u"], "structured": ["raw/s"]},
        "folder_to_access_level": {"raw/u": "public"},
        "roles": {"reader": ["public"], "editor": ["public", "internal"]},
        "structured_sources": [
            {"name": "db", "type": "sqlite", "path": "raw/s/db.sqlite", "access_level": "internal"}
        ],
        "refusal_score_threshold": 0.4,
        "chunk_size": 256,
        "chunk_overlap": 32,
    }
    yaml_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    config = load_corpus_config(yaml_path)
    assert config.corpus_name == "acme_docs"
    assert config.roles["editor"] == ["public", "internal"]
    assert config.golden_dir.name == "acme_docs"


def test_corpus_config_rejects_invalid_overlap(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad_corpus.yaml"
    payload = {
        "corpus_name": "bad",
        "raw_paths": {"unstructured": [], "structured": []},
        "folder_to_access_level": {},
        "roles": {"reader": ["public"]},
        "structured_sources": [],
        "refusal_score_threshold": 0.5,
        "chunk_size": 100,
        "chunk_overlap": 100,
    }
    yaml_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_corpus_config(yaml_path)


def test_corpus_config_rejects_invalid_access_level(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad_access.yaml"
    payload = {
        "corpus_name": "bad",
        "raw_paths": {"unstructured": [], "structured": []},
        "folder_to_access_level": {"folder": "top_secret"},
        "roles": {"reader": ["public"]},
        "structured_sources": [],
        "refusal_score_threshold": 0.5,
        "chunk_size": 100,
        "chunk_overlap": 10,
    }
    yaml_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_corpus_config(yaml_path)


def test_corpus_config_rejects_empty_roles(tmp_path: Path) -> None:
    yaml_path = tmp_path / "empty_roles.yaml"
    payload = {
        "corpus_name": "bad",
        "raw_paths": {"unstructured": [], "structured": []},
        "folder_to_access_level": {},
        "roles": {},
        "structured_sources": [],
        "refusal_score_threshold": 0.5,
        "chunk_size": 100,
        "chunk_overlap": 10,
    }
    yaml_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_corpus_config(yaml_path)


def test_load_env_config_from_file_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "GEMINI_API_KEY",
        "GEN_MODEL",
        "JUDGE_MODEL",
        "EMBED_MODEL",
        "RERANK_MODEL",
        "AUTH_SECRET",
        "PROMPT_CANARY",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=test-key",
                "GEN_MODEL=test-gen",
                "JUDGE_MODEL=test-judge",
                "EMBED_MODEL=test-embed",
                "RERANK_MODEL=test-rerank",
                "AUTH_SECRET=test-only-auth-secret-32-bytes-minimum",
                "PROMPT_CANARY=test-canary-secret-1234",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_env_config(env_file)
    assert cfg.GEMINI_API_KEY == "test-key"
    assert cfg.GEN_MODEL == "test-gen"

    monkeypatch.setenv("GEN_MODEL", "override-gen")
    cfg_overridden = load_env_config(env_file)
    assert cfg_overridden.GEN_MODEL == "override-gen"


def test_load_env_config_requires_non_empty_values_and_auth_secret_len(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "GEMINI_API_KEY",
        "GEN_MODEL",
        "JUDGE_MODEL",
        "EMBED_MODEL",
        "RERANK_MODEL",
        "AUTH_SECRET",
        "PROMPT_CANARY",
    ):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=   \nGEN_MODEL=test-gen\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_env_config(env_file)

    short_secret_env = tmp_path / ".short.env"
    short_secret_env.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=test-key",
                "GEN_MODEL=test-gen",
                "JUDGE_MODEL=test-judge",
                "EMBED_MODEL=test-embed",
                "RERANK_MODEL=test-rerank",
                "AUTH_SECRET=too-short",
                "PROMPT_CANARY=test-canary-secret-1234",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_env_config(short_secret_env)


def test_get_corpus_config_respects_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_path = tmp_path / "custom.yaml"
    payload = {
        "corpus_name": "override_corpus",
        "raw_paths": {"unstructured": [], "structured": []},
        "folder_to_access_level": {},
        "roles": {"auditor": ["public"]},
        "structured_sources": [],
        "refusal_score_threshold": 0.2,
        "chunk_size": 200,
        "chunk_overlap": 20,
    }
    yaml_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    monkeypatch.setenv("CORPUS_CONFIG_PATH", str(yaml_path))

    cfg = get_corpus_config()
    assert cfg.corpus_name == "override_corpus"
    assert "auditor" in cfg.roles
