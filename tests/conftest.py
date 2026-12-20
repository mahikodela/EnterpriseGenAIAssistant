"""Shared pytest fixtures preventing tests from writing to real data/processed/traces.db."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_traces_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect TRACES_DB_PATH, isolate provider/backup defaults from .env, and reset cooldowns."""
    from src.config import clear_config_cache
    from src.generation.llm import reset_model_cooldowns

    reset_model_cooldowns()
    monkeypatch.setenv("TRACES_DB_PATH", str(tmp_path / "pytest_traces.db"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("BACKUP_LLM_ENABLED", "false")
    clear_config_cache()
