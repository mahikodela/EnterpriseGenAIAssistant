"""Shared pytest fixtures preventing tests from writing to real data/processed/traces.db."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_traces_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect TRACES_DB_PATH into each test's temporary directory."""
    monkeypatch.setenv("TRACES_DB_PATH", str(tmp_path / "pytest_traces.db"))
