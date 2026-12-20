"""Tests for scripts/update_readme_results.py marker replacement and idempotency."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.update_readme_results import (
    RESULTS_END,
    RESULTS_START,
    parse_pytest_passed_summary,
    refresh_readme,
)


def test_parse_pytest_passed_summary_strips_variable_timing() -> None:
    out1 = "....\n84 passed in 26.15s\n"
    out2 = "....\n84 passed in 31.02s\n"
    assert parse_pytest_passed_summary(out1) == "84 passed"
    assert parse_pytest_passed_summary(out2) == "84 passed"


def test_refresh_readme_replaces_only_markers_and_is_idempotent(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Title\n\nPrefix text.\n\n"
        f"{RESULTS_START}\nold stale content\n{RESULTS_END}\n\nSuffix text.\n",
        encoding="utf-8",
    )
    ablation = tmp_path / "ablation.md"
    ablation.write_text("# Retrieval & Pipeline Ablation\n\n| Config | Hit@5 |\n| --- | ---: |\n| dense_only | 1.000 |\n", encoding="utf-8")
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id":"1","expected_sources":["a.md"]}\n{"id":"2","expected_sources":[]}\n', encoding="utf-8")
    missing_redteam = tmp_path / "redteam_results.md"

    first = refresh_readme(
        readme_path=readme,
        ablation_path=ablation,
        redteam_path=missing_redteam,
        golden_path=golden,
        pytest_summary="84 passed",
    )
    second = refresh_readme(
        readme_path=readme,
        ablation_path=ablation,
        redteam_path=missing_redteam,
        golden_path=golden,
        pytest_summary="84 passed",
    )

    assert first == second
    assert "# Title\n\nPrefix text." in first
    assert "Suffix text." in first
    assert "old stale content" not in first
    assert "2 questions total (1 with `expected_sources`" in first
    assert "not measured" in first
    assert "84 passed" in first

    # Missing markers raises clear ValueError
    broken = tmp_path / "BROKEN.md"
    broken.write_text("# No markers here\n", encoding="utf-8")
    with pytest.raises(ValueError):
        refresh_readme(
            readme_path=broken,
            ablation_path=ablation,
            redteam_path=missing_redteam,
            golden_path=golden,
            pytest_summary="84 passed",
        )
