"""Verification tests for Step 1 fixture corpus and synthetic structured data."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path

from src.config import load_corpus_config

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
UNSTRUCTURED_DIR: Path = RAW_DIR / "unstructured"
STRUCTURED_DIR: Path = RAW_DIR / "structured"
MANIFEST_PATH: Path = RAW_DIR / "MANIFEST.md"
DB_PATH: Path = STRUCTURED_DIR / "company.db"

EXPECTED_FOLDERS: tuple[str, ...] = (
    "people-group",
    "security",
    "engineering",
    "onboarding",
)


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            return parts[2]
    return text


def test_unstructured_folders_and_file_counts() -> None:
    assert UNSTRUCTURED_DIR.is_dir()
    total_files = 0
    for folder in EXPECTED_FOLDERS:
        folder_path = UNSTRUCTURED_DIR / folder
        assert folder_path.is_dir(), f"Missing folder: {folder_path}"
        md_files = sorted(folder_path.glob("*.md"))
        assert len(md_files) > 0, f"Folder {folder} has no markdown files"
        for md_file in md_files:
            assert not md_file.name.startswith("_index"), f"Unexpected _index file: {md_file}"
            content = md_file.read_text(encoding="utf-8")
            assert content.strip(), f"Empty file: {md_file}"
            words = re.findall(r"\b\w+\b", _strip_frontmatter(content))
            assert len(words) >= 300, f"{md_file} has only {len(words)} body words"
        total_files += len(md_files)

    assert 60 <= total_files <= 80, f"Expected 60-80 handbook files, got {total_files}"


def test_manifest_exists_with_provenance_and_notices() -> None:
    assert MANIFEST_PATH.is_file()
    manifest = MANIFEST_PATH.read_text(encoding="utf-8")
    assert "https://gitlab.com/gitlab-com/content-sites/handbook" in manifest
    assert "MIT License" in manifest
    assert "simulated access tier" in manifest.lower()
    assert "synthetic" in manifest.lower()

    for folder in EXPECTED_FOLDERS:
        for md_file in sorted((UNSTRUCTURED_DIR / folder).glob("*.md")):
            rel = md_file.relative_to(PROJECT_ROOT).as_posix()
            assert rel in manifest, f"Missing manifest entry for {rel}"


def test_structured_csvs_and_sqlite_match() -> None:
    assert STRUCTURED_DIR.is_dir()
    assert DB_PATH.is_file()

    expected_columns: dict[str, tuple[str, ...]] = {
        "leave_entitlements": (
            "grade",
            "annual_leave_days",
            "sick_leave_days",
            "parental_leave_weeks",
        ),
        "benefits": (
            "benefit_id",
            "benefit_name",
            "category",
            "min_grade",
            "annual_allowance_usd",
            "eligibility_notes",
        ),
        "it_tickets": (
            "id",
            "category",
            "priority",
            "status",
            "opened_date",
            "resolution_hours",
        ),
    }

    with sqlite3.connect(DB_PATH) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert set(expected_columns).issubset(tables)

        for table_name, cols in expected_columns.items():
            csv_path = STRUCTURED_DIR / f"{table_name}.csv"
            assert csv_path.is_file()
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                assert tuple(reader.fieldnames or ()) == cols
                csv_rows = [
                    tuple(row[col] for col in cols) for row in reader
                ]

            db_cursor = conn.execute(f"SELECT {', '.join(cols)} FROM {table_name}")
            db_cols = tuple(desc[0] for desc in db_cursor.description)
            assert db_cols == cols
            db_rows = [
                tuple("" if val is None else str(val) for val in row)
                for row in db_cursor.fetchall()
            ]
            assert db_rows == csv_rows

        leave_grades = [
            row[0]
            for row in conn.execute(
                "SELECT grade FROM leave_entitlements ORDER BY grade"
            ).fetchall()
        ]
        assert leave_grades == [1, 2, 3, 4, 5, 6]

        ticket_count = conn.execute("SELECT COUNT(*) FROM it_tickets").fetchone()[0]
        assert ticket_count == 200


def test_fixture_corpus_yaml_validates() -> None:
    cfg = load_corpus_config()
    assert cfg.corpus_name == "gitlab_handbook"
    assert cfg.folder_to_access_level == {
        "data/raw/unstructured/people-group": "confidential",
        "data/raw/unstructured/security": "confidential",
        "data/raw/unstructured/engineering": "internal",
        "data/raw/unstructured/onboarding": "public",
    }
    assert cfg.roles["employee"] == ["public", "internal"]
    assert cfg.roles["manager"] == ["public", "internal"]
    assert cfg.roles["hr_admin"] == ["public", "internal", "confidential"]
    assert any(src.path == "data/raw/structured/company.db" for src in cfg.structured_sources)
