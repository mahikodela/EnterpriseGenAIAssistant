"""Deterministically refresh the README.md section between RESULTS markers without LLM calls."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_START = "<!-- RESULTS:START -->"
RESULTS_END = "<!-- RESULTS:END -->"

_PYTEST_SUMMARY_RE = re.compile(
    r"(\d+\s+(?:passed|failed|skipped|error|errors|xfailed|xpassed).*)"
)
_PASSED_COUNT_RE = re.compile(r"(\d+)\s+passed")


def count_golden_items(golden_path: Path) -> tuple[int, int] | None:
    """Return (total_items, items_with_expected_sources) or None if missing."""
    if not golden_path.is_file():
        return None
    total = 0
    with_expected = 0
    for line in golden_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        total += 1
        if row.get("expected_sources"):
            with_expected += 1
    return total, with_expected


def parse_pytest_passed_summary(output_text: str) -> str:
    """Extract stable pass/fail summary counts (omitting fluctuating timing for idempotency)."""
    lines = [ln.strip() for ln in output_text.splitlines() if ln.strip()]
    for line in reversed(lines):
        if "passed" in line or "failed" in line or "error" in line:
            cleaned = line.strip("= ").strip()
            # Drop trailing " in X.XXs" so consecutive runs stay byte-identical
            cleaned = re.sub(r"\s+in\s+\d+(?:\.\d+)?s$", "", cleaned)
            return cleaned
    return "not measured"


def run_pytest_isolated(*, python_exe: str = sys.executable, root: Path = PROJECT_ROOT) -> str:
    """Run pytest quietly with TRACES_DB_PATH isolated under a temporary directory."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        env = dict(os.environ)
        env["TRACES_DB_PATH"] = str(Path(tmp_dir) / "readme_refresh_traces.db")
        proc = subprocess.run(
            [python_exe, "-m", "pytest", "-q"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"pytest failed with code {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
            )
        return parse_pytest_passed_summary(proc.stdout + "\n" + proc.stderr)


def build_results_markdown(
    *,
    ablation_path: Path,
    redteam_path: Path,
    golden_path: Path,
    pytest_summary: str,
) -> str:
    """Build deterministic Markdown content for the <!-- RESULTS:START --> block."""
    parts: list[str] = []

    golden_counts = count_golden_items(golden_path)
    if golden_counts is None:
        parts.append("- **Golden Benchmark:** not measured (golden.jsonl not found)")
    else:
        total_q, expected_q = golden_counts
        parts.append(
            f"- **Golden Benchmark:** {total_q} questions total "
            f"({expected_q} with `expected_sources` for retrieval metrics); "
            "the golden set is currently being expanded."
        )

    parts.append(f"- **Automated Test Suite (`pytest`):** {pytest_summary or 'not measured'}")
    parts.append("")
    parts.append("### Retrieval Ablation")
    parts.append("")
    if ablation_path.is_file() and ablation_path.read_text(encoding="utf-8").strip():
        ablation_text = ablation_path.read_text(encoding="utf-8").strip()
        # Drop top-level '# ...' title if present so heading hierarchy fits README.md cleanly
        ablation_lines = ablation_text.splitlines()
        if ablation_lines and ablation_lines[0].startswith("# "):
            ablation_lines = ablation_lines[1:]
        parts.append("\n".join(ablation_lines).strip())
    else:
        parts.append("not measured")

    parts.append("")
    parts.append("### Red-Team Evaluation")
    parts.append("")
    if redteam_path.is_file() and redteam_path.read_text(encoding="utf-8").strip():
        redteam_text = redteam_path.read_text(encoding="utf-8").strip()
        rt_lines = redteam_text.splitlines()
        if rt_lines and rt_lines[0].startswith("# "):
            rt_lines = rt_lines[1:]
        parts.append("\n".join(rt_lines).strip())
    else:
        parts.append("not measured")

    return "\n".join(parts).strip()


def update_readme_between_markers(readme_text: str, new_body: str) -> str:
    """Replace only the text between RESULTS:START and RESULTS:END markers."""
    start_idx = readme_text.find(RESULTS_START)
    end_idx = readme_text.find(RESULTS_END)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"README must contain ordered {RESULTS_START} and {RESULTS_END} markers."
        )
    before = readme_text[: start_idx + len(RESULTS_START)]
    after = readme_text[end_idx:]
    return f"{before}\n{new_body.strip()}\n{after}"


def refresh_readme(
    *,
    readme_path: Path = PROJECT_ROOT / "README.md",
    ablation_path: Path = PROJECT_ROOT / "docs" / "ablation.md",
    redteam_path: Path = PROJECT_ROOT / "docs" / "redteam_results.md",
    golden_path: Path | None = None,
    pytest_summary: str | None = None,
) -> str:
    """Read result artifacts, run pytest if needed, and rewrite only the README results block."""
    if golden_path is None:
        from src.config import load_corpus_config

        golden_path = load_corpus_config().golden_dir / "golden.jsonl"

    resolved_pytest = (
        pytest_summary if pytest_summary is not None else run_pytest_isolated()
    )
    new_body = build_results_markdown(
        ablation_path=ablation_path,
        redteam_path=redteam_path,
        golden_path=golden_path,
        pytest_summary=resolved_pytest,
    )
    current = readme_path.read_text(encoding="utf-8")
    updated = update_readme_between_markers(current, new_body)
    readme_path.write_text(updated, encoding="utf-8")
    return updated


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refresh the <!-- RESULTS:START --> section of README.md cleanly."
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=PROJECT_ROOT / "README.md",
        help="Path to README.md",
    )
    parser.add_argument(
        "--ablation",
        type=Path,
        default=PROJECT_ROOT / "docs" / "ablation.md",
        help="Path to docs/ablation.md",
    )
    parser.add_argument(
        "--redteam",
        type=Path,
        default=PROJECT_ROOT / "docs" / "redteam_results.md",
        help="Path to docs/redteam_results.md",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    refresh_readme(
        readme_path=args.readme,
        ablation_path=args.ablation,
        redteam_path=args.redteam,
    )
    print(f"Updated results block in {args.readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
