"""Fetch a deterministic 72-page subset of the public GitLab Handbook.

Downloads raw Markdown pages verbatim from the official GitLab Handbook
repository at a pinned commit SHA into data/raw/unstructured/<folder>/ and
writes data/raw/MANIFEST.md with source provenance and licensing metadata.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_URL: str = "https://gitlab.com/gitlab-com/content-sites/handbook"
COMMIT_SHA: str = "006decee1a7641bd0dbd8e81aa6f261cd03930e0"
LICENSE_NAME: str = "MIT License"
LICENSE_URL: str = f"{REPO_URL}/-/raw/{COMMIT_SHA}/LICENSE"

MIN_BODY_WORDS: int = 300
REQUEST_DELAY_SECONDS: float = 0.15

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
UNSTRUCTURED_DIR: Path = RAW_DIR / "unstructured"
MANIFEST_PATH: Path = RAW_DIR / "MANIFEST.md"

# Fixed, sorted selection (18 pages per folder = 72 pages total, strictly 60-80).
# Excludes _index.md link-list stubs; favors rules, numbers, procedures, and tables.
SELECTED_PAGES: dict[str, tuple[str, ...]] = {
    "people-group": tuple(
        sorted(
            [
                "content/handbook/people-group/360-feedback.md",
                "content/handbook/people-group/acceptable-use-policy.md",
                "content/handbook/people-group/anti-harassment.md",
                "content/handbook/people-group/competencies.md",
                "content/handbook/people-group/contracts-probation-periods.md",
                "content/handbook/people-group/directly-responsible-individuals.md",
                "content/handbook/people-group/guidance-on-feedback.md",
                "content/handbook/people-group/incident-response.md",
                "content/handbook/people-group/offboarding/faq.md",
                "content/handbook/people-group/offboarding/offboarding_standards.md",
                "content/handbook/people-group/promotions-transfers.md",
                "content/handbook/people-group/relocation.md",
                "content/handbook/people-group/time-off-and-absence/leave-types.md",
                "content/handbook/people-group/time-off-and-absence/time-away-philosophy.md",
                "content/handbook/people-group/time-off-and-absence/time-off-types.md",
                "content/handbook/people-group/visas.md",
                "content/handbook/people-policies/inc-usa.md",
                "content/handbook/total-rewards/benefits/general-and-entity-benefits/financial-wellness.md",
            ]
        )
    ),
    "security": tuple(
        sorted(
            [
                "content/handbook/security/best-practices/google-cloud-security-best-practices.md",
                "content/handbook/security/best-practices/supply-chain-security-for-dependencies.md",
                "content/handbook/security/controlled-document-procedure.md",
                "content/handbook/security/external-secret-storage.md",
                "content/handbook/security/policies_and_standards/cryptographic-standard.md",
                "content/handbook/security/policies_and_standards/data-classification-standard.md",
                "content/handbook/security/policies_and_standards/gitlab_projects_baseline_requirements.md",
                "content/handbook/security/policies_and_standards/password-standard.md",
                "content/handbook/security/policies_and_standards/physical-security-standard-for-company-assets.md",
                "content/handbook/security/policies_and_standards/records-retention-deletion.md",
                "content/handbook/security/policies_and_standards/security-logging-standard.md",
                "content/handbook/security/policies_and_standards/software-development-lifecycle-standard.md",
                "content/handbook/security/policies_and_standards/token-management-standard.md",
                "content/handbook/security/security-and-technology-policies/change-management-policy.md",
                "content/handbook/security/security-operations/secops-oncall.md",
                "content/handbook/security/security-operations/sirt/engaging-security-on-call.md",
                "content/handbook/security/security-operations/sirt/sec-incident-response.md",
                "content/handbook/security/security-operations/sirt/severity-matrix.md",
            ]
        )
    ),
    "engineering": tuple(
        sorted(
            [
                "content/handbook/engineering/deployments-and-releases/deployments/index.md",
                "content/handbook/engineering/error-budgets/custom-targets.md",
                "content/handbook/engineering/releases/backports.md",
                "content/handbook/engineering/releases/internal-releases/index.md",
                "content/handbook/engineering/releases/monthly-releases/index.md",
                "content/handbook/engineering/releases/patch-releases/index.md",
                "content/handbook/engineering/releases/stable_branches.md",
                "content/handbook/engineering/testing/deployment_paths.md",
                "content/handbook/engineering/testing/oncall-rotation.md",
                "content/handbook/engineering/testing/operational-verification.md",
                "content/handbook/engineering/testing/performance-contracts.md",
                "content/handbook/engineering/testing/pipeline-triage.md",
                "content/handbook/engineering/testing/quarantine-process.md",
                "content/handbook/engineering/workflow/ai-assisted-development.md",
                "content/handbook/engineering/workflow/automation.md",
                "content/handbook/engineering/workflow/code-review.md",
                "content/handbook/engineering/workflow/developer-onboarding.md",
                "content/handbook/engineering/workflow/development-processes/follow-the-sun-coverage.md",
            ]
        )
    ),
    "onboarding": tuple(
        sorted(
            [
                "content/handbook/communication/ask-me-anything.md",
                "content/handbook/communication/chat.md",
                "content/handbook/communication/confidentiality-levels.md",
                "content/handbook/communication/deep-dives.md",
                "content/handbook/communication/power-of-the-pause.md",
                "content/handbook/communication/sync-vs-async-culture.md",
                "content/handbook/people-group/general-onboarding/mr-buddies.md",
                "content/handbook/people-group/general-onboarding/onboarding-buddies.md",
                "content/handbook/people-group/general-onboarding/tanewki-tips.md",
                "content/handbook/people-group/orientation-identity.md",
                "content/handbook/tools-and-tips/ai/claude.md",
                "content/handbook/tools-and-tips/ai/gitlab-duo.md",
                "content/handbook/tools-and-tips/linux.md",
                "content/handbook/tools-and-tips/mac.md",
                "content/handbook/tools-and-tips/onepassword-cli.md",
                "content/handbook/tools-and-tips/other-apps.md",
                "content/handbook/tools-and-tips/personal-vpn.md",
                "content/handbook/tools-and-tips/slack.md",
            ]
        )
    ),
}

FOLDER_ACCESS_NOTES: dict[str, str] = {
    "people-group": "confidential (simulated)",
    "security": "confidential (simulated)",
    "engineering": "internal (simulated)",
    "onboarding": "public (simulated)",
}


def strip_frontmatter(text: str) -> str:
    """Return markdown body with leading YAML front matter removed."""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            return parts[2]
    return text


def count_body_words(text: str) -> int:
    """Count word tokens in markdown body after removing front matter."""
    body = strip_frontmatter(text)
    return len(re.findall(r"\b\w+\b", body))


def local_filename_for(repo_path: str) -> str:
    """Derive a collision-free filename from a repo path under content/handbook/."""
    prefix = "content/handbook/"
    rel = repo_path[len(prefix) :] if repo_path.startswith(prefix) else repo_path
    parts = rel.split("/")
    if len(parts) > 1 and parts[0] in ("people-group", "security", "engineering"):
        parts = parts[1:]
    return "__".join(parts)


def download_raw_bytes(url: str) -> bytes:
    """Download raw file bytes from GitLab with clear error reporting."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "EnterpriseGenAIAssistant-FixtureFetcher/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(f"Unexpected HTTP {status} downloading {url}")
            return response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Failed to download {url}: HTTP {exc.code} {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error downloading {url}: {exc.reason}") from exc


def fetch_all(delay_seconds: float = REQUEST_DELAY_SECONDS) -> list[dict[str, str | int]]:
    """Fetch all selected handbook pages verbatim and return manifest records."""
    records: list[dict[str, str | int]] = []
    for folder in sorted(SELECTED_PAGES):
        target_dir = UNSTRUCTURED_DIR / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        for existing_md in target_dir.glob("*.md"):
            existing_md.unlink()

        for repo_path in SELECTED_PAGES[folder]:
            if repo_path.endswith("/_index.md") or repo_path == "_index.md":
                raise ValueError(f"Refusing _index.md stub page: {repo_path}")

            raw_url = f"{REPO_URL}/-/raw/{COMMIT_SHA}/{repo_path}"
            raw_bytes = download_raw_bytes(raw_url)
            decoded = raw_bytes.decode("utf-8", errors="replace")
            word_count = count_body_words(decoded)
            if word_count < MIN_BODY_WORDS:
                raise ValueError(
                    f"Page {repo_path} has only {word_count} body words "
                    f"(minimum required: {MIN_BODY_WORDS})"
                )

            filename = local_filename_for(repo_path)
            out_path = target_dir / filename
            # Write exact upstream bytes without altering file contents.
            out_path.write_bytes(raw_bytes)

            records.append(
                {
                    "folder": folder,
                    "local_path": f"data/raw/unstructured/{folder}/{filename}",
                    "repo_path": repo_path,
                    "raw_url": raw_url,
                    "blob_url": f"{REPO_URL}/-/blob/{COMMIT_SHA}/{repo_path}",
                    "words": word_count,
                }
            )
            time.sleep(delay_seconds)

    return records


def write_manifest(records: list[dict[str, str | int]], downloaded_at: str) -> None:
    """Write data/raw/MANIFEST.md with provenance, license, and simulated-tier notes."""
    folder_counts: dict[str, int] = {}
    for rec in records:
        folder = str(rec["folder"])
        folder_counts[folder] = folder_counts.get(folder, 0) + 1

    lines: list[str] = [
        "# Raw Corpus Manifest",
        "",
        "## Unstructured Corpus Provenance (GitLab Handbook Subset)",
        f"- **Repository:** {REPO_URL}",
        f"- **Pinned Commit:** `{COMMIT_SHA}`",
        f"- **License:** {LICENSE_NAME} ({LICENSE_URL})",
        f"- **Download Date (UTC):** {downloaded_at}",
        f"- **Total Pages:** {len(records)}",
        "- **Access-Level Simulation Notice:** The `confidential`, `internal`, and `public` access levels configured in `corpus.yaml` are a **simulated access tier assigned by folder** for this enterprise RAG fixture (`people-group` and `security` -> `confidential`, `engineering` -> `internal`, `onboarding` -> `public`). GitLab does not define these access tiers on its public handbook.",
        "",
        "### Folder Counts",
        "",
        "| Folder | Simulated Access Tier | Page Count |",
        "| --- | --- | ---: |",
    ]
    for folder in sorted(SELECTED_PAGES):
        lines.append(
            f"| `{folder}` | `{FOLDER_ACCESS_NOTES[folder]}` | {folder_counts.get(folder, 0)} |"
        )

    lines.extend(
        [
            "",
            "## Synthetic Structured Data Notice",
            "- **Location:** `data/raw/structured/` (`leave_entitlements.csv`, `benefits.csv`, `it_tickets.csv`, `company.db`)",
            "- **Status:** **100% synthetic data** generated deterministically by `scripts/make_structured.py` using fixed random seed `42`. These tables do not represent real employee, benefit, or IT ticket data.",
            "",
            "## Downloaded Pages",
            "",
            "| Folder | Local Path | Body Words | Source URL |",
            "| --- | --- | ---: | --- |",
        ]
    )

    for rec in records:
        lines.append(
            f"| `{rec['folder']}` | `{rec['local_path']}` | {rec['words']} | {rec['raw_url']} |"
        )

    lines.append("")
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Download the curated handbook subset and write data/raw/MANIFEST.md."""
    downloaded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records = fetch_all()
    write_manifest(records, downloaded_at)
    print(f"Fetched {len(records)} pages and wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
