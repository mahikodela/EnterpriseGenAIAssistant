"""Unit tests for src/ingest/chunk.py."""

from __future__ import annotations

from pathlib import Path

from src.config import CorpusConfig, RawPathsConfig
from src.ingest.chunk import chunk_sections, estimate_tokens
from src.schemas import ParsedSection


def _make_config(*, chunk_size: int = 120, chunk_overlap: int = 20) -> CorpusConfig:
    return CorpusConfig(
        corpus_name="test_corpus",
        raw_paths=RawPathsConfig(
            unstructured=["data/raw/unstructured/alpha", "data/raw/unstructured/beta"],
            structured=[],
        ),
        folder_to_access_level={
            "data/raw/unstructured/alpha": "confidential",
            "beta": "public",
        },
        roles={"viewer": ["public", "confidential"]},
        structured_sources=[],
        refusal_score_threshold=0.3,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def test_chunk_bounds_heading_prefix_and_stable_ids(tmp_path: Path) -> None:
    cfg = _make_config(chunk_size=120, chunk_overlap=20)
    sentences = [
        f"Policy sentence number {i} explains concrete compliance requirements for team members."
        for i in range(1, 25)
    ]
    section = ParsedSection(
        title="Security Policy",
        heading_path=["Security Policy", "Access Control"],
        text=" ".join(sentences),
        page=None,
    )
    src = tmp_path / "data" / "raw" / "unstructured" / "alpha" / "sec.md"

    chunks_a = chunk_sections([section], source_path=src, corpus_config=cfg, root=tmp_path)
    chunks_b = chunk_sections([section], source_path=src, corpus_config=cfg, root=tmp_path)

    assert len(chunks_a) >= 2
    assert [c.id for c in chunks_a] == [c.id for c in chunks_b]

    for idx, chunk in enumerate(chunks_a):
        assert chunk.text.startswith("Security Policy > Access Control\n\n")
        assert estimate_tokens(chunk.text) <= cfg.chunk_size
        assert chunk.access_level == "confidential"
        assert chunk.doc_type == "md"
        assert chunk.content_hash
        assert chunk.metadata["title"] == "Security Policy"
        assert chunk.metadata["heading_path"] == ["Security Policy", "Access Control"]
        assert chunk.metadata["chunk_index"] == idx


def test_table_rows_are_never_split_and_short_table_is_kept(tmp_path: Path) -> None:
    cfg = _make_config(chunk_size=90, chunk_overlap=10)
    rows = "\n".join(
        [
            "| Tier | Limit | Approval |",
            "| --- | --- | --- |",
            *[f"| Tier-{i} | {i * 100} USD | Manager-{i} |" for i in range(1, 20)],
        ]
    )
    section = ParsedSection(
        title="Limits",
        heading_path=["Limits", "Expense Table"],
        text=rows,
        page=None,
    )
    src = tmp_path / "data" / "raw" / "unstructured" / "beta" / "limits.md"

    chunks = chunk_sections([section], source_path=src, corpus_config=cfg, root=tmp_path)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.access_level == "public"
        assert chunk.metadata["is_table"] is True
        for line in chunk.text.splitlines():
            if line.strip().startswith("|"):
                assert line.strip().endswith("|"), f"Split table row: {line!r}"


def test_short_non_table_sections_are_dropped_but_short_table_kept(tmp_path: Path) -> None:
    cfg = _make_config(chunk_size=120, chunk_overlap=10)
    sections = [
        ParsedSection(
            title="Doc",
            heading_path=["Doc", "Tiny Note"],
            text="Only six words in this section.",
            page=None,
        ),
        ParsedSection(
            title="Doc",
            heading_path=["Doc", "Compact Data Table"],
            text=(
                "| Grade | Annual | Sick | Parental |\n"
                "| --- | --- | --- | --- |\n"
                "| Junior | Twenty | Ten | Twelve |\n"
                "| Senior | Thirty | Fifteen | Sixteen |\n"
                "| Principal | Forty | Eighteen | Twentyfour |"
            ),
            page=None,
        ),
    ]
    src = tmp_path / "data" / "raw" / "unstructured" / "alpha" / "doc.md"

    chunks = chunk_sections([*sections], source_path=src, corpus_config=cfg, root=tmp_path)
    assert len(chunks) == 1
    assert chunks[0].section == "Compact Data Table"
    assert chunks[0].metadata["is_table"] is True


def test_low_value_link_placeholder_and_low_distinct_word_chunks_dropped(
    tmp_path: Path,
) -> None:
    cfg = _make_config(chunk_size=200, chunk_overlap=20)
    sections = [
        ParsedSection(
            title="Deployments",
            heading_path=["Deployments", "Resources"],
            text="\n".join(
                [
                    "| Description | Location |",
                    "| --- | --- |",
                    "| Deployment orchestration | Link |",
                    "| Deployment documentation | Link |",
                    "| Release related tasks issue tracker | Link |",
                    "| Delivery group issue tracker | Link |",
                    "| Release manager schedule | Link |",
                    "| Maintenance Policy | Link |",
                ]
            ),
            page=None,
        ),
        ParsedSection(
            title="Deployments",
            heading_path=["Deployments", "Repetitive Stub"],
            text=" ".join(["Follow the standard process rule."] * 6),
            page=None,
        ),
        ParsedSection(
            title="Deployments",
            heading_path=["Deployments", "Substantive Section"],
            text=(
                "Release managers coordinate monthly deployments across staging, canary, and production "
                "environments using automated verification pipelines, rollback runbooks, and incident escalation channels."
            ),
            page=None,
        ),
    ]
    src = tmp_path / "data" / "raw" / "unstructured" / "alpha" / "deployments.md"
    stats: dict[str, int] = {"dropped": 0}

    chunks = chunk_sections(
        sections, source_path=src, corpus_config=cfg, root=tmp_path, filter_stats=stats
    )
    assert stats["dropped"] == 2
    assert len(chunks) == 1
    assert chunks[0].section == "Substantive Section"


def test_mermaid_blocks_are_dropped_and_hard_token_cap_enforced(tmp_path: Path) -> None:
    cfg = _make_config(chunk_size=384, chunk_overlap=48)

    class _CharSplitTokenizer:
        def encode(self, text: str) -> list[int]:
            # Simulate dense BPE tokenization on punctuation/identifiers
            return [i for i, _ in enumerate(text.replace(" ", "  ").split(" ")) if _ or True]

    mermaid_and_prose = (
        "```mermaid\n"
        "flowchart TB\n"
        "  A[Start] --> B[Verify]\n"
        "  B --> C[Deploy]\n"
        "```\n\n"
        "Deployment automation coordinates package builds, canary checks, staging verification, "
        "approval gates, rollback triggers, monitoring dashboards, and release notifications."
    )
    big_table_rows = [
        "| ChannelName | PurposeDescription |",
        "| --- | --- |",
        *[
            f"| `#loc_city_{i}` | Regional coworking updates, local announcements, travel coordination, and community events for office {i}. |"
            for i in range(1, 35)
        ],
    ]
    sections = [
        ParsedSection(
            title="Workflow",
            heading_path=["Workflow", "Diagram"],
            text=mermaid_and_prose,
            page=None,
        ),
        ParsedSection(
            title="Workflow",
            heading_path=["Workflow", "Channels"],
            text="\n".join(big_table_rows),
            page=None,
        ),
    ]
    src = tmp_path / "data" / "raw" / "unstructured" / "alpha" / "workflow.md"
    tok = _CharSplitTokenizer()

    chunks = chunk_sections(
        sections,
        source_path=src,
        corpus_config=cfg,
        root=tmp_path,
        tokenizer=tok,
        max_tokens=180,
    )
    assert len(chunks) >= 3
    for chunk in chunks:
        assert "mermaid" not in chunk.text.lower()
        assert "flowchart" not in chunk.text.lower()
        assert len(tok.encode(chunk.text)) <= 180

    table_chunks = [c for c in chunks if c.metadata["is_table"]]
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert "| ChannelName | PurposeDescription |" in tc.text
        assert "| --- | --- |" in tc.text
