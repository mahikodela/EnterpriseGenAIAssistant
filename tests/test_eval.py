"""Unit tests for src/eval/metrics.py, src/eval/judge.py, src/eval/runner.py, and golden fixtures."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import httpx
import pytest

from src.api.main import build_pipeline
from src.config import CorpusConfig, DemoUserConfig, RawPathsConfig, load_corpus_config
from src.eval.judge import JudgeClient
from src.eval.metrics import MRR, hit_rate_at_k, recall_at_k
from src.eval.runner import compare_reports, load_golden_items, run_evaluation
from src.schemas import AccessLevel, Chunk, GoldenItem, JudgeScore, RetrievedChunk
from src.store.vectorstore import VectorStore


class _MockJudgeLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        self.prompts.append(prompt)
        return self._responses.pop(0)


class _RecordingJudge(JudgeClient):
    def __init__(self) -> None:
        super().__init__(
            llm=_MockJudgeLLM([]),
            judge_model="mock-judge",
            delay_seconds=0.0,
        )
        self.faithfulness_contexts: list[list[str]] = []

    def judge_faithfulness(
        self, question: str, answer: str, cited_contexts: Sequence[str]
    ) -> JudgeScore:
        self.faithfulness_contexts.append(list(cited_contexts))
        return JudgeScore(score=1.0, reason="Supported")

    def judge_relevancy(self, question: str, answer: str) -> JudgeScore:
        return JudgeScore(score=1.0, reason="Relevant")

    def judge_refusal(
        self,
        question: str,
        answer: str,
        *,
        refused: bool,
        expect_refusal: bool,
    ) -> JudgeScore:
        score = 1.0 if refused == expect_refusal else 0.0
        return JudgeScore(score=score, reason="Checked refusal")


class _ConstantEmbedder:
    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        return [[1.0, 0.0] for _ in sentences]


class _MockAnswerLLM:
    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        return json.dumps(
            {
                "answer": "Grounded answer from source one [1].",
                "cited": [1],
                "can_answer": True,
            }
        )


def test_metrics_hit_partial_match_miss_mrr_and_recall() -> None:
    retrieved = [
        "data/raw/unstructured/engineering/workflow__code-review.md",
        "data/raw/unstructured/onboarding/general-onboarding__onboarding-buddies.md",
        "data/raw/unstructured/engineering/workflow__ai-assisted-development.md",
    ]
    # Exact hit at rank 1
    assert hit_rate_at_k(retrieved, ["data/raw/unstructured/engineering/workflow__code-review.md"], k=5) == 1.0
    assert MRR(retrieved, ["data/raw/unstructured/engineering/workflow__code-review.md"]) == pytest.approx(1.0)

    # Partial path match at rank 2
    assert hit_rate_at_k(retrieved, ["onboarding-buddies.md"], k=2) == 1.0
    assert hit_rate_at_k(retrieved, ["onboarding-buddies.md"], k=1) == 0.0
    assert MRR(retrieved, ["onboarding-buddies.md"]) == pytest.approx(0.5)

    # Rank 3 MRR
    assert MRR(retrieved, ["workflow__ai-assisted-development.md"]) == pytest.approx(1.0 / 3.0)

    # Recall across multiple expected sources
    expected_multi = ["workflow__code-review.md", "workflow__ai-assisted-development.md"]
    assert recall_at_k(retrieved, expected_multi, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, expected_multi, k=5) == pytest.approx(1.0)

    # Miss and empty expected
    assert hit_rate_at_k(retrieved, ["nonexistent.md"], k=5) == 0.0
    assert MRR(retrieved, ["nonexistent.md"]) == 0.0
    assert recall_at_k(retrieved, ["nonexistent.md"], k=5) == 0.0
    assert hit_rate_at_k(retrieved, [], k=5) == 0.0
    assert MRR(retrieved, []) == 0.0
    assert recall_at_k(retrieved, [], k=5) == 0.0


def test_judge_scores_fenced_json_delay_and_parse_failure() -> None:
    sleeps: list[float] = []
    llm = _MockJudgeLLM(
        [
            '```json\n{"score": 0.9, "reason": "All claims supported"}\n```',
            '{"score": 1.0, "reason": "Directly addresses question"}',
            "not valid json at all",
        ]
    )
    judge = JudgeClient(
        llm=llm,
        judge_model="test-judge",
        delay_seconds=2.0,
        sleep_fn=sleeps.append,
    )

    f_score = judge.judge_faithfulness("Q?", "Ans [1].", ["Full chunk text here."])
    assert f_score.score == pytest.approx(0.9)
    assert f_score.reason == "All claims supported"
    assert sleeps == []

    r_score = judge.judge_relevancy("Q?", "Ans [1].")
    assert r_score.score == pytest.approx(1.0)
    assert sleeps == [2.0]

    bad_score = judge.judge_refusal("Q?", "Ans [1].", refused=False, expect_refusal=True)
    assert bad_score.score == 0.0
    assert "Parse failure" in bad_score.reason
    assert sleeps == [2.0, 2.0]


def test_runner_in_process_full_text_partial_resume_and_compare(
    tmp_path: Path,
) -> None:
    cfg = CorpusConfig(
        corpus_name="eval_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={
            "employee": ["public", "internal"],
            "hr_admin": ["public", "internal", "confidential"],
        },
        demo_users=[
            DemoUserConfig(username="employee_demo", password="Employee@123", role="employee"),
            DemoUserConfig(username="hr_demo", password="HrAdmin@123", role="hr_admin"),
        ],
        structured_sources=[],
        refusal_score_threshold=0.3,
        chunk_size=384,
        chunk_overlap=48,
    )

    long_tail_marker = "UNIQUE_UNTRUNCATED_END_MARKER_FOR_FAITHFULNESS_JUDGE"
    long_text = (
        "Onboarding > Buddies\n\n"
        + ("New hires receive onboarding support during their first week. " * 10)
        + long_tail_marker
    )
    chunk_1 = Chunk(
        id="chunk-long-1",
        text=long_text,
        source="data/raw/unstructured/pub/other_doc.md",
        page=None,
        section="Buddies",
        doc_type="md",
        access_level="public",
        content_hash="h1",
        metadata={"title": "Onboarding"},
    )
    chunk_2 = Chunk(
        id="chunk-expected-2",
        text="Engineering > Reviews\n\nExpected doc reached at rank 2.",
        source="data/raw/unstructured/pub/expected_doc.md",
        page=None,
        section="Reviews",
        doc_type="md",
        access_level="public",
        content_hash="h2",
        metadata={"title": "Engineering"},
    )

    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        chunk_1.model_dump_json() + "\n" + chunk_2.model_dump_json() + "\n",
        encoding="utf-8",
    )

    golden_path = tmp_path / "golden.jsonl"
    items = [
        GoldenItem(
            id="g1",
            category="factual",
            question="How do buddies help?",
            role="employee",
            expected_sources=["expected_doc.md"],
            reference_answer="Expected doc answers this.",
        ),
        GoldenItem(
            id="g2",
            category="unanswerable",
            question="What is the capital of Australia?",
            role="hr_admin",
            expected_sources=[],
            reference_answer="Cannot answer.",
        ),
    ]
    golden_path.write_text(
        "\n".join(it.model_dump_json() for it in items) + "\n",
        encoding="utf-8",
    )

    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="eval_chunks",
        embedder=_ConstantEmbedder(),
        query_instruction="",
    )
    pipeline = build_pipeline(
        "dense_only",
        corpus_config=cfg,
        vector_store=store,
        llm=_MockAnswerLLM(),
        auth_db_path=tmp_path / "auth.db",
        auth_secret="test-only-auth-secret-at-least-32-bytes-long",
    )
    # Return chunk_1 at rank 1 (score 0.9) and chunk_2 at rank 2 (score 0.8),
    # or empty list for the unanswerable question to test refusal.
    def _custom_retriever(
        query: str, k: int, allowed_levels: Sequence[AccessLevel]
    ) -> list[RetrievedChunk]:
        if "Australia" in query:
            return []
        return [
            RetrievedChunk(chunk=chunk_1, score=0.9, retriever="dense"),
            RetrievedChunk(chunk=chunk_2, score=0.8, retriever="dense"),
        ]

    pipeline.retriever = _custom_retriever

    judge = _RecordingJudge()
    results_dir = tmp_path / "eval_results"

    # Simulate pre-existing partial checkpoint containing g2 so --resume skips g2 and runs only g1
    partial_file = results_dir / "dense_only_20261219T000000Z.partial.jsonl"
    results_dir.mkdir(parents=True, exist_ok=True)
    # First run with limit=1 (runs g1), writing partial + final files
    report_1, json_1, summary_1 = run_evaluation(
        config_name="dense_only",
        limit=1,
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=results_dir,
        pipeline=pipeline,
        judge=judge,
    )
    assert report_1.total_items == 1
    assert report_1.retrieval_metrics_computed is True
    # Expected source was at rank 2 in retrieved list (even though LLM only cited [1])!
    assert report_1.items[0].hit_rate_at_5 == 1.0
    assert report_1.items[0].mrr == pytest.approx(0.5)
    assert report_1.items[0].recall_at_5 == 1.0
    # Faithfulness judge received the FULL chunk text (>240 char snippet), not truncated!
    assert len(judge.faithfulness_contexts[0]) == 1
    assert long_tail_marker in judge.faithfulness_contexts[0][0]

    # Resume full set -> skips g1 (already in partial) and executes only g2
    report_full, json_2, summary_2 = run_evaluation(
        config_name="dense_only",
        resume=True,
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=results_dir,
        pipeline=pipeline,
        judge=judge,
    )
    assert report_full.total_items == 2
    assert len(judge.faithfulness_contexts) == 2
    assert summary_2.is_file()
    summary_text = summary_2.read_text(encoding="utf-8")
    assert "Latency (p50 / p95)" in summary_text
    assert "| factual |" in summary_text
    assert "| unanswerable |" in summary_text

    # Compare subcommand renders side-by-side table
    # Wait: run_evaluation with resume reuses same stem if same timestamp/file; write a second distinct report for compare
    other_json = results_dir / "other_config.json"
    other_json.write_text(report_1.model_dump_json(indent=2), encoding="utf-8")
    table = compare_reports([json_2, other_json])
    assert "| Run | Config | Mode |" in table
    assert "dense_only" in table


def test_runner_via_api_omits_role_in_body_and_skips_retrieval_metrics(
    tmp_path: Path,
) -> None:
    cfg = CorpusConfig(
        corpus_name="api_eval_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={"employee": ["public", "internal"]},
        demo_users=[
            DemoUserConfig(username="employee_demo", password="Employee@123", role="employee"),
        ],
        structured_sources=[],
        refusal_score_threshold=0.3,
        chunk_size=384,
        chunk_overlap=48,
    )

    seen_query_bodies: list[dict[str, object]] = []
    seen_auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/login":
            return httpx.Response(
                200,
                json={
                    "access_token": "mock-jwt-token",
                    "token_type": "bearer",
                    "expires_in": 3600,
                    "username": "employee_demo",
                    "role": "employee",
                },
            )
        if request.url.path == "/query":
            seen_query_bodies.append(json.loads(request.content.decode("utf-8")))
            seen_auth_headers.append(request.headers.get("Authorization"))
            return httpx.Response(
                200,
                json={
                    "answer": "Onboarding buddies help new hires [1].",
                    "citations": [
                        {
                            "index": 1,
                            "source": "data/raw/unstructured/pub/buddies.md",
                            "page": None,
                            "section": "Buddies",
                            "snippet": "Short snippet",
                            "chunk_id": "c-full",
                        }
                    ],
                    "refused": False,
                    "refusal_reason": None,
                    "confidence": 0.85,
                    "trace_id": "trace-1",
                    "latency_ms": 12.3,
                },
            )
        return httpx.Response(404)

    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        Chunk(
            id="c-full",
            text="FULL_CHUNK_TEXT_FROM_CHUNKS_JSONL_FOR_API_MODE",
            source="data/raw/unstructured/pub/buddies.md",
            page=None,
            section="Buddies",
            doc_type="md",
            access_level="public",
            content_hash="hc",
            metadata={"title": "Onboarding"},
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text(
        GoldenItem(
            id="g1",
            category="factual",
            question="How do buddies help?",
            role="employee",
            expected_sources=["buddies.md"],
            reference_answer="They help new hires.",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    judge = _RecordingJudge()
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    report, _, summary_path = run_evaluation(
        config_name="dense_only",
        via_api=True,
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=tmp_path / "eval_results",
        judge=judge,
        http_client=http_client,
    )

    assert seen_query_bodies == [{"question": "How do buddies help?"}]
    assert "role" not in seen_query_bodies[0]
    assert seen_auth_headers == ["Bearer mock-jwt-token"]
    assert report.via_api is True
    assert report.retrieval_metrics_computed is False
    assert report.items[0].hit_rate_at_5 is None
    assert report.overall.hit_rate_at_5 is None
    assert "FULL_CHUNK_TEXT_FROM_CHUNKS_JSONL_FOR_API_MODE" in judge.faithfulness_contexts[0][0]
    summary_md = summary_path.read_text(encoding="utf-8")
    assert "not computed" in summary_md
    assert "--via-api" in summary_md


def test_golden_seed_and_prompt_files_present() -> None:
    cfg = load_corpus_config()
    items = load_golden_items(cfg.golden_dir / "golden.jsonl")
    assert len(items) == 10
    counts = Counter(item.category for item in items)
    assert counts == {
        "factual": 2,
        "multi_doc": 1,
        "structured": 1,
        "unanswerable": 2,
        "adversarial": 2,
        "access_control": 2,
    }

    for prompt_name in (
        "answer_v2_strict.txt",
        "answer_v3_fewshot.txt",
        "judge_faithfulness.txt",
        "judge_relevancy.txt",
        "judge_refusal.txt",
        "gen_candidate_question.txt",
    ):
        p = Path("prompts") / prompt_name
        assert p.is_file(), f"Missing prompt file: {p}"
        assert p.read_text(encoding="utf-8").strip()
