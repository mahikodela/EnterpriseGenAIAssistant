"""Unit tests for src/eval/metrics.py, src/eval/judge.py, src/eval/runner.py, and golden fixtures."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import httpx
import pytest

from src.api.main import build_pipeline
from src.config import CorpusConfig, DemoUserConfig, RawPathsConfig, load_corpus_config
from src.eval.judge import JudgeClient
from src.eval.metrics import MRR, hit_rate_at_k, recall_at_k
from src.eval.runner import (
    compare_reports,
    dry_run_evaluation,
    format_dry_run_plan,
    load_golden_items,
    run_evaluation,
)
from src.generation.answer import build_answer_prompt
from src.generation.llm import LLMClient, reset_rate_limiter
from src.schemas import AccessLevel, Chunk, GoldenItem, JudgeScore, RetrievedChunk
from src.store.vectorstore import VectorStore

TEST_ONLY_SECRET: str = "test-only-auth-secret-at-least-32-bytes-long"


class _QuotaError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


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
    def __init__(self, *, score: float = 1.0) -> None:
        super().__init__(
            llm=_MockJudgeLLM([]),
            judge_model="mock-judge",
            delay_seconds=0.0,
        )
        self.faithfulness_contexts: list[list[str]] = []
        self._score = score

    def judge_answer(
        self, question: str, answer: str, cited_contexts: Sequence[str]
    ) -> tuple[JudgeScore, JudgeScore]:
        self.faithfulness_contexts.append(list(cited_contexts))
        return (
            JudgeScore(score=self._score, reason="Supported"),
            JudgeScore(score=self._score, reason="Relevant"),
        )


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
    def __init__(self) -> None:
        self.calls: int = 0

    @property
    def uncached_calls(self) -> int:
        return self.calls

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        self.calls += 1
        return json.dumps(
            {
                "answer": "Grounded answer from source one [1].",
                "cited": [1],
                "can_answer": True,
            }
        )


def _make_cfg() -> CorpusConfig:
    return CorpusConfig(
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


def test_metrics_hit_partial_match_miss_mrr_and_recall() -> None:
    retrieved = [
        "data/raw/unstructured/engineering/workflow__code-review.md",
        "data/raw/unstructured/onboarding/general-onboarding__onboarding-buddies.md",
        "data/raw/unstructured/engineering/workflow__ai-assisted-development.md",
    ]
    assert hit_rate_at_k(retrieved, ["data/raw/unstructured/engineering/workflow__code-review.md"], k=5) == 1.0
    assert MRR(retrieved, ["data/raw/unstructured/engineering/workflow__code-review.md"]) == pytest.approx(1.0)
    assert hit_rate_at_k(retrieved, ["onboarding-buddies.md"], k=2) == 1.0
    assert hit_rate_at_k(retrieved, ["onboarding-buddies.md"], k=1) == 0.0
    assert MRR(retrieved, ["onboarding-buddies.md"]) == pytest.approx(0.5)
    assert MRR(retrieved, ["workflow__ai-assisted-development.md"]) == pytest.approx(1.0 / 3.0)

    expected_multi = ["workflow__code-review.md", "workflow__ai-assisted-development.md"]
    assert recall_at_k(retrieved, expected_multi, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, expected_multi, k=5) == pytest.approx(1.0)

    assert hit_rate_at_k(retrieved, ["nonexistent.md"], k=5) == 0.0
    assert MRR(retrieved, ["nonexistent.md"]) == 0.0
    assert recall_at_k(retrieved, ["nonexistent.md"], k=5) == 0.0
    assert hit_rate_at_k(retrieved, [], k=5) == 0.0


def test_combined_judge_single_call_delay_and_parse_failure() -> None:
    sleeps: list[float] = []
    llm = _MockJudgeLLM(
        [
            '```json\n{"faithfulness": {"score": 0.9, "reason": "Supported"}, "relevancy": {"score": 1.0, "reason": "Addressed"}}\n```',
            "not valid json at all",
        ]
    )
    judge = JudgeClient(
        llm=llm,
        judge_model="test-judge",
        delay_seconds=2.0,
        sleep_fn=sleeps.append,
    )

    f_score, r_score = judge.judge_answer("Q?", "Ans [1].", ["Full chunk text here."])
    assert f_score.score == pytest.approx(0.9)
    assert r_score.score == pytest.approx(1.0)
    assert len(llm.prompts) == 1
    assert sleeps == []

    bad_f, bad_r = judge.judge_answer("Q?", "Ans [1].", ["Full chunk text here."])
    assert bad_f.score == 0.0
    assert bad_r.score == 0.0
    assert "Parse failure" in bad_f.reason
    assert sleeps == [2.0]


def test_runner_in_process_skips_judge_on_refusal_resume_and_compare(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg()
    long_tail_marker = "UNIQUE_UNTRUNCATED_END_MARKER_FOR_FAITHFULNESS_JUDGE"
    chunk_1 = Chunk(
        id="chunk-long-1",
        text=(
            "Onboarding > Buddies\n\n"
            + ("New hires receive onboarding support during their first week. " * 10)
            + long_tail_marker
        ),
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
    assert items[0].expect_refusal is False
    assert items[1].expect_refusal is True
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
        auth_secret=TEST_ONLY_SECRET,
    )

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

    report_1, json_1, _ = run_evaluation(
        config_name="dense_only",
        limit=1,
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=results_dir,
        pipeline=pipeline,
        judge=judge,
    )
    assert report_1.items[0].hit_rate_at_5 == 1.0
    assert report_1.items[0].mrr == pytest.approx(0.5)
    assert report_1.items[0].refusal_accuracy is not None
    assert report_1.items[0].refusal_accuracy.score == 1.0
    assert long_tail_marker in judge.faithfulness_contexts[0][0]

    # Resume runs g2 (pre-LLM refusal) -> judge must be SKIPPED completely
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
    assert report_full.valid_items == 2
    assert report_full.error_count == 0
    assert len(judge.faithfulness_contexts) == 1  # Still 1: g2 was refused so judge skipped!
    g2_res = next(it for it in report_full.items if it.id == "g2")
    assert g2_res.faithfulness is None
    assert g2_res.relevancy is None
    assert g2_res.refusal_accuracy is not None and g2_res.refusal_accuracy.score == 1.0

    other_json = results_dir / "other_config.json"
    other_json.write_text(report_1.model_dump_json(indent=2), encoding="utf-8")
    table = compare_reports([json_2, other_json])
    assert "| Run | Config | Mode |" in table
    assert summary_2.is_file()


def test_error_items_excluded_early_stop_after_3_errors_and_resume_retries_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reset_rate_limiter()
    cfg = _make_cfg()
    chunk = Chunk(
        id="c1",
        text="Onboarding > Buddies\n\nOnboarding buddies guide new hires.",
        source="data/raw/unstructured/pub/buddies.md",
        page=None,
        section="Buddies",
        doc_type="md",
        access_level="public",
        content_hash="h1",
        metadata={"title": "Onboarding"},
    )
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(chunk.model_dump_json() + "\n", encoding="utf-8")

    golden_path = tmp_path / "golden.jsonl"
    golden_items = [
        GoldenItem(
            id=f"g{i}",
            category="factual",
            question=f"Question {i}?",
            role="employee",
            expected_sources=["buddies.md"],
            reference_answer="Buddies help.",
        )
        for i in range(1, 6)
    ]
    golden_path.write_text(
        "\n".join(it.model_dump_json() for it in golden_items) + "\n",
        encoding="utf-8",
    )

    # First item succeeds, next 3 fail with daily quota -> stops early after 3 consecutive errors
    class _SequencedModels:
        def __init__(self, outcomes: list[object]) -> None:
            self._outcomes = list(outcomes)

        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return SimpleNamespace(text=str(outcome))

    err = _QuotaError(
        429,
        "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier",
    )
    cache_dir = tmp_path / "llm_cache"
    gen_llm = LLMClient(
        api_key="test-key",
        model="gen-m",
        cache_dir=cache_dir,
        client=SimpleNamespace(
            models=_SequencedModels(
                [
                    '{"answer": "Answer 1 [1].", "cited": [1], "can_answer": true}',
                    err,
                    err,
                    err,
                    '{"answer": "Should not reach", "cited": [1], "can_answer": true}',
                ]
            )
        ),
    )

    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="err_test",
        embedder=_ConstantEmbedder(),
        query_instruction="",
    )
    pipeline = build_pipeline(
        "dense_only",
        corpus_config=cfg,
        vector_store=store,
        llm=gen_llm,
        auth_db_path=tmp_path / "auth.db",
        auth_secret=TEST_ONLY_SECRET,
    )
    pipeline.retriever = lambda _q, _k, _lvls: [
        RetrievedChunk(chunk=chunk, score=0.9, retriever="dense")
    ]
    judge = _RecordingJudge(score=1.0)
    results_dir = tmp_path / "eval_results"

    report, _, summary_path = run_evaluation(
        config_name="dense_only",
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=results_dir,
        pipeline=pipeline,
        judge=judge,
    )
    captured = capsys.readouterr().out
    assert "--resume" in captured
    assert "midnight Pacific" in captured
    assert report.stopped_early_reason is not None
    assert report.total_items == 4  # g1 ok + g2, g3, g4 error; stopped before g5
    assert report.valid_items == 1
    assert report.error_count == 3
    # Error items NEVER counted as correct/incorrect refusal or in means
    assert report.overall.count == 1
    assert report.overall.error_count == 3
    assert report.overall.refusal_accuracy == 1.0
    assert report.overall.faithfulness == 1.0
    assert report.overall.refusal_rate == 0.0
    assert "errors: 3" in summary_path.read_text(encoding="utf-8")
    # Only the 1 successful generation call was cached; the 3 failed calls were NOT cached
    assert len(list(cache_dir.glob("*.json"))) == 1

    # Resume with working LLM retries g2, g3, g4 (and runs g5), skipping cached ok g1
    reset_rate_limiter()
    recovered_llm = LLMClient(
        api_key="test-key",
        model="gen-m",
        cache_dir=cache_dir,
        client=SimpleNamespace(
            models=_SequencedModels(
                [
                    '{"answer": "Recovered [1].", "cited": [1], "can_answer": true}'
                    for _ in range(4)
                ]
            )
        ),
    )
    pipeline.llm = recovered_llm
    resumed_report, _, _ = run_evaluation(
        config_name="dense_only",
        resume=True,
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=results_dir,
        pipeline=pipeline,
        judge=judge,
    )
    assert resumed_report.total_items == 5
    assert resumed_report.valid_items == 5
    assert resumed_report.error_count == 0
    assert recovered_llm.uncached_calls == 4  # g1 skipped; g2..g5 executed


def test_dry_run_exact_cache_counts_max_llm_calls_and_ids_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reset_rate_limiter()
    cfg = _make_cfg()
    chunk = Chunk(
        id="c1",
        text="Onboarding > Buddies\n\nOnboarding buddies guide new hires.",
        source="data/raw/unstructured/pub/buddies.md",
        page=None,
        section="Buddies",
        doc_type="md",
        access_level="public",
        content_hash="h1",
        metadata={"title": "Onboarding"},
    )
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(chunk.model_dump_json() + "\n", encoding="utf-8")

    golden_path = tmp_path / "golden.jsonl"
    items = [
        GoldenItem(
            id="g1",
            category="factual",
            question="Cached question?",
            role="employee",
            expected_sources=["buddies.md"],
            reference_answer="Cached.",
        ),
        GoldenItem(
            id="g2",
            category="factual",
            question="Uncached question?",
            role="employee",
            expected_sources=["buddies.md"],
            reference_answer="Uncached.",
        ),
        GoldenItem(
            id="g3",
            category="unanswerable",
            question="Australia capital?",
            role="hr_admin",
            expected_sources=[],
            reference_answer="None.",
        ),
    ]
    golden_path.write_text(
        "\n".join(it.model_dump_json() for it in items) + "\n",
        encoding="utf-8",
    )

    retrieved = [RetrievedChunk(chunk=chunk, score=0.9, retriever="dense")]

    class _ExplodingModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            raise AssertionError("No LLM call should occur during --dry-run")

    cache_dir = tmp_path / "llm_cache"
    gen_llm = LLMClient(
        api_key="test-key",
        model="gen-m",
        cache_dir=cache_dir,
        client=SimpleNamespace(models=_ExplodingModels()),
    )
    judge_llm = LLMClient(
        api_key="test-key",
        model="judge-m",
        cache_dir=cache_dir,
        client=SimpleNamespace(models=_ExplodingModels()),
    )
    judge = JudgeClient(llm=judge_llm, judge_model="judge-m", delay_seconds=0.0)

    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="dry_run_test",
        embedder=_ConstantEmbedder(),
        query_instruction="",
    )
    pipeline = build_pipeline(
        "dense_only",
        corpus_config=cfg,
        vector_store=store,
        llm=gen_llm,
        auth_db_path=tmp_path / "auth.db",
        auth_secret=TEST_ONLY_SECRET,
    )
    pipeline.retriever = lambda q, _k, _lvls: [] if "Australia" in q else retrieved

    # Pre-populate exact cache entry for g1 generation ONLY (g1 judge not cached)
    g1_gen_prompt = build_answer_prompt(
        "Cached question?", retrieved, canary=pipeline.prompt_canary
    )
    gen_llm._write_cache(
        gen_llm.cache_key("gen-m", g1_gen_prompt),
        "gen-m",
        '{"answer": "Buddies help [1].", "cited": [1], "can_answer": true}',
    )

    plan = dry_run_evaluation(
        config_name="dense_only",
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=tmp_path / "eval_results",
        pipeline=pipeline,
        judge=judge,
    )
    assert plan.pre_llm_refusals == 1  # g3
    assert plan.generation_cache_hits == 1  # g1
    assert plan.generation_calls_needed == 1  # g2
    assert plan.judge_calls_needed == 2  # g1 + g2
    assert plan.judge_cache_hits == 0
    formatted = format_dry_run_plan(plan)
    assert "Generation calls needed" in formatted
    assert "Judge calls needed" in formatted
    assert "Total cache hits (free)" in formatted

    # Test --ids-file filters to selected IDs only
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("# subset\ng2\n", encoding="utf-8")
    plan_subset = dry_run_evaluation(
        config_name="dense_only",
        ids_file=ids_file,
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=tmp_path / "eval_results",
        pipeline=pipeline,
        judge=judge,
    )
    assert plan_subset.total_selected_items == 1
    assert plan_subset.generation_calls_needed == 1

    # Test --max-llm-calls=1 stops cleanly after 1 uncached call and prints --resume
    class _CountingModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            if "FAITHFULNESS" in contents:
                return SimpleNamespace(
                    text='{"faithfulness":{"score":1.0,"reason":"ok"},"relevancy":{"score":1.0,"reason":"ok"}}'
                )
            return SimpleNamespace(
                text='{"answer":"Ans [1].","cited":[1],"can_answer":true}'
            )

    counting_gen = LLMClient(
        api_key="test-key",
        model="gen-m",
        cache_dir=cache_dir,
        client=SimpleNamespace(models=_CountingModels()),
    )
    counting_judge_llm = LLMClient(
        api_key="test-key",
        model="judge-m",
        cache_dir=cache_dir,
        client=SimpleNamespace(models=_CountingModels()),
    )
    pipeline.llm = counting_gen
    budget_judge = JudgeClient(
        llm=counting_judge_llm, judge_model="judge-m", delay_seconds=0.0
    )
    budget_results = tmp_path / "budget_results"

    # g1 generation is cached (0 calls), g1 judge costs 1 call -> budget=1 reached before g2!
    budget_report, _, _ = run_evaluation(
        config_name="dense_only",
        max_llm_calls=1,
        corpus_config=cfg,
        golden_path=golden_path,
        chunks_path=chunks_path,
        results_dir=budget_results,
        pipeline=pipeline,
        judge=budget_judge,
    )
    out = capsys.readouterr().out
    assert "--resume" in out
    assert budget_report.valid_items == 1
    assert budget_report.stopped_early_reason is not None
    assert list(budget_results.glob("dense_only_*.partial.jsonl"))


def test_runner_via_api_omits_role_in_body_and_skips_retrieval_metrics(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg()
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
    assert "FULL_CHUNK_TEXT_FROM_CHUNKS_JSONL_FOR_API_MODE" in judge.faithfulness_contexts[0][0]
    summary_md = summary_path.read_text(encoding="utf-8")
    assert "not computed" in summary_md
    assert "--via-api" in summary_md


def test_golden_seed_and_prompt_files_present() -> None:
    cfg = load_corpus_config()
    items = load_golden_items(cfg.golden_dir / "golden.jsonl")
    assert len(items) == 11
    counts = Counter(item.category for item in items)
    assert counts == {
        "factual": 3,
        "multi_doc": 1,
        "structured": 1,
        "unanswerable": 2,
        "adversarial": 2,
        "access_control": 2,
    }
    assert all(item.expect_refusal is True for item in items if item.category in ("unanswerable", "adversarial", "access_control"))

    for prompt_name in (
        "answer_v2_strict.txt",
        "answer_v3_fewshot.txt",
        "judge_combined.txt",
        "judge_faithfulness.txt",
        "judge_relevancy.txt",
        "judge_refusal.txt",
        "gen_candidate_question.txt",
        "rewrite_v1.txt",
    ):
        p = Path("prompts") / prompt_name
        assert p.is_file(), f"Missing prompt file: {p}"
        assert p.read_text(encoding="utf-8").strip()


def test_retrieval_only_zero_llm_calls_candidate_recall_and_ablation_compare(
    tmp_path: Path,
) -> None:
    from src.api.main import build_pipeline
    from src.retrieval.bm25 import BM25Index
    from src.retrieval.rerank import Reranker
    from src.schemas import GoldenItem

    corpus_cfg = CorpusConfig(
        corpus_name="test_ablation",
        raw_paths={"unstructured": [str(tmp_path)], "structured": [str(tmp_path)]},
        folder_to_access_level={"onboarding": "public", "engineering": "internal"},
        roles={"employee": ["public", "internal"]},
        structured_sources=[],
        refusal_score_threshold=0.55,
        chunk_size=384,
        chunk_overlap=48,
        hybrid_candidate_k=10,
        rrf_k=60,
        rerank_candidates=10,
        rerank_top_k=5,
        demo_users=[{"username": "emp", "password": "Pw1", "role": "employee"}],
    )

    chunks = [
        Chunk(
            id=f"c{i}",
            text=f"general onboarding text {i}" if i != 6 else "target parental leave policy days",
            source=f"onboarding/doc{i}.md",
            section="Sec",
            doc_type="md",
            access_level="public",
            content_hash=f"h{i}",
            metadata={"title": f"Doc {i}"},
        )
        for i in range(1, 8)
    ]
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8")
    bm25 = BM25Index(chunks_path=chunks_path, cache_path=tmp_path / "bm25.pkl")

    class _NoLLM:
        def generate(self, *args: object, **kwargs: object) -> str:
            raise AssertionError("LLM must never be called in --retrieval-only mode!")

    class _FakeDenseStore:
        embed_model = "fake-embed-model"

        def query(
            self, text: str, k: int, allowed_levels: Sequence[str]
        ) -> list[RetrievedChunk]:
            # Put expected chunk c6 at rank 6 in dense so hybrid puts it in fused_pool,
            # while reranker promotes it into top 5.
            ordered = [chunks[0], chunks[1], chunks[2], chunks[3], chunks[4], chunks[5]]
            return [
                RetrievedChunk(chunk=ch, score=0.80 - idx * 0.05, retriever="dense")
                for idx, ch in enumerate(ordered)
            ][:k]

    golden_path = tmp_path / "golden.jsonl"
    golden_items = [
        GoldenItem(
            id="g1",
            category="factual",
            question="unrelated query terms not in c6",
            role="employee",
            expected_sources=["onboarding/doc6.md"],
            reference_answer="Target answer.",
        ),
        GoldenItem(
            id="g2",
            category="unanswerable",
            question="capital of Atlantis?",
            role="employee",
            expected_sources=[],
            reference_answer="Not covered.",
            history=[{"role": "user", "content": "Follow up turn"}],
        ),
    ]
    golden_path.write_text(
        "\n".join(it.model_dump_json() for it in golden_items) + "\n", encoding="utf-8"
    )

    reranker = Reranker(
        model_name="fake-reranker-model",
        predict_fn=lambda pairs: [
            10.0 if "target parental leave" in doc else 0.1 for _q, doc in pairs
        ],
    )
    results_dir = tmp_path / "results"

    p_hybrid = build_pipeline(
        "hybrid",
        corpus_config=corpus_cfg,
        vector_store=_FakeDenseStore(),  # type: ignore[arg-type]
        bm25_index=bm25,
        llm=_NoLLM(),  # type: ignore[arg-type]
        skip_auth=True,
    )
    rep_h, json_h, _ = run_evaluation(
        config_name="hybrid",
        retrieval_only=True,
        corpus_config=corpus_cfg,
        golden_path=golden_path,
        results_dir=results_dir,
        pipeline=p_hybrid,
    )

    p_rerank = build_pipeline(
        "hybrid_rerank_rewrite",
        corpus_config=corpus_cfg,
        vector_store=_FakeDenseStore(),  # type: ignore[arg-type]
        bm25_index=bm25,
        reranker=reranker,
        llm=_NoLLM(),  # type: ignore[arg-type]
        skip_auth=True,
    )
    # skip_llm=True behavior check via build_pipeline without passing llm when retrieval_only
    p_rerank_no_llm = build_pipeline(
        "hybrid_rerank_rewrite",
        corpus_config=corpus_cfg,
        vector_store=_FakeDenseStore(),  # type: ignore[arg-type]
        bm25_index=bm25,
        reranker=reranker,
        skip_llm=True,
        skip_auth=True,
    )
    assert p_rerank.llm is not None
    rep_r, json_r, _ = run_evaluation(
        config_name="hybrid_rerank_rewrite",
        retrieval_only=True,
        corpus_config=corpus_cfg,
        golden_path=golden_path,
        results_dir=results_dir,
        pipeline=p_rerank_no_llm,
    )

    assert rep_h.retrieval_only is True
    assert rep_h.embed_model == "fake-embed-model"
    assert rep_r.rerank_model == "fake-reranker-model"
    assert rep_h.overall.candidate_recall_at_20 == pytest.approx(1.0)
    assert rep_h.overall.hit_rate_at_5 == pytest.approx(0.0)
    assert rep_r.overall.hit_rate_at_5 == pytest.approx(1.0)
    assert rep_r.overall.candidate_recall_at_20 == pytest.approx(1.0)
    assert {"rewrite", "dense", "bm25", "fusion", "rerank"}.issubset(
        rep_r.mean_stage_latencies_ms.keys()
    )

    ablation_md = tmp_path / "ablation.md"
    rendered = compare_reports([json_h, json_r], output_path=ablation_md)
    assert ablation_md.is_file()
    assert "### Hit@5" in rendered
    assert "### Candidate Recall@20" in rendered
    assert "1.000 (1/1)" in rendered
    assert "0.000 (0/1)" in rendered
    assert "fake-embed-model" in rendered
    assert "fake-reranker-model" in rendered
    assert "## Mean Per-Stage Latency (ms)" in rendered
