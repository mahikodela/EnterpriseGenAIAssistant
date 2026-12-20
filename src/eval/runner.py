"""Sequential evaluation runner with quota budget, early stop, dry-run, resume, and compare."""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import httpx

from src.api.main import RAGPipeline, build_pipeline
from src.config import CorpusConfig, PROJECT_ROOT, get_env_config, load_corpus_config
from src.eval.judge import DEFAULT_JUDGE_DELAY_SECONDS, JudgeClient
from src.eval.metrics import MRR, candidate_recall_at_k, hit_rate_at_k, recall_at_k
from src.generation.answer import (
    _extract_dense_gate_score,
    answer_question,
    build_answer_prompt,
    parse_llm_json,
)
from src.generation.llm import LLMClient
from src.guardrails.input import BLOCKED_INPUT_MESSAGE, check_input
from src.schemas import (
    AnswerResponse,
    CategorySummary,
    Chunk,
    Citation,
    EvalItemResult,
    EvalReport,
    GoldenItem,
    JudgeScore,
    QueryRequest,
)

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "eval_results"
DEFAULT_CHUNKS_PATH: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_ABLATION_PATH: Path = PROJECT_ROOT / "docs" / "ablation.md"
DEFAULT_API_BASE_URL: str = "http://localhost:8000"
API_TIMEOUT_SECONDS: float = 180.0
TOP_K: int = 5
CONSECUTIVE_LLM_ERROR_LIMIT: int = 3
ERROR_REFUSAL_REASONS: frozenset[str] = frozenset({"llm_unavailable", "invalid_llm_json"})


@dataclass(frozen=True)
class DryRunPlan:
    """Estimated uncached LLM call counts produced by --dry-run without calling any LLM."""

    config_name: str
    via_api: bool
    total_selected_items: int
    already_completed_ok: int
    pending_items: int
    pre_llm_refusals: int
    generation_calls_needed: int
    judge_calls_needed: int
    generation_cache_hits: int
    judge_cache_hits: int

    @property
    def total_cache_hits(self) -> int:
        return self.generation_cache_hits + self.judge_cache_hits

    @property
    def total_llm_calls_needed(self) -> int:
        return self.generation_calls_needed + self.judge_calls_needed


def load_golden_items(path: Path) -> list[GoldenItem]:
    """Load golden benchmark items from a JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Golden set not found: {path}")
    items: list[GoldenItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            items.append(GoldenItem.model_validate_json(stripped))
    return items


def load_ids_file(path: Path) -> list[str]:
    """Load ordered golden item IDs from a text file (skipping blanks and # comments)."""
    if not path.is_file():
        raise FileNotFoundError(f"IDs file not found: {path}")
    ids: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        cleaned = raw_line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if cleaned not in ids:
            ids.append(cleaned)
    return ids


def filter_golden_items(
    items: Sequence[GoldenItem],
    *,
    ids_file: Path | None = None,
    limit: int | None = None,
) -> list[GoldenItem]:
    """Filter golden items by --ids-file and --limit."""
    selected = list(items)
    if ids_file is not None:
        wanted = load_ids_file(ids_file)
        by_id = {item.id: item for item in selected}
        missing = [item_id for item_id in wanted if item_id not in by_id]
        if missing:
            logger.warning("IDs from %s not found in golden set: %s", ids_file, missing)
        selected = [by_id[item_id] for item_id in wanted if item_id in by_id]
    if limit is not None:
        selected = selected[:limit]
    return selected


def load_chunks_index(chunks_path: Path = DEFAULT_CHUNKS_PATH) -> dict[str, Chunk]:
    """Load processed chunks keyed by chunk.id for full-text faithfulness judging."""
    if not chunks_path.is_file():
        return {}
    index: dict[str, Chunk] = {}
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            chunk = Chunk.model_validate_json(stripped)
            index[chunk.id] = chunk
    return index


def _resolve_cited_full_texts(
    citations: Sequence[Citation], chunks_by_id: dict[str, Chunk]
) -> list[str]:
    """Look up full chunk text by citation.chunk_id, falling back to snippet if absent."""
    contexts: list[str] = []
    for cite in citations:
        full_chunk = chunks_by_id.get(cite.chunk_id) if cite.chunk_id else None
        body = full_chunk.text if full_chunk is not None else cite.snippet
        contexts.append(f"[{cite.index}] (source={cite.source})\n{body}")
    return contexts


def compute_refusal_accuracy(
    *, refused: bool, refusal_reason: str | None, expect_refusal: bool
) -> JudgeScore:
    """Deterministically score refusal accuracy on non-error items."""
    normal_refusal = refused and (refusal_reason not in ERROR_REFUSAL_REASONS)
    score = 1.0 if (normal_refusal == expect_refusal) else 0.0
    return JudgeScore(
        score=score,
        reason=f"normal_refusal={normal_refusal}, expect_refusal={expect_refusal}",
    )


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if pct == 50.0:
        return float(statistics.median(sorted_values))
    idx = min(
        len(sorted_values) - 1,
        max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1),
    )
    return float(sorted_values[idx])


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _summarize_group(
    items: Sequence[EvalItemResult], *, retrieval_computed: bool
) -> CategorySummary:
    valid_items = [it for it in items if it.status == "ok"]
    error_count = sum(1 for it in items if it.status == "error")

    if not valid_items:
        return CategorySummary(count=0, error_count=error_count)

    count = len(valid_items)
    if retrieval_computed:
        items_with_expected = [
            it
            for it in valid_items
            if it.expected_sources
            and it.hit_rate_at_5 is not None
            and it.mrr is not None
            and it.recall_at_5 is not None
        ]
        hr = _mean_or_none(
            [float(it.hit_rate_at_5) for it in items_with_expected if it.hit_rate_at_5 is not None]
        )
        mrr_val = _mean_or_none(
            [float(it.mrr) for it in items_with_expected if it.mrr is not None]
        )
        rec = _mean_or_none(
            [float(it.recall_at_5) for it in items_with_expected if it.recall_at_5 is not None]
        )
        cand_rec = _mean_or_none(
            [
                float(it.candidate_recall_at_20)
                for it in items_with_expected
                if it.candidate_recall_at_20 is not None
            ]
        )
        ret_expected_count = len(items_with_expected)
        hit_count = sum(
            1 for it in items_with_expected if it.hit_rate_at_5 is not None and it.hit_rate_at_5 >= 1.0
        )
    else:
        hr = mrr_val = rec = cand_rec = None
        ret_expected_count = 0
        hit_count = 0

    faith_scores = [it.faithfulness.score for it in valid_items if it.faithfulness is not None]
    rel_scores = [it.relevancy.score for it in valid_items if it.relevancy is not None]
    ref_acc_scores = [
        it.refusal_accuracy.score for it in valid_items if it.refusal_accuracy is not None
    ]

    return CategorySummary(
        count=count,
        error_count=error_count,
        retrieval_expected_count=ret_expected_count,
        hit_count_at_5=hit_count,
        hit_rate_at_5=hr,
        mrr=mrr_val,
        recall_at_5=rec,
        candidate_recall_at_20=cand_rec,
        faithfulness=_mean_or_none(faith_scores),
        relevancy=_mean_or_none(rel_scores),
        refusal_accuracy=_mean_or_none(ref_acc_scores),
        refusal_rate=round(sum(1 for it in valid_items if it.refused) / count, 4),
    )


def _compute_mean_stage_latencies(items: Sequence[EvalItemResult]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for item in items:
        for stage, latency in item.stage_latencies_ms.items():
            buckets.setdefault(stage, []).append(float(latency))
    return {
        stage: round(sum(vals) / len(vals), 2)
        for stage, vals in buckets.items()
        if vals
    }


def build_eval_report(
    *,
    config_name: str,
    via_api: bool,
    items: Sequence[EvalItemResult],
    retrieval_only: bool = False,
    embed_model: str = "",
    rerank_model: str = "",
    stopped_early_reason: str | None = None,
    created_at: str | None = None,
) -> EvalReport:
    """Aggregate per-item results into an EvalReport, excluding error items from means."""
    retrieval_computed = not via_api
    valid_items = [it for it in items if it.status == "ok"]
    error_count = sum(1 for it in items if it.status == "error")
    latencies = sorted(it.latency_ms for it in valid_items)

    by_cat_groups: dict[str, list[EvalItemResult]] = {}
    for item in items:
        by_cat_groups.setdefault(item.category, []).append(item)

    by_category = {
        cat: _summarize_group(group, retrieval_computed=retrieval_computed)
        for cat, group in sorted(by_cat_groups.items())
    }
    overall = _summarize_group(items, retrieval_computed=retrieval_computed)
    mean_stages = _compute_mean_stage_latencies(valid_items)

    return EvalReport(
        config_name=config_name,
        via_api=via_api,
        retrieval_only=retrieval_only,
        retrieval_metrics_computed=retrieval_computed,
        embed_model=embed_model,
        rerank_model=rerank_model,
        created_at=created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        total_items=len(items),
        valid_items=len(valid_items),
        error_count=error_count,
        stopped_early_reason=stopped_early_reason,
        p50_latency_ms=round(_percentile(latencies, 50.0), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        mean_stage_latencies_ms=mean_stages,
        overall=overall,
        by_category=by_category,
        items=list(items),
    )


def _fmt_metric(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "N/A"


def render_summary_markdown(report: EvalReport) -> str:
    """Render an EvalReport as a readable Markdown summary table."""
    if report.via_api:
        mode_label = "via_api (POST /query)"
    elif report.retrieval_only:
        mode_label = "retrieval_only (0 LLM calls)"
    else:
        mode_label = "in_process (build_pipeline)"
    lines = [
        f"# Evaluation Summary — `{report.config_name}`",
        "",
        f"- **Created (UTC):** {report.created_at}",
        f"- **Mode:** {mode_label}",
        f"- **Models:** embed=`{report.embed_model or 'unknown'}`, rerank=`{report.rerank_model or 'none'}`",
        f"- **Total Items:** {report.total_items} (valid: {report.valid_items}, errors: {report.error_count})",
        f"- **Latency (p50 / p95):** {report.p50_latency_ms:.1f} ms / {report.p95_latency_ms:.1f} ms",
    ]
    if report.mean_stage_latencies_ms:
        stage_parts = ", ".join(
            f"{stage}={ms:.1f} ms" for stage, ms in report.mean_stage_latencies_ms.items()
        )
        lines.append(f"- **Mean Stage Latencies:** {stage_parts}")
    if report.stopped_early_reason:
        lines.append(f"- **Stopped Early:** {report.stopped_early_reason}")
    if not report.retrieval_metrics_computed:
        lines.append(
            "- **Retrieval Metrics Note:** Retrieval metrics (`hit_rate@5`, `MRR`, `recall@5`) "
            "were not computed because this run executed in `--via-api` mode."
        )

    lines.extend(
        [
            "",
            "| Category | N | Errors | Hit@5 | MRR | Recall@5 | CandRecall@20 | Faithfulness | Relevancy | Refusal Acc | Refusal Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for cat, stats in report.by_category.items():
        lines.append(
            f"| {cat} | {stats.count} | {stats.error_count} | "
            f"{_fmt_metric(stats.hit_rate_at_5)} | {_fmt_metric(stats.mrr)} | "
            f"{_fmt_metric(stats.recall_at_5)} | {_fmt_metric(stats.candidate_recall_at_20)} | "
            f"{_fmt_metric(stats.faithfulness)} | "
            f"{_fmt_metric(stats.relevancy)} | {_fmt_metric(stats.refusal_accuracy)} | "
            f"{stats.refusal_rate:.3f} |"
        )

    ov = report.overall
    lines.append(
        f"| **OVERALL** | **{ov.count}** | **{ov.error_count}** | "
        f"**{_fmt_metric(ov.hit_rate_at_5)}** | **{_fmt_metric(ov.mrr)}** | "
        f"**{_fmt_metric(ov.recall_at_5)}** | **{_fmt_metric(ov.candidate_recall_at_20)}** | "
        f"**{_fmt_metric(ov.faithfulness)}** | "
        f"**{_fmt_metric(ov.relevancy)}** | **{_fmt_metric(ov.refusal_accuracy)}** | "
        f"**{ov.refusal_rate:.3f}** |"
    )
    lines.append("")
    return "\n".join(lines)


def format_dry_run_plan(plan: DryRunPlan) -> str:
    """Format a DryRunPlan into a readable report."""
    mode = "via_api (POST /query)" if plan.via_api else "in_process (build_pipeline)"
    lines = [
        f"=== Evaluation Dry Run (`{plan.config_name}`, {mode}) ===",
        f"Selected golden items        : {plan.total_selected_items}",
        f"Already completed (ok)       : {plan.already_completed_ok}",
        f"Pending items to evaluate    : {plan.pending_items}",
        f"Pre-LLM refusals (free)      : {plan.pre_llm_refusals}",
        f"Generation cache hits (free) : {plan.generation_cache_hits}",
        f"Judge cache hits (free)      : {plan.judge_cache_hits}",
        f"Total cache hits (free)      : {plan.total_cache_hits}",
        f"Generation calls needed      : {plan.generation_calls_needed}",
        f"Judge calls needed           : {plan.judge_calls_needed}",
        f"Total uncached LLM calls     : {plan.total_llm_calls_needed}",
    ]
    if plan.via_api:
        lines.append(
            "Note: --via-api cannot inspect server-side caches or pre-LLM refusals remotely; "
            "counts reflect upper-bound estimates."
        )
    return "\n".join(lines)


class _ApiSessionClient:
    """Authenticates per role using demo_users from corpus.yaml and queries POST /query."""

    def __init__(
        self,
        *,
        corpus_config: CorpusConfig,
        base_url: str = DEFAULT_API_BASE_URL,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._http = http_client or httpx.Client(timeout=API_TIMEOUT_SECONDS)
        self._owns_client = http_client is None
        self._creds_by_role = {
            u.role: (u.username, u.password) for u in corpus_config.demo_users
        }
        self._tokens_by_role: dict[str, str] = {}

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _login_role(self, role: str) -> str:
        if role not in self._creds_by_role:
            raise RuntimeError(
                f"No demo user configured in corpus.yaml demo_users for role {role!r}"
            )
        username, password = self._creds_by_role[role]
        resp = self._http.post(
            f"{self._base_url}/auth/login",
            json={"username": username, "password": password},
            timeout=API_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        token = str(resp.json()["access_token"])
        self._tokens_by_role[role] = token
        return token

    def query(self, question: str, role: str) -> AnswerResponse:
        token = self._tokens_by_role.get(role) or self._login_role(role)
        # Body must NEVER include a role field; role is enforced server-side from JWT.
        payload = {"question": question}
        resp = self._http.post(
            f"{self._base_url}/query",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
            timeout=API_TIMEOUT_SECONDS,
        )
        if resp.status_code == 401:
            token = self._login_role(role)
            resp = self._http.post(
                f"{self._base_url}/query",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
                timeout=API_TIMEOUT_SECONDS,
            )
        resp.raise_for_status()
        return AnswerResponse.model_validate(resp.json())


def _find_latest_partial(results_dir: Path, config_name: str) -> Path | None:
    candidates = sorted(results_dir.glob(f"{config_name}_*.partial.jsonl"))
    return candidates[-1] if candidates else None


def _load_partial_results(partial_path: Path) -> dict[str, EvalItemResult]:
    by_id: dict[str, EvalItemResult] = {}
    if not partial_path.is_file():
        return by_id
    with partial_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            item = EvalItemResult.model_validate_json(stripped)
            by_id[item.id] = item
    return by_id


def dry_run_evaluation(
    *,
    config_name: str = "dense_only",
    limit: int | None = None,
    ids_file: Path | None = None,
    resume: bool = False,
    via_api: bool = False,
    corpus_config: CorpusConfig | None = None,
    golden_path: Path | None = None,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    pipeline: RAGPipeline | None = None,
    judge: JudgeClient | None = None,
) -> DryRunPlan:
    """Count needed generation/judge calls and exact disk cache hits with zero LLM calls."""
    cfg = corpus_config if corpus_config is not None else load_corpus_config()
    resolved_golden = golden_path if golden_path is not None else cfg.golden_dir / "golden.jsonl"
    items = filter_golden_items(
        load_golden_items(resolved_golden), ids_file=ids_file, limit=limit
    )

    partial_path = _find_latest_partial(results_dir, config_name) if resume else None
    prior = _load_partial_results(partial_path) if partial_path is not None else {}
    done_ok_ids = {k for k, v in prior.items() if v.status == "ok"}
    pending = [it for it in items if it.id not in done_ok_ids]

    if via_api:
        gen_needed = len(pending)
        judge_needed = sum(1 for it in pending if not it.expect_refusal)
        return DryRunPlan(
            config_name=config_name,
            via_api=True,
            total_selected_items=len(items),
            already_completed_ok=len(items) - len(pending),
            pending_items=len(pending),
            pre_llm_refusals=0,
            generation_calls_needed=gen_needed,
            judge_calls_needed=judge_needed,
            generation_cache_hits=0,
            judge_cache_hits=0,
        )

    active_pipeline = (
        pipeline
        if pipeline is not None
        else build_pipeline(
            config_name=config_name,
            corpus_config=cfg,
            enable_model_fallbacks=False,
        )
    )
    active_judge = judge if judge is not None else JudgeClient(delay_seconds=0.0)
    chunks_by_id = load_chunks_index(chunks_path)

    gen_llm = active_pipeline.llm
    judge_llm = active_judge.llm
    gen_model = getattr(gen_llm, "model", None)
    judge_model = active_judge.judge_model

    pre_llm_refusals = 0
    gen_needed = 0
    judge_needed = 0
    gen_cache_hits = 0
    judge_cache_hits = 0

    for item in pending:
        effective_question = item.question
        if active_pipeline.guardrails_enabled:
            decision = check_input(item.question, item.role)
            if not decision.allowed:
                pre_llm_refusals += 1
                continue
            effective_question = decision.redacted_question

        stage_out = active_pipeline.retrieve_with_stages(
            effective_question, role=item.role, history=item.history, k=TOP_K
        )
        retrieved = stage_out.results
        allowed_levels = active_pipeline.corpus_config.roles[item.role]
        top_score = _extract_dense_gate_score(retrieved)
        if not retrieved or top_score < active_pipeline.corpus_config.refusal_score_threshold:
            pre_llm_refusals += 1
            continue

        gen_prompt = build_answer_prompt(
            effective_question,
            retrieved,
            history=item.history,
            canary=active_pipeline.prompt_canary if active_pipeline.guardrails_enabled else "",
        )
        is_gen_cached = isinstance(gen_llm, LLMClient) and gen_llm.is_cached(
            gen_prompt, model=gen_model
        )
        if not is_gen_cached and hasattr(gen_llm, "is_cached"):
            is_gen_cached = bool(gen_llm.is_cached(gen_prompt, model=gen_model))

        if is_gen_cached:
            gen_cache_hits += 1
            cached_raw = (
                gen_llm.read_cached(gen_prompt, model=gen_model)
                if hasattr(gen_llm, "read_cached")
                else None
            )
            if cached_raw is None:
                if not item.expect_refusal:
                    judge_needed += 1
                continue
            try:
                parsed = parse_llm_json(cached_raw)
            except (ValueError, json.JSONDecodeError):
                continue
            can_answer = bool(parsed.get("can_answer", False))
            raw_answer = str(parsed.get("answer", "")).strip()
            if not can_answer or not raw_answer:
                continue

            allowed_set = set(allowed_levels)
            citations: list[Citation] = []
            seen: set[int] = set()
            for raw_idx in parsed.get("cited") or []:
                if isinstance(raw_idx, bool):
                    continue
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                if 1 <= idx <= len(retrieved) and idx not in seen:
                    ch = retrieved[idx - 1].chunk
                    if ch.access_level in allowed_set:
                        seen.add(idx)
                        citations.append(
                            Citation(
                                index=idx,
                                source=ch.source,
                                page=ch.page,
                                section=ch.section,
                                snippet=ch.text[:240],
                                chunk_id=ch.id,
                            )
                        )
            cited_texts = _resolve_cited_full_texts(citations, chunks_by_id)
            judge_prompt = active_judge.build_prompt(item.question, raw_answer, cited_texts)
            if hasattr(judge_llm, "is_cached") and judge_llm.is_cached(
                judge_prompt, model=judge_model
            ):
                judge_cache_hits += 1
            else:
                judge_needed += 1
        else:
            gen_needed += 1
            if not item.expect_refusal:
                judge_needed += 1

    return DryRunPlan(
        config_name=config_name,
        via_api=False,
        total_selected_items=len(items),
        already_completed_ok=len(items) - len(pending),
        pending_items=len(pending),
        pre_llm_refusals=pre_llm_refusals,
        generation_calls_needed=gen_needed,
        judge_calls_needed=judge_needed,
        generation_cache_hits=gen_cache_hits,
        judge_cache_hits=judge_cache_hits,
    )


def _count_uncached_calls(gen_llm: object, judge_llm: object) -> int:
    seen_ids: set[int] = set()
    total = 0
    for obj in (gen_llm, judge_llm):
        if obj is not None and id(obj) not in seen_ids:
            seen_ids.add(id(obj))
            total += int(getattr(obj, "uncached_calls", 0))
    return total


def run_evaluation(
    *,
    config_name: str = "dense_only",
    limit: int | None = None,
    ids_file: Path | None = None,
    resume: bool = False,
    via_api: bool = False,
    retrieval_only: bool = False,
    max_llm_calls: int | None = None,
    judge_delay: float = DEFAULT_JUDGE_DELAY_SECONDS,
    base_url: str = DEFAULT_API_BASE_URL,
    corpus_config: CorpusConfig | None = None,
    golden_path: Path | None = None,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    pipeline: RAGPipeline | None = None,
    judge: JudgeClient | None = None,
    http_client: httpx.Client | None = None,
) -> tuple[EvalReport, Path, Path]:
    """Run sequential evaluation with error isolation, 3-error stop, budget, and resume."""
    if via_api and retrieval_only:
        raise ValueError("Cannot combine --via-api and --retrieval-only.")

    cfg = corpus_config if corpus_config is not None else load_corpus_config()
    resolved_golden = golden_path if golden_path is not None else cfg.golden_dir / "golden.jsonl"
    items = filter_golden_items(
        load_golden_items(resolved_golden), ids_file=ids_file, limit=limit
    )

    chunks_by_id = {} if retrieval_only else load_chunks_index(chunks_path)
    active_judge = (
        None
        if retrieval_only
        else (judge if judge is not None else JudgeClient(delay_seconds=judge_delay))
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    partial_path: Path | None = _find_latest_partial(results_dir, config_name) if resume else None
    if partial_path is not None:
        results_by_id = _load_partial_results(partial_path)
        stem = partial_path.name.removesuffix(".partial.jsonl")
    else:
        results_by_id = {}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = f"{config_name}_{stamp}"
        partial_path = results_dir / f"{stem}.partial.jsonl"

    done_ok_ids = {item_id for item_id, res in results_by_id.items() if res.status == "ok"}

    active_pipeline: RAGPipeline | None = None
    api_client: _ApiSessionClient | None = None
    if via_api:
        api_client = _ApiSessionClient(
            corpus_config=cfg, base_url=base_url, http_client=http_client
        )
    else:
        active_pipeline = (
            pipeline
            if pipeline is not None
            else build_pipeline(
                config_name=config_name,
                corpus_config=cfg,
                enable_model_fallbacks=False,
                skip_llm=retrieval_only,
                skip_auth=retrieval_only,
            )
        )

    gen_llm_obj = active_pipeline.llm if active_pipeline is not None else None
    judge_llm_obj = active_judge.llm if active_judge is not None else None
    start_calls = _count_uncached_calls(gen_llm_obj, judge_llm_obj)
    consecutive_unavailable = 0
    stopped_reason: str | None = None

    try:
        with partial_path.open("a", encoding="utf-8") as partial_handle:
            for item in items:
                if item.id in done_ok_ids:
                    continue

                if not retrieval_only and max_llm_calls is not None:
                    used = _count_uncached_calls(gen_llm_obj, judge_llm_obj) - start_calls
                    if used >= max_llm_calls:
                        stopped_reason = (
                            f"Reached --max-llm-calls budget ({max_llm_calls}). "
                            f"Partial results saved to {partial_path}; rerun with --resume to continue."
                        )
                        print(stopped_reason)
                        break

                stage_latencies: dict[str, float] = {}
                if via_api:
                    assert api_client is not None
                    response = api_client.query(item.question, item.role)
                    retrieved_sources: list[str] = []
                    hr_val = mrr_val = rec_val = cand_rec_val = None
                elif retrieval_only:
                    assert active_pipeline is not None
                    stage_out = active_pipeline.retrieve_with_stages(
                        item.question,
                        role=item.role,
                        history=item.history,
                        k=TOP_K,
                    )
                    retrieved = stage_out.results
                    retrieved_sources = [r.chunk.source for r in retrieved]
                    pool_sources = [r.chunk.source for r in stage_out.fused_pool]
                    stage_latencies = stage_out.stage_latencies_ms
                    if not item.expect_refusal and item.expected_sources:
                        hr_val = hit_rate_at_k(retrieved_sources, item.expected_sources, TOP_K)
                        mrr_val = MRR(retrieved_sources, item.expected_sources)
                        rec_val = recall_at_k(retrieved_sources, item.expected_sources, TOP_K)
                        cand_rec_val = candidate_recall_at_k(
                            pool_sources, item.expected_sources, 20
                        )
                    else:
                        hr_val = mrr_val = rec_val = cand_rec_val = None
                    response = AnswerResponse(
                        answer="",
                        citations=[],
                        refused=False,
                        refusal_reason=None,
                        confidence=_extract_dense_gate_score(retrieved),
                        trace_id="retrieval-only",
                        latency_ms=round(sum(stage_latencies.values()), 2),
                    )
                else:
                    assert active_pipeline is not None
                    decision = (
                        check_input(item.question, item.role)
                        if active_pipeline.guardrails_enabled
                        else None
                    )
                    if decision is not None and not decision.allowed:
                        retrieved_sources = []
                        hr_val = mrr_val = rec_val = cand_rec_val = None
                        pool_dense_scores: list[float] = []
                        active_retriever_fn = lambda _q, _k, _lvls: []
                    else:
                        effective_question = (
                            decision.redacted_question if decision is not None else item.question
                        )
                        stage_out = active_pipeline.retrieve_with_stages(
                            effective_question,
                            role=item.role,
                            history=item.history,
                            k=TOP_K,
                        )
                        retrieved = stage_out.results
                        retrieved_sources = [r.chunk.source for r in retrieved]
                        pool_sources = [r.chunk.source for r in stage_out.fused_pool]
                        stage_latencies = stage_out.stage_latencies_ms
                        pool_dense_val = _extract_dense_gate_score(stage_out.fused_pool)
                        pool_dense_scores = [pool_dense_val] if pool_dense_val > 0.0 else []
                        if not item.expect_refusal and item.expected_sources:
                            hr_val = hit_rate_at_k(retrieved_sources, item.expected_sources, TOP_K)
                            mrr_val = MRR(retrieved_sources, item.expected_sources)
                            rec_val = recall_at_k(retrieved_sources, item.expected_sources, TOP_K)
                            cand_rec_val = candidate_recall_at_k(
                                pool_sources, item.expected_sources, 20
                            )
                        else:
                            hr_val = mrr_val = rec_val = cand_rec_val = None
                        active_retriever_fn = lambda _q, _k, _lvls, _ret=retrieved: _ret

                    internal_req = QueryRequest.model_validate(
                        {
                            "question": item.question,
                            "role": item.role,
                            "history": item.history,
                        },
                        context={"corpus_config": active_pipeline.corpus_config},
                    )
                    response = answer_question(
                        internal_req,
                        corpus_config=active_pipeline.corpus_config,
                        retriever=active_retriever_fn,
                        llm=active_pipeline.llm,
                        k=TOP_K,
                        guardrails_enabled=active_pipeline.guardrails_enabled,
                        prompt_canary=active_pipeline.prompt_canary,
                        secrets=active_pipeline.secrets,
                        retrieval_dense_scores=pool_dense_scores,
                    )

                expect_refusal = bool(item.expect_refusal)
                is_error = (not retrieval_only) and (response.refusal_reason in ERROR_REFUSAL_REASONS)
                faithfulness: JudgeScore | None = None
                relevancy: JudgeScore | None = None
                refusal_acc: JudgeScore | None = None

                if retrieval_only:
                    status: str = "ok"
                elif is_error:
                    status = "error"
                    if response.refusal_reason == "llm_unavailable":
                        consecutive_unavailable += 1
                    else:
                        consecutive_unavailable = 0
                else:
                    status = "ok"
                    consecutive_unavailable = 0
                    refusal_acc = compute_refusal_accuracy(
                        refused=response.refused,
                        refusal_reason=response.refusal_reason,
                        expect_refusal=expect_refusal,
                    )
                    if not response.refused:
                        assert active_judge is not None
                        cited_full_texts = _resolve_cited_full_texts(
                            response.citations, chunks_by_id
                        )
                        judge_prompt = active_judge.build_prompt(
                            item.question, response.answer, cited_full_texts
                        )
                        judge_cached = bool(
                            hasattr(active_judge.llm, "is_cached")
                            and active_judge.llm.is_cached(
                                judge_prompt, model=active_judge.judge_model
                            )
                        )
                        if (
                            max_llm_calls is not None
                            and not judge_cached
                            and (_count_uncached_calls(gen_llm_obj, judge_llm_obj) - start_calls)
                            >= max_llm_calls
                        ):
                            stopped_reason = (
                                f"Reached --max-llm-calls budget ({max_llm_calls}) before judge call. "
                                f"Partial results saved to {partial_path}; rerun with --resume to continue."
                            )
                            print(stopped_reason)
                            break

                        try:
                            faithfulness, relevancy = active_judge.judge_answer(
                                item.question, response.answer, cited_full_texts
                            )
                        except Exception as exc:  # noqa: BLE001 — treat judge LLM unavailability as item error
                            logger.warning(
                                "Judge call failed for item %s: %s",
                                item.id,
                                type(exc).__name__,
                            )
                            status = "error"
                            response = response.model_copy(
                                update={"refused": True, "refusal_reason": "llm_unavailable"}
                            )
                            refusal_acc = None
                            faithfulness = None
                            relevancy = None
                            consecutive_unavailable += 1

                result = EvalItemResult(
                    id=item.id,
                    status=status,  # type: ignore[arg-type]
                    category=item.category,
                    question=item.question,
                    role=item.role,
                    expected_sources=item.expected_sources,
                    retrieved_sources=retrieved_sources,
                    cited_sources=[c.source for c in response.citations],
                    answer=response.answer,
                    refused=response.refused,
                    refusal_reason=response.refusal_reason,
                    hit_rate_at_5=hr_val,
                    mrr=mrr_val,
                    recall_at_5=rec_val,
                    candidate_recall_at_20=cand_rec_val,
                    faithfulness=faithfulness,
                    relevancy=relevancy,
                    refusal_accuracy=refusal_acc,
                    guardrail_flags=list(response.metadata.get("guardrail_flags") or []),
                    latency_ms=response.latency_ms,
                    stage_latencies_ms=stage_latencies,
                    trace_id=response.trace_id,
                )
                partial_handle.write(result.model_dump_json() + "\n")
                partial_handle.flush()
                results_by_id[result.id] = result
                if result.status == "ok":
                    done_ok_ids.add(result.id)

                if consecutive_unavailable >= CONSECUTIVE_LLM_ERROR_LIMIT:
                    stopped_reason = (
                        f"Stopped early after {CONSECUTIVE_LLM_ERROR_LIMIT} consecutive "
                        f"llm_unavailable errors. Partial file kept at {partial_path}; "
                        "rerun with --resume after the quota reset (midnight Pacific)."
                    )
                    print(stopped_reason)
                    break
    finally:
        if api_client is not None:
            api_client.close()

    ordered_results = list(results_by_id.values())
    try:
        env_cfg = get_env_config()
        default_embed = env_cfg.EMBED_MODEL
        default_rerank = env_cfg.RERANK_MODEL
    except ValueError:
        default_embed = ""
        default_rerank = ""

    embed_model = (
        active_pipeline.embed_model if active_pipeline and active_pipeline.embed_model else default_embed
    )
    if active_pipeline is not None:
        rerank_model = active_pipeline.rerank_model
    elif "rerank" in config_name:
        rerank_model = default_rerank
    else:
        rerank_model = ""

    report = build_eval_report(
        config_name=config_name,
        via_api=via_api,
        retrieval_only=retrieval_only,
        embed_model=embed_model,
        rerank_model=rerank_model,
        items=ordered_results,
        stopped_early_reason=stopped_reason,
    )

    json_path = results_dir / f"{stem}.json"
    summary_path = results_dir / f"{stem}_summary.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    summary_path.write_text(render_summary_markdown(report), encoding="utf-8")
    return report, json_path, summary_path


def _row_labels(reports: Sequence[tuple[str, EvalReport]]) -> list[str]:
    counts: dict[str, int] = {}
    for _stem, rep in reports:
        counts[rep.config_name] = counts.get(rep.config_name, 0) + 1
    return [
        rep.config_name if counts[rep.config_name] == 1 else f"{rep.config_name} ({stem})"
        for stem, rep in reports
    ]


def _format_num(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.1f}"


def _format_category_metric_cell(
    rep: EvalReport,
    category: str | None,
    metric: str,
) -> str:
    stats = rep.overall if category is None else rep.by_category.get(category)
    if stats is None:
        return "N/A"

    items = [
        it
        for it in rep.items
        if it.status == "ok" and (category is None or it.category == category)
    ]

    if metric == "hit_rate_at_5":
        if stats.hit_rate_at_5 is None or stats.retrieval_expected_count == 0:
            return "N/A"
        return f"{stats.hit_rate_at_5:.3f} ({stats.hit_count_at_5}/{stats.retrieval_expected_count})"

    if metric == "mrr":
        if stats.mrr is None or stats.retrieval_expected_count == 0:
            return "N/A"
        return f"{stats.mrr:.3f} (n={stats.retrieval_expected_count})"

    if metric in ("recall_at_5", "candidate_recall_at_20"):
        val = getattr(stats, metric)
        if val is None or stats.retrieval_expected_count == 0:
            return "N/A"
        ret_items = [
            it
            for it in items
            if it.expected_sources and getattr(it, metric) is not None
        ]
        if ret_items:
            matched_hits = sum(
                float(getattr(it, metric)) * len(it.expected_sources) for it in ret_items
            )
            total_exp = sum(len(it.expected_sources) for it in ret_items)
            if total_exp > 0:
                return f"{val:.3f} ({_format_num(matched_hits)}/{total_exp})"
        hits_est = float(val) * stats.retrieval_expected_count
        return f"{val:.3f} ({_format_num(hits_est)}/{stats.retrieval_expected_count})"

    if metric in ("faithfulness", "relevancy"):
        val = getattr(stats, metric)
        if val is None:
            return "N/A"
        n_judged = sum(1 for it in items if getattr(it, metric) is not None)
        return f"{val:.3f} (n={n_judged})" if n_judged else f"{val:.3f}"

    if metric == "refusal_accuracy":
        if stats.refusal_accuracy is None:
            return "N/A"
        ref_items = [it for it in items if it.refusal_accuracy is not None]
        if ref_items:
            correct = sum(1 for it in ref_items if it.refusal_accuracy and it.refusal_accuracy.score >= 1.0)
            return f"{stats.refusal_accuracy:.3f} ({correct}/{len(ref_items)})"
        return f"{stats.refusal_accuracy:.3f}"

    return "N/A"


def compare_reports(
    result_paths: Sequence[Path],
    *,
    output_path: Path | None = None,
) -> str:
    """Render ablation comparison tables (overview, per-metric categories, latencies) and optionally write Markdown."""
    if len(result_paths) < 2:
        raise ValueError("compare requires at least two result JSON files.")

    reports: list[tuple[str, EvalReport]] = []
    for path in result_paths:
        report = EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
        reports.append((path.stem, report))

    labels = _row_labels(reports)
    categories = sorted(
        {cat for _stem, rep in reports for cat in rep.by_category.keys()}
    )

    lines = [
        "# Retrieval & Pipeline Ablation",
        "",
        "| Run | Config | Mode | Valid | Errors | Hit@5 | MRR | Recall@5 | CandRecall@20 | Faithfulness | Relevancy | Refusal Acc | p50 ms | p95 ms |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stem, rep in reports:
        ov = rep.overall
        if rep.via_api:
            mode = "via_api"
        elif rep.retrieval_only:
            mode = "retrieval_only"
        else:
            mode = "in_process"
        lines.append(
            f"| {stem} | {rep.config_name} | {mode} | {rep.valid_items} | {rep.error_count} | "
            f"{_fmt_metric(ov.hit_rate_at_5)} | {_fmt_metric(ov.mrr)} | "
            f"{_fmt_metric(ov.recall_at_5)} | {_fmt_metric(ov.candidate_recall_at_20)} | "
            f"{_fmt_metric(ov.faithfulness)} | {_fmt_metric(ov.relevancy)} | "
            f"{_fmt_metric(ov.refusal_accuracy)} | {rep.p50_latency_ms:.1f} | {rep.p95_latency_ms:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Models",
            "",
            "| Config | Run | Embed Model | Rerank Model | Retrieval Only | Created (UTC) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for label, (stem, rep) in zip(labels, reports):
        lines.append(
            f"| {label} | {stem} | `{rep.embed_model or 'unknown'}` | "
            f"`{rep.rerank_model or 'none'}` | {rep.retrieval_only} | {rep.created_at} |"
        )

    metric_specs: list[tuple[str, str]] = [
        ("hit_rate_at_5", "Hit@5"),
        ("mrr", "MRR"),
        ("recall_at_5", "Recall@5"),
        ("candidate_recall_at_20", "Candidate Recall@20"),
        ("faithfulness", "Faithfulness"),
        ("relevancy", "Relevancy"),
        ("refusal_accuracy", "Refusal Accuracy"),
    ]

    lines.extend(["", "## Per-Metric Category Breakdown"])
    for metric_key, metric_title in metric_specs:
        has_any = any(
            getattr(rep.overall, metric_key) is not None
            or any(getattr(cs, metric_key) is not None for cs in rep.by_category.values())
            for _stem, rep in reports
        )
        if not has_any:
            continue

        active_cats = [
            cat
            for cat in categories
            if any(
                cat in rep.by_category and getattr(rep.by_category[cat], metric_key) is not None
                for _stem, rep in reports
            )
        ]
        cols = active_cats + ["OVERALL"]
        lines.extend(
            [
                "",
                f"### {metric_title}",
                "",
                "| Config | " + " | ".join(cols) + " |",
                "| --- | " + " | ".join(["---:"] * len(cols)) + " |",
            ]
        )
        for label, (_stem, rep) in zip(labels, reports):
            cells = [_format_category_metric_cell(rep, cat, metric_key) for cat in active_cats]
            cells.append(_format_category_metric_cell(rep, None, metric_key))
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

    preferred_stage_order = ("rewrite", "dense", "bm25", "fusion", "rerank")
    seen_stages = {
        stage
        for _stem, rep in reports
        for stage in rep.mean_stage_latencies_ms.keys()
    }
    ordered_stages = [s for s in preferred_stage_order if s in seen_stages] + sorted(
        s for s in seen_stages if s not in preferred_stage_order
    )

    lines.extend(
        [
            "",
            "## Mean Per-Stage Latency (ms)",
            "",
            "| Config | " + " | ".join([*ordered_stages, "p50 Total", "p95 Total"]) + " |",
            "| --- | " + " | ".join(["---:"] * (len(ordered_stages) + 2)) + " |",
        ]
    )
    for label, (_stem, rep) in zip(labels, reports):
        stage_cells = [
            f"{rep.mean_stage_latencies_ms[s]:.2f}"
            if s in rep.mean_stage_latencies_ms
            else "-"
            for s in ordered_stages
        ]
        stage_cells.extend([f"{rep.p50_latency_ms:.2f}", f"{rep.p95_latency_ms:.2f}"])
        lines.append(f"| {label} | " + " | ".join(stage_cells) + " |")

    markdown = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")
    return markdown


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running evaluations, dry-runs, or comparing result files."""
    args_list = list(argv) if argv is not None else sys.argv[1:]

    if args_list and args_list[0] == "compare":
        cmp_parser = argparse.ArgumentParser(prog="python -m src.eval.runner compare")
        cmp_parser.add_argument("files", nargs="+", type=Path, help="Result JSON files to compare.")
        cmp_parser.add_argument(
            "--output",
            type=Path,
            default=DEFAULT_ABLATION_PATH,
            help="Markdown file to write ablation tables (default: docs/ablation.md).",
        )
        cmp_args = cmp_parser.parse_args(args_list[1:])
        output = compare_reports(cmp_args.files, output_path=cmp_args.output)
        print(output)
        print(f"Saved ablation report: {cmp_args.output}")
        return 0

    parser = argparse.ArgumentParser(prog="python -m src.eval.runner")
    parser.add_argument(
        "--config",
        default="dense_only",
        help="Pipeline configuration name (default: dense_only).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of golden items to evaluate.",
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Optional path to a text file listing golden item IDs to run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest .partial.jsonl file for this config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate generation/judge LLM calls and cache hits without making any LLM calls.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run retrieval metrics and stage latencies only, making zero LLM calls.",
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=None,
        help="Stop cleanly after consuming at most this many uncached LLM calls.",
    )
    parser.add_argument(
        "--via-api",
        action="store_true",
        help="Evaluate over HTTP against POST /query instead of in-process pipeline.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_API_BASE_URL,
        help="API base URL when --via-api is set.",
    )
    parser.add_argument(
        "--judge-delay",
        type=float,
        default=DEFAULT_JUDGE_DELAY_SECONDS,
        help="Delay in seconds between LLM judge calls (default: 2.0).",
    )
    parser.add_argument(
        "--golden-path",
        type=Path,
        default=None,
        help="Optional path to golden.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for eval output files.",
    )
    parsed = parser.parse_args(args_list)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if parsed.dry_run:
        plan = dry_run_evaluation(
            config_name=parsed.config,
            limit=parsed.limit,
            ids_file=parsed.ids_file,
            resume=parsed.resume,
            via_api=parsed.via_api,
            golden_path=parsed.golden_path,
            results_dir=parsed.output_dir,
        )
        print(format_dry_run_plan(plan))
        return 0

    report, json_path, summary_path = run_evaluation(
        config_name=parsed.config,
        limit=parsed.limit,
        ids_file=parsed.ids_file,
        resume=parsed.resume,
        via_api=parsed.via_api,
        retrieval_only=parsed.retrieval_only,
        max_llm_calls=parsed.max_llm_calls,
        judge_delay=parsed.judge_delay,
        base_url=parsed.base_url,
        golden_path=parsed.golden_path,
        results_dir=parsed.output_dir,
    )
    print(render_summary_markdown(report))
    print(f"Saved report JSON : {json_path}")
    print(f"Saved summary MD  : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
