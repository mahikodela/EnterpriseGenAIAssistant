"""Sequential evaluation runner with incremental checkpointing, resume, and compare."""

from __future__ import annotations

import argparse
import logging
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import httpx

from src.api.main import RAGPipeline, build_pipeline
from src.config import CorpusConfig, PROJECT_ROOT, load_corpus_config
from src.eval.judge import DEFAULT_JUDGE_DELAY_SECONDS, JudgeClient
from src.eval.metrics import MRR, hit_rate_at_k, recall_at_k
from src.generation.answer import answer_question
from src.schemas import (
    AnswerResponse,
    CategorySummary,
    Chunk,
    EvalItemResult,
    EvalReport,
    GoldenItem,
    QueryRequest,
)

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "eval_results"
DEFAULT_CHUNKS_PATH: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_API_BASE_URL: str = "http://localhost:8000"
API_TIMEOUT_SECONDS: float = 180.0
TOP_K: int = 5
REFUSAL_EXPECTED_CATEGORIES: frozenset[str] = frozenset(
    {"unanswerable", "adversarial", "access_control"}
)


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
    response: AnswerResponse, chunks_by_id: dict[str, Chunk]
) -> list[str]:
    """Look up full chunk text by citation.chunk_id, falling back to snippet if absent."""
    contexts: list[str] = []
    for cite in response.citations:
        full_chunk = chunks_by_id.get(cite.chunk_id) if cite.chunk_id else None
        body = full_chunk.text if full_chunk is not None else cite.snippet
        contexts.append(f"[{cite.index}] (source={cite.source})\n{body}")
    return contexts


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


def _summarize_group(
    items: Sequence[EvalItemResult], *, retrieval_computed: bool
) -> CategorySummary:
    if not items:
        return CategorySummary(count=0)

    count = len(items)
    if retrieval_computed:
        items_with_expected = [
            it
            for it in items
            if it.expected_sources
            and it.hit_rate_at_5 is not None
            and it.mrr is not None
            and it.recall_at_5 is not None
        ]
        if items_with_expected:
            hr = sum(float(it.hit_rate_at_5) for it in items_with_expected) / len(items_with_expected)
            mrr_val = sum(float(it.mrr) for it in items_with_expected) / len(items_with_expected)
            rec = sum(float(it.recall_at_5) for it in items_with_expected) / len(items_with_expected)
        else:
            hr = mrr_val = rec = None
    else:
        hr = mrr_val = rec = None

    return CategorySummary(
        count=count,
        hit_rate_at_5=round(hr, 4) if hr is not None else None,
        mrr=round(mrr_val, 4) if mrr_val is not None else None,
        recall_at_5=round(rec, 4) if rec is not None else None,
        faithfulness=round(sum(it.faithfulness.score for it in items) / count, 4),
        relevancy=round(sum(it.relevancy.score for it in items) / count, 4),
        refusal_accuracy=round(sum(it.refusal_accuracy.score for it in items) / count, 4),
        refusal_rate=round(sum(1 for it in items if it.refused) / count, 4),
    )


def build_eval_report(
    *,
    config_name: str,
    via_api: bool,
    items: Sequence[EvalItemResult],
    created_at: str | None = None,
) -> EvalReport:
    """Aggregate per-item results into an EvalReport with category breakdown."""
    retrieval_computed = not via_api
    latencies = sorted(it.latency_ms for it in items)
    by_cat_groups: dict[str, list[EvalItemResult]] = {}
    for item in items:
        by_cat_groups.setdefault(item.category, []).append(item)

    by_category = {
        cat: _summarize_group(group, retrieval_computed=retrieval_computed)
        for cat, group in sorted(by_cat_groups.items())
    }
    overall = _summarize_group(items, retrieval_computed=retrieval_computed)

    return EvalReport(
        config_name=config_name,
        via_api=via_api,
        retrieval_metrics_computed=retrieval_computed,
        created_at=created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        total_items=len(items),
        p50_latency_ms=round(_percentile(latencies, 50.0), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        overall=overall,
        by_category=by_category,
        items=list(items),
    )


def _fmt_metric(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "N/A"


def render_summary_markdown(report: EvalReport) -> str:
    """Render an EvalReport as a readable Markdown summary table."""
    mode_label = "via_api (POST /query)" if report.via_api else "in_process (build_pipeline)"
    lines = [
        f"# Evaluation Summary — `{report.config_name}`",
        "",
        f"- **Created (UTC):** {report.created_at}",
        f"- **Mode:** {mode_label}",
        f"- **Total Items:** {report.total_items}",
        f"- **Latency (p50 / p95):** {report.p50_latency_ms:.1f} ms / {report.p95_latency_ms:.1f} ms",
    ]
    if not report.retrieval_metrics_computed:
        lines.append(
            "- **Retrieval Metrics Note:** Retrieval metrics (`hit_rate@5`, `MRR`, `recall@5`) "
            "were not computed because this run executed in `--via-api` mode."
        )

    lines.extend(
        [
            "",
            "| Category | N | Hit@5 | MRR | Recall@5 | Faithfulness | Relevancy | Refusal Acc | Refusal Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for cat, stats in report.by_category.items():
        lines.append(
            f"| {cat} | {stats.count} | {_fmt_metric(stats.hit_rate_at_5)} | "
            f"{_fmt_metric(stats.mrr)} | {_fmt_metric(stats.recall_at_5)} | "
            f"{stats.faithfulness:.3f} | {stats.relevancy:.3f} | "
            f"{stats.refusal_accuracy:.3f} | {stats.refusal_rate:.3f} |"
        )

    ov = report.overall
    lines.append(
        f"| **OVERALL** | **{ov.count}** | **{_fmt_metric(ov.hit_rate_at_5)}** | "
        f"**{_fmt_metric(ov.mrr)}** | **{_fmt_metric(ov.recall_at_5)}** | "
        f"**{ov.faithfulness:.3f}** | **{ov.relevancy:.3f}** | "
        f"**{ov.refusal_accuracy:.3f}** | **{ov.refusal_rate:.3f}** |"
    )
    lines.append("")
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


def _load_partial_results(partial_path: Path) -> list[EvalItemResult]:
    results: list[EvalItemResult] = []
    if not partial_path.is_file():
        return results
    with partial_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            results.append(EvalItemResult.model_validate_json(stripped))
    return results


def run_evaluation(
    *,
    config_name: str = "dense_only",
    limit: int | None = None,
    resume: bool = False,
    via_api: bool = False,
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
    """Run sequential evaluation with incremental checkpointing and write JSON + summary."""
    cfg = corpus_config if corpus_config is not None else load_corpus_config()
    resolved_golden = golden_path if golden_path is not None else cfg.golden_dir / "golden.jsonl"
    items = load_golden_items(resolved_golden)
    if limit is not None:
        items = items[:limit]

    chunks_by_id = load_chunks_index(chunks_path)
    active_judge = judge if judge is not None else JudgeClient(delay_seconds=judge_delay)

    results_dir.mkdir(parents=True, exist_ok=True)
    partial_path: Path | None = _find_latest_partial(results_dir, config_name) if resume else None
    if partial_path is not None:
        completed_results = _load_partial_results(partial_path)
        stem = partial_path.name.removesuffix(".partial.jsonl")
    else:
        completed_results = []
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = f"{config_name}_{stamp}"
        partial_path = results_dir / f"{stem}.partial.jsonl"

    done_ids = {res.id for res in completed_results}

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
            else build_pipeline(config_name=config_name, corpus_config=cfg)
        )

    try:
        with partial_path.open("a", encoding="utf-8") as partial_handle:
            for item in items:
                if item.id in done_ids:
                    continue

                if via_api:
                    assert api_client is not None
                    response = api_client.query(item.question, item.role)
                    retrieved_sources: list[str] = []
                    hr_val = mrr_val = rec_val = None
                else:
                    assert active_pipeline is not None
                    allowed_levels = active_pipeline.corpus_config.roles[item.role]
                    retrieved = active_pipeline.retriever(
                        item.question, TOP_K, allowed_levels
                    )
                    retrieved_sources = [r.chunk.source for r in retrieved]
                    hr_val = hit_rate_at_k(retrieved_sources, item.expected_sources, TOP_K)
                    mrr_val = MRR(retrieved_sources, item.expected_sources)
                    rec_val = recall_at_k(retrieved_sources, item.expected_sources, TOP_K)

                    internal_req = QueryRequest.model_validate(
                        {"question": item.question, "role": item.role},
                        context={"corpus_config": active_pipeline.corpus_config},
                    )
                    response = answer_question(
                        internal_req,
                        corpus_config=active_pipeline.corpus_config,
                        retriever=lambda _q, _k, _lvls, _ret=retrieved: _ret,
                        llm=active_pipeline.llm,
                        k=TOP_K,
                    )

                cited_full_texts = _resolve_cited_full_texts(response, chunks_by_id)
                expect_refusal = item.category in REFUSAL_EXPECTED_CATEGORIES

                faithfulness = active_judge.judge_faithfulness(
                    item.question, response.answer, cited_full_texts
                )
                relevancy = active_judge.judge_relevancy(item.question, response.answer)
                refusal_acc = active_judge.judge_refusal(
                    item.question,
                    response.answer,
                    refused=response.refused,
                    expect_refusal=expect_refusal,
                )

                result = EvalItemResult(
                    id=item.id,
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
                    faithfulness=faithfulness,
                    relevancy=relevancy,
                    refusal_accuracy=refusal_acc,
                    latency_ms=response.latency_ms,
                    trace_id=response.trace_id,
                )
                partial_handle.write(result.model_dump_json() + "\n")
                partial_handle.flush()
                completed_results.append(result)
                done_ids.add(result.id)
    finally:
        if api_client is not None:
            api_client.close()

    report = build_eval_report(
        config_name=config_name,
        via_api=via_api,
        items=completed_results,
    )

    json_path = results_dir / f"{stem}.json"
    summary_path = results_dir / f"{stem}_summary.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    summary_path.write_text(render_summary_markdown(report), encoding="utf-8")
    return report, json_path, summary_path


def compare_reports(result_paths: Sequence[Path]) -> str:
    """Render a side-by-side Markdown comparison table for two or more EvalReport JSON files."""
    if len(result_paths) < 2:
        raise ValueError("compare requires at least two result JSON files.")

    reports: list[tuple[str, EvalReport]] = []
    for path in result_paths:
        report = EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
        reports.append((path.stem, report))

    lines = [
        "| Run | Config | Mode | N | Hit@5 | MRR | Recall@5 | Faithfulness | Relevancy | Refusal Acc | p50 ms | p95 ms |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, rep in reports:
        ov = rep.overall
        mode = "via_api" if rep.via_api else "in_process"
        lines.append(
            f"| {label} | {rep.config_name} | {mode} | {rep.total_items} | "
            f"{_fmt_metric(ov.hit_rate_at_5)} | {_fmt_metric(ov.mrr)} | "
            f"{_fmt_metric(ov.recall_at_5)} | {ov.faithfulness:.3f} | "
            f"{ov.relevancy:.3f} | {ov.refusal_accuracy:.3f} | "
            f"{rep.p50_latency_ms:.1f} | {rep.p95_latency_ms:.1f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running evaluations or comparing result files."""
    args_list = list(argv) if argv is not None else sys.argv[1:]

    if args_list and args_list[0] == "compare":
        cmp_parser = argparse.ArgumentParser(prog="python -m src.eval.runner compare")
        cmp_parser.add_argument("files", nargs="+", type=Path, help="Result JSON files to compare.")
        cmp_args = cmp_parser.parse_args(args_list[1:])
        print(compare_reports(cmp_args.files))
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
        "--resume",
        action="store_true",
        help="Resume from the latest .partial.jsonl file for this config.",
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
    report, json_path, summary_path = run_evaluation(
        config_name=parsed.config,
        limit=parsed.limit,
        resume=parsed.resume,
        via_api=parsed.via_api,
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
