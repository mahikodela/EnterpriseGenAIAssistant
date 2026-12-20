"""Calibrate refusal_score_threshold using retrieval-only top dense cosine scores.

Prints score distributions (min, median, max) for answerable items versus items
with expect_refusal=True across pipeline configs and suggests a threshold between
them. Print-only; never modifies corpus.yaml.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import SUPPORTED_PIPELINE_CONFIGS, build_pipeline
from src.config import load_corpus_config
from src.eval.runner import load_golden_items
from src.generation.answer import _extract_dense_gate_score
from src.retrieval.bm25 import BM25Index
from src.retrieval.rerank import Reranker
from src.store.vectorstore import VectorStore


def _dist_stats(values: Sequence[float]) -> tuple[int, float | None, float | None, float | None]:
    if not values:
        return 0, None, None, None
    return (
        len(values),
        round(min(values), 4),
        round(float(statistics.median(values)), 4),
        round(max(values), 4),
    )


def _fmt_stats(stats: tuple[int, float | None, float | None, float | None]) -> str:
    n, mn, md, mx = stats
    if n == 0 or mn is None or md is None or mx is None:
        return "n=0"
    return f"n={n}, min={mn:.4f}, median={md:.4f}, max={mx:.4f}"


def _suggest_threshold(
    answerable_scores: Sequence[float],
    refusal_scores: Sequence[float],
) -> tuple[float | None, str]:
    if not answerable_scores or not refusal_scores:
        return None, "insufficient items in one or both groups"
    ans_min = min(answerable_scores)
    ref_max = max(refusal_scores)
    if ref_max < ans_min:
        mid = round((ref_max + ans_min) / 2.0, 4)
        return mid, f"clean separation gap [{ref_max:.4f}, {ans_min:.4f}]"
    ans_med = float(statistics.median(answerable_scores))
    ref_med = float(statistics.median(refusal_scores))
    mid = round((ans_med + ref_med) / 2.0, 4)
    return mid, f"groups overlap (ref_max={ref_max:.4f} >= ans_min={ans_min:.4f}); midpoint of medians"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Suggest a dense cosine refusal_score_threshold from retrieval-only runs."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=list(SUPPORTED_PIPELINE_CONFIGS),
        choices=list(SUPPORTED_PIPELINE_CONFIGS),
        help="Pipeline configs to evaluate (default: all four).",
    )
    parser.add_argument(
        "--golden-path",
        type=Path,
        default=None,
        help="Optional path to golden.jsonl (defaults to corpus golden_dir).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_corpus_config()
    golden_path = args.golden_path or (cfg.golden_dir / "golden.jsonl")
    items = load_golden_items(golden_path)

    store = VectorStore()
    bm25 = BM25Index()
    reranker = Reranker()

    print(f"Current corpus.yaml refusal_score_threshold: {cfg.refusal_score_threshold:.4f}")
    print(f"Golden set: {golden_path} ({len(items)} items)")
    print()

    for config_name in args.configs:
        pipeline = build_pipeline(
            config_name=config_name,
            corpus_config=cfg,
            vector_store=store,
            bm25_index=bm25,
            reranker=reranker,
            skip_llm=True,
            skip_auth=True,
        )

        ans_all_scores: list[float] = []
        ans_with_expected_scores: list[float] = []
        refusal_scores: list[float] = []

        for item in items:
            out = pipeline.retrieve_with_stages(
                item.question,
                role=item.role,
                history=item.history,
                k=5,
            )
            dense_top = _extract_dense_gate_score(out.results)
            if item.expect_refusal:
                refusal_scores.append(dense_top)
            else:
                ans_all_scores.append(dense_top)
                if item.expected_sources:
                    ans_with_expected_scores.append(dense_top)

        primary_answerable = ans_with_expected_scores or ans_all_scores
        suggested, note = _suggest_threshold(primary_answerable, refusal_scores)

        print(f"[{config_name}]")
        print(
            "  Answerable (expect_refusal=False, expected_sources>0): "
            + _fmt_stats(_dist_stats(ans_with_expected_scores))
        )
        print(
            "  All expect_refusal=False (incl. access_control)    : "
            + _fmt_stats(_dist_stats(ans_all_scores))
        )
        print(
            "  Refusal expected (expect_refusal=True)             : "
            + _fmt_stats(_dist_stats(refusal_scores))
        )
        if suggested is not None:
            print(f"  Suggested threshold: {suggested:.4f} ({note})")
        else:
            print(f"  Suggested threshold: N/A ({note})")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
