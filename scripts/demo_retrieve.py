"""CLI demo script for RBAC-scoped dense retrieval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import load_corpus_config
from src.retrieval.dense import retrieve
from src.schemas import QueryRequest


def main() -> int:
    """Validate role against corpus.yaml, retrieve top 5 chunks, and print them."""
    parser = argparse.ArgumentParser(description="Demo dense retrieval with role RBAC.")
    parser.add_argument("--question", required=True, help="User query text.")
    parser.add_argument("--role", required=True, help="Role defined in corpus.yaml.")
    parser.add_argument("-k", type=int, default=5, help="Number of results to return.")
    args = parser.parse_args()

    corpus_config = load_corpus_config()
    request = QueryRequest.model_validate(
        {"question": args.question, "role": args.role},
        context={"corpus_config": corpus_config},
    )
    allowed_levels = corpus_config.roles[request.role]
    results = retrieve(request.question, k=args.k, allowed_levels=allowed_levels)

    print(f"Question      : {request.question}")
    print(f"Role          : {request.role} -> allowed_levels={allowed_levels}")
    print(f"Results count : {len(results)}")
    for idx, item in enumerate(results, start=1):
        snippet = " ".join(item.chunk.text.split())[:220]
        print(
            f"{idx}. score={item.score:.4f} | access={item.chunk.access_level} | "
            f"source={item.chunk.source} | section={item.chunk.section or '<none>'}\n"
            f"   snippet: {snippet}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
