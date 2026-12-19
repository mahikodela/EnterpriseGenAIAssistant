"""Generate 20 candidate golden Q&A pairs from random chunks using GEN_MODEL."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import PROJECT_ROOT, load_corpus_config, load_env_config
from src.generation.answer import LLMGenerator, parse_llm_json
from src.generation.llm import LLMClient
from src.schemas import CandidateQuestion, Chunk

DEFAULT_CHUNKS_PATH: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_PROMPT_PATH: Path = PROJECT_ROOT / "prompts" / "gen_candidate_question.txt"
DEFAULT_COUNT: int = 20
DEFAULT_SEED: int = 42


def load_chunks(chunks_path: Path = DEFAULT_CHUNKS_PATH) -> list[Chunk]:
    """Load all chunks from data/processed/chunks.jsonl."""
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    chunks: list[Chunk] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            chunks.append(Chunk.model_validate_json(stripped))
    return chunks


def sample_chunks(
    chunks: list[Chunk], *, count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED
) -> list[Chunk]:
    """Deterministically sample up to `count` substantive chunks."""
    eligible = [
        c
        for c in chunks
        if c.metadata.get("record_kind") != "summary" and len(c.text.split()) >= 12
    ]
    pool = eligible if len(eligible) >= count else chunks
    rng = random.Random(seed)
    return rng.sample(pool, min(count, len(pool)))


def build_candidate_prompt(
    chunk: Chunk, *, prompt_path: Path = DEFAULT_PROMPT_PATH
) -> str:
    """Populate the versioned candidate-question prompt template safely."""
    template = prompt_path.read_text(encoding="utf-8")
    return (
        template.replace("{source}", chunk.source)
        .replace("{doc_type}", chunk.doc_type)
        .replace("{chunk_text}", chunk.text)
    )


def generate_candidates(
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    prompt_path: Path = DEFAULT_PROMPT_PATH,
    output_path: Path | None = None,
    llm: LLMGenerator | None = None,
    gen_model: str | None = None,
) -> list[CandidateQuestion]:
    """Sample chunks, call GEN_MODEL via LLMClient, and write candidates.jsonl."""
    corpus_cfg = load_corpus_config()
    resolved_output = (
        output_path
        if output_path is not None
        else corpus_cfg.golden_dir / "candidates.jsonl"
    )
    resolved_model = gen_model if gen_model is not None else load_env_config().GEN_MODEL
    active_llm = llm if llm is not None else LLMClient()

    chunks = load_chunks(chunks_path)
    sampled = sample_chunks(chunks, count=count, seed=seed)

    candidates: list[CandidateQuestion] = []
    for idx, chunk in enumerate(sampled, start=1):
        prompt = build_candidate_prompt(chunk, prompt_path=prompt_path)
        raw = active_llm.generate(
            prompt,
            model=resolved_model,
            temperature=0.2,
            response_mime_type="application/json",
        )
        try:
            payload = parse_llm_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"[{idx}/{len(sampled)}] Skipped chunk {chunk.id} (invalid JSON: {exc})")
            continue

        raw_cat = str(payload.get("suggested_category", "factual")).strip()
        if raw_cat not in ("factual", "multi_doc", "structured"):
            raw_cat = "structured" if chunk.doc_type == "structured" else "factual"

        candidate = CandidateQuestion(
            chunk_id=chunk.id,
            question=str(payload.get("question", "")).strip(),
            reference_answer=str(payload.get("reference_answer", "")).strip(),
            expected_sources=[chunk.source],
            suggested_category=raw_cat,  # type: ignore[arg-type]
        )
        candidates.append(candidate)

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output.open("w", encoding="utf-8") as handle:
        for item in candidates:
            handle.write(item.model_dump_json() + "\n")

    return candidates


def main() -> int:
    """CLI entrypoint for candidate golden question generation."""
    parser = argparse.ArgumentParser(
        description="Generate candidate golden Q&A items from chunks.jsonl."
    )
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--output-path", type=Path, default=None)
    args = parser.parse_args()

    candidates = generate_candidates(
        count=args.count,
        seed=args.seed,
        chunks_path=args.chunks_path,
        output_path=args.output_path,
    )
    print(f"Generated {len(candidates)} candidate questions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
