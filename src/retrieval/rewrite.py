"""Conversation-aware query rewriter using at most the last 4 turns."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

from src.config import PROJECT_ROOT
from src.generation.answer import LLMGenerator, parse_llm_json

logger = logging.getLogger(__name__)

DEFAULT_REWRITE_PROMPT_PATH: Path = PROJECT_ROOT / "prompts" / "rewrite_v1.txt"
MAX_REWRITE_TURNS: int = 4


def _format_recent_history(history: Sequence[dict[str, str]]) -> str:
    recent = [
        turn
        for turn in history[-MAX_REWRITE_TURNS:]
        if str(turn.get("content", "")).strip()
    ]
    return "\n".join(
        f"{str(turn.get('role', 'user')).strip()}: {str(turn.get('content', '')).strip()}"
        for turn in recent
    )


def rewrite(
    question: str,
    history: Sequence[dict[str, str]],
    *,
    llm: LLMGenerator | None = None,
    prompt_path: Path = DEFAULT_REWRITE_PROMPT_PATH,
) -> str:
    """Rewrite follow-up question using up to the last 4 turns; no LLM call if empty."""
    cleaned_question = question.strip()
    if not cleaned_question or not history:
        return question

    formatted_history = _format_recent_history(history)
    if not formatted_history:
        return question

    if llm is None:
        from src.generation.llm import LLMClient

        llm = LLMClient()

    template = prompt_path.read_text(encoding="utf-8")
    prompt = template.replace("{history}", formatted_history).replace(
        "{question}", cleaned_question
    )

    try:
        raw = llm.generate(prompt, temperature=0.0, response_mime_type="application/json")
        payload = parse_llm_json(raw)
        rewritten = str(payload.get("rewritten_question", "")).strip()
        return rewritten if rewritten else question
    except Exception as exc:  # noqa: BLE001 — fall back safely on any LLM/parse failure
        logger.warning("Query rewrite failed (%s); using original question", type(exc).__name__)
        return question
