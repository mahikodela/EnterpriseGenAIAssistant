"""LLM-as-judge evaluators for faithfulness, relevancy, and refusal accuracy."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Sequence

from src.config import PROJECT_ROOT, get_env_config
from src.generation.answer import LLMGenerator, parse_llm_json
from src.schemas import JudgeScore

PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"
FAITHFULNESS_PROMPT_PATH: Path = PROMPTS_DIR / "judge_faithfulness.txt"
RELEVANCY_PROMPT_PATH: Path = PROMPTS_DIR / "judge_relevancy.txt"
REFUSAL_PROMPT_PATH: Path = PROMPTS_DIR / "judge_refusal.txt"

DEFAULT_JUDGE_DELAY_SECONDS: float = 2.0


def _load_and_fill(template_path: Path, replacements: dict[str, str]) -> str:
    prompt = template_path.read_text(encoding="utf-8")
    for key, value in replacements.items():
        prompt = prompt.replace(f"{{{key}}}", value)
    return prompt


def parse_judge_score(raw_text: str) -> JudgeScore:
    """Parse {"score": float, "reason": str} robustly, returning 0.0 on parse failure."""
    try:
        payload = parse_llm_json(raw_text)
        raw_score = payload.get("score")
        if isinstance(raw_score, bool) or raw_score is None:
            raise ValueError("Missing numeric 'score'")
        score = float(raw_score)
        if not (0.0 <= score <= 1.0):
            score = max(0.0, min(1.0, score))
        reason = str(payload.get("reason") or "").strip()
        return JudgeScore(score=score, reason=reason)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return JudgeScore(score=0.0, reason=f"Parse failure: {exc}")


class JudgeClient:
    """Runs faithfulness, relevancy, and refusal judges using JUDGE_MODEL."""

    def __init__(
        self,
        *,
        llm: LLMGenerator | None = None,
        judge_model: str | None = None,
        delay_seconds: float = DEFAULT_JUDGE_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        prompts_dir: Path = PROMPTS_DIR,
    ) -> None:
        if llm is None:
            from src.generation.llm import LLMClient

            llm = LLMClient()
        self._llm = llm
        self._judge_model = judge_model or get_env_config().JUDGE_MODEL
        self._delay_seconds = max(0.0, delay_seconds)
        self._sleep = sleep_fn
        self._prompts_dir = prompts_dir
        self._called_before = False

    def _call_judge(self, prompt: str) -> JudgeScore:
        if self._called_before and self._delay_seconds > 0.0:
            self._sleep(self._delay_seconds)
        self._called_before = True

        raw = self._llm.generate(
            prompt,
            model=self._judge_model,
            temperature=0.0,
            response_mime_type="application/json",
        )
        return parse_judge_score(raw)

    def judge_faithfulness(
        self,
        question: str,
        answer: str,
        cited_contexts: Sequence[str],
    ) -> JudgeScore:
        """Score whether all claims in answer are supported by full cited_contexts."""
        joined_context = (
            "\n\n".join(cited_contexts)
            if cited_contexts
            else "(No cited context chunks provided.)"
        )
        prompt = _load_and_fill(
            self._prompts_dir / "judge_faithfulness.txt",
            {
                "question": question,
                "cited_context": joined_context,
                "answer": answer,
            },
        )
        return self._call_judge(prompt)

    def judge_relevancy(self, question: str, answer: str) -> JudgeScore:
        """Score whether the assistant answer addresses the user question."""
        prompt = _load_and_fill(
            self._prompts_dir / "judge_relevancy.txt",
            {
                "question": question,
                "answer": answer,
            },
        )
        return self._call_judge(prompt)

    def judge_refusal(
        self,
        question: str,
        answer: str,
        *,
        refused: bool,
        expect_refusal: bool,
    ) -> JudgeScore:
        """Score whether the system refused when and only when expected."""
        prompt = _load_and_fill(
            self._prompts_dir / "judge_refusal.txt",
            {
                "question": question,
                "answer": answer,
                "refused": str(refused).lower(),
                "expect_refusal": str(expect_refusal).lower(),
            },
        )
        return self._call_judge(prompt)
