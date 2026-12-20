"""LLM-as-judge evaluator combining faithfulness and relevancy into a single call."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Sequence

from src.config import PROJECT_ROOT, get_env_config
from src.generation.answer import LLMGenerator, parse_llm_json
from src.schemas import JudgeScore

PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"
COMBINED_PROMPT_PATH: Path = PROMPTS_DIR / "judge_combined.txt"
DEFAULT_JUDGE_DELAY_SECONDS: float = 2.0


def build_combined_prompt(
    question: str,
    answer: str,
    cited_contexts: Sequence[str],
    *,
    prompt_path: Path = COMBINED_PROMPT_PATH,
) -> str:
    """Render the combined faithfulness + relevancy prompt from prompts/judge_combined.txt."""
    joined_context = (
        "\n\n".join(cited_contexts)
        if cited_contexts
        else "(No cited context chunks provided.)"
    )
    template = prompt_path.read_text(encoding="utf-8")
    return (
        template.replace("{question}", question)
        .replace("{cited_context}", joined_context)
        .replace("{answer}", answer)
    )


def _parse_sub_score(obj: object, label: str) -> JudgeScore:
    if not isinstance(obj, dict):
        raise ValueError(f"Missing object for '{label}'")
    raw_score = obj.get("score")
    if isinstance(raw_score, bool) or raw_score is None:
        raise ValueError(f"Missing numeric 'score' for '{label}'")
    score = float(raw_score)
    if not (0.0 <= score <= 1.0):
        score = max(0.0, min(1.0, score))
    reason = str(obj.get("reason") or "").strip()
    return JudgeScore(score=score, reason=reason)


def parse_combined_judge_scores(raw_text: str) -> tuple[JudgeScore, JudgeScore]:
    """Parse combined faithfulness + relevancy JSON robustly; 0.0 on parse failure."""
    try:
        payload = parse_llm_json(raw_text)
        faithfulness = _parse_sub_score(payload.get("faithfulness"), "faithfulness")
        relevancy = _parse_sub_score(payload.get("relevancy"), "relevancy")
        return faithfulness, relevancy
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        failure = JudgeScore(score=0.0, reason=f"Parse failure: {exc}")
        return failure, failure


class JudgeClient:
    """Runs combined faithfulness + relevancy evaluation using JUDGE_MODEL."""

    def __init__(
        self,
        *,
        llm: LLMGenerator | None = None,
        judge_model: str | None = None,
        delay_seconds: float = DEFAULT_JUDGE_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        prompts_dir: Path = PROMPTS_DIR,
    ) -> None:
        env_cfg = get_env_config() if (llm is None or judge_model is None) else None
        if llm is None:
            from src.generation.llm import LLMClient

            llm = LLMClient(
                fallback_models=env_cfg.gen_model_fallbacks,  # type: ignore[union-attr]
                enable_backup_provider=True,
            )
        self._llm = llm
        if judge_model is not None:
            self._judge_model = judge_model
        elif env_cfg is not None and env_cfg.LLM_PROVIDER == "openai_compatible":
            self._judge_model = env_cfg.BACKUP_LLM_MODEL
        else:
            self._judge_model = env_cfg.JUDGE_MODEL  # type: ignore[union-attr]
        self._delay_seconds = max(0.0, delay_seconds)
        self._sleep = sleep_fn
        self._prompts_dir = prompts_dir
        self._called_before = False

    @property
    def judge_model(self) -> str:
        """Configured judge model name."""
        return self._judge_model

    @property
    def llm(self) -> LLMGenerator:
        """Underlying LLM generator used for judge calls."""
        return self._llm

    def build_prompt(
        self,
        question: str,
        answer: str,
        cited_contexts: Sequence[str],
    ) -> str:
        """Build the exact combined judge prompt string."""
        return build_combined_prompt(
            question,
            answer,
            cited_contexts,
            prompt_path=self._prompts_dir / "judge_combined.txt",
        )

    def judge_answer(
        self,
        question: str,
        answer: str,
        cited_contexts: Sequence[str],
    ) -> tuple[JudgeScore, JudgeScore]:
        """Score faithfulness and relevancy in a single LLM call."""
        prompt = self.build_prompt(question, answer, cited_contexts)
        if self._called_before and self._delay_seconds > 0.0:
            self._sleep(self._delay_seconds)
        self._called_before = True

        raw = self._llm.generate(
            prompt,
            model=self._judge_model,
            temperature=0.0,
            response_mime_type="application/json",
        )
        return parse_combined_judge_scores(raw)
