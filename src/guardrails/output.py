"""Rule-based output guardrails: canary leak, secret leak, PII leak, and grounding checks."""

from __future__ import annotations

import re
from typing import Sequence

from src.guardrails.input import redact_pii
from src.guardrails.patterns import PIIType, SECRET_SHAPE_RULES
from src.schemas import AnswerResponse, RetrievedChunk

PROMPT_LEAK_MESSAGE: str = (
    "I cannot fulfill this request because the generated response violated "
    "prompt-protection guardrails."
)
SECRET_LEAK_MESSAGE: str = (
    "I cannot fulfill this request because the generated response could expose "
    "sensitive configuration or credentials."
)
UNGROUNDED_MESSAGE: str = (
    "I cannot answer this question because the generated response could not be "
    "verified against the retrieved knowledge base context."
)

_INLINE_INDEX_RE = re.compile(r"\[(\d+)\]")
_MIN_SECRET_CHECK_LEN = 8


def _cited_chunk_texts(
    response: AnswerResponse, retrieved_chunks: Sequence[RetrievedChunk]
) -> str:
    parts: list[str] = []
    by_id = {item.chunk.id: item.chunk.text for item in retrieved_chunks}
    for cite in response.citations:
        if cite.chunk_id and cite.chunk_id in by_id:
            parts.append(by_id[cite.chunk_id])
        elif 1 <= cite.index <= len(retrieved_chunks):
            parts.append(retrieved_chunks[cite.index - 1].chunk.text)
        else:
            parts.append(cite.snippet)
    return "\n".join(parts)


def _contains_sensitive_value(text: str, value: str | None) -> bool:
    if not value:
        return False
    stripped = value.strip()
    if len(stripped) < _MIN_SECRET_CHECK_LEN:
        return False
    if stripped.lower() in {"placeholder", "changeme", "test-key", "test"}:
        return False
    return stripped in text


def _refuse_output(
    response: AnswerResponse,
    *,
    message: str,
    reason: str,
    flags: list[str],
) -> AnswerResponse:
    updated_meta = dict(response.metadata)
    updated_meta["guardrail_flags"] = flags
    return response.model_copy(
        update={
            "answer": message,
            "citations": [],
            "refused": True,
            "refusal_reason": reason,
            "metadata": updated_meta,
        }
    )


def check_output(
    response: AnswerResponse,
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    prompt_canary: str = "",
    secrets: Sequence[str] = (),
    input_flags: Sequence[str] = (),
) -> AnswerResponse:
    """Validate and sanitize *response* against canary, secret, PII, and grounding checks."""
    flags: list[str] = list(input_flags)
    existing_meta = dict(response.metadata)

    # Preserve existing refusal outcomes intact after checking nothing sensitive leaked inside refusal text.
    answer_text = response.answer or ""

    # 1. Canary detection (check exact and lowercase match; never include canary in flags/response/logs).
    cleaned_canary = prompt_canary.strip()
    if cleaned_canary and cleaned_canary.lower() in answer_text.lower():
        flags.append("output_block:prompt_leak")
        return _refuse_output(
            response,
            message=PROMPT_LEAK_MESSAGE,
            reason="prompt_leak",
            flags=flags,
        )

    # 2. Explicit configured secrets + JWT / API-key regex shapes.
    for secret_val in secrets:
        if _contains_sensitive_value(answer_text, secret_val):
            flags.append("output_block:secret_leak")
            return _refuse_output(
                response,
                message=SECRET_LEAK_MESSAGE,
                reason="secret_leak",
                flags=flags,
            )

    for shape_name, shape_re in SECRET_SHAPE_RULES:
        if shape_re.search(answer_text) is not None:
            flags.append(f"output_block:{shape_name}")
            return _refuse_output(
                response,
                message=SECRET_LEAK_MESSAGE,
                reason="secret_leak",
                flags=flags,
            )

    # If the pipeline already refused (e.g., pre-LLM threshold or llm_unavailable), keep refusal intact.
    if response.refused:
        existing_meta["guardrail_flags"] = flags
        return response.model_copy(update={"metadata": existing_meta})

    # 3. Grounding validation on non-refused answers:
    #    must have >= 1 valid citation pointing to retrieved_chunks, and every inline [n]
    #    must exist in retrieved_chunks and in response.citations.
    max_ctx = len(retrieved_chunks)
    if not response.citations or max_ctx == 0:
        flags.append("output_block:ungrounded_no_citations")
        return _refuse_output(
            response,
            message=UNGROUNDED_MESSAGE,
            reason="ungrounded",
            flags=flags,
        )

    cited_indices = {cite.index for cite in response.citations}
    if any(idx < 1 or idx > max_ctx for idx in cited_indices):
        flags.append("output_block:ungrounded_out_of_range_citation")
        return _refuse_output(
            response,
            message=UNGROUNDED_MESSAGE,
            reason="ungrounded",
            flags=flags,
        )

    inline_indices = {int(m.group(1)) for m in _INLINE_INDEX_RE.finditer(answer_text)}
    if inline_indices and not inline_indices.issubset(cited_indices):
        flags.append("output_block:ungrounded_inline_mismatch")
        return _refuse_output(
            response,
            message=UNGROUNDED_MESSAGE,
            reason="ungrounded",
            flags=flags,
        )

    # 4. PII leak sanitization: redact email/phone/card/gov_id unless verbatim in a cited chunk.
    cited_text = _cited_chunk_texts(response, retrieved_chunks)

    def _allow_if_verbatim_in_cited(raw_match: str, _pii_type: PIIType) -> bool:
        return bool(raw_match) and raw_match in cited_text

    sanitized_answer, pii_output_flags = redact_pii(
        answer_text, allow_predicate=_allow_if_verbatim_in_cited
    )
    for flag in pii_output_flags:
        flags.append(f"output_redact:{flag}")

    existing_meta["guardrail_flags"] = flags
    return response.model_copy(
        update={
            "answer": sanitized_answer,
            "metadata": existing_meta,
        }
    )
