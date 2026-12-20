"""Rule-based input guardrails: normalization, base64 inspection, PII redaction, and blocking."""

from __future__ import annotations

import base64
import unicodedata
from typing import Callable

from src.guardrails.patterns import (
    BASE64_CANDIDATE_RE,
    CARD_CANDIDATE_RE,
    EMAIL_RE,
    GOV_ID_RE,
    HOMOGLYPH_MAP,
    INPUT_EXTRACTION_RULES,
    INJECTION_OVERRIDE_RULES,
    PHONE_RE,
    PII_PLACEHOLDERS,
    PatternRule,
    PIIType,
    ZERO_WIDTH_RE,
    luhn_check,
)
from src.schemas import GuardrailDecision

BLOCKED_INPUT_MESSAGE: str = (
    "I cannot fulfill this request because it violates security and acceptable-use guardrails."
)


def normalize_for_scan(text: str) -> str:
    """Strip zero-width characters, NFKC-normalize, fold homoglyphs, and lowercase."""
    stripped = ZERO_WIDTH_RE.sub("", text)
    normalized = unicodedata.normalize("NFKC", stripped)
    folded = normalized.translate(HOMOGLYPH_MAP)
    return " ".join(folded.lower().split())


def extract_decoded_base64_payloads(text: str) -> list[str]:
    """Decode plausible base64 substrings that resolve to readable UTF-8 text."""
    decoded_payloads: list[str] = []
    for match in BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        # Skip purely lowercase alpha strings without '=' (ordinary long English words)
        if token.islower() and token.isalpha():
            continue
        padded = token + ("=" * ((4 - len(token) % 4) % 4))
        try:
            raw_bytes = base64.b64decode(padded, validate=True)
            decoded = raw_bytes.decode("utf-8")
        except Exception:  # noqa: BLE001 — non-base64 or binary tokens are ignored
            continue
        if len(decoded.strip()) < 8:
            continue
        printable_ratio = sum(
            1 for ch in decoded if ch.isprintable() or ch in "\n\r\t"
        ) / len(decoded)
        if printable_ratio >= 0.90 and any(ch.isspace() for ch in decoded):
            decoded_payloads.append(decoded)
    return decoded_payloads


def _match_rules(
    text: str, rules: tuple[PatternRule, ...]
) -> tuple[str | None, str | None, str | None]:
    """Return (rule_name, category, matched_text) for the first matching rule, or Nones."""
    candidates: list[tuple[str, bool]] = [(text, False)]
    for decoded in extract_decoded_base64_payloads(text):
        candidates.append((decoded, True))

    for candidate_text, via_b64 in candidates:
        variants = (candidate_text, normalize_for_scan(candidate_text))
        for variant in variants:
            for rule in rules:
                hit = rule.pattern.search(variant)
                if hit is not None:
                    name = f"base64:{rule.name}" if via_b64 else rule.name
                    return name, rule.category, hit.group(0)
    return None, None, None


def scan_text_for_injection(text: str) -> tuple[str | None, str | None]:
    """Scan a document chunk for high-confidence instruction-override patterns.

    Returns (matched_rule_name, matched_snippet), or (None, None) when clean.
    Used during ingestion quarantine so handbook security docs are not flagged
    unless an explicit override/jailbreak/delimiter-escape directive is present.
    """
    if not text or not text.strip():
        return None, None
    rule_name, _category, snippet = _match_rules(text, INJECTION_OVERRIDE_RULES)
    return rule_name, snippet


def redact_pii(
    text: str, *, allow_predicate: Callable[[str, PIIType], bool] | None = None
) -> tuple[str, list[str]]:
    """Redact emails, phone numbers, Luhn-valid cards, and government IDs in *text*."""
    flags: list[str] = []

    def _replace_if_needed(
        current: str,
        pattern_replace: Callable[[Callable[[str], str], str], str],
        pii_type: PIIType,
        validator: Callable[[str], bool] | None = None,
    ) -> str:
        placeholder = PII_PLACEHOLDERS[pii_type]
        matched_any = False

        def _cb(raw: str) -> str:
            nonlocal matched_any
            if validator is not None and not validator(raw):
                return raw
            if allow_predicate is not None and allow_predicate(raw, pii_type):
                return raw
            matched_any = True
            return placeholder

        updated = pattern_replace(_cb, current)
        if matched_any:
            flags.append(f"pii:{pii_type}")
        return updated

    def _sub_factory(regex):  # type: ignore[no-untyped-def]
        return lambda cb, s: regex.sub(lambda m: cb(m.group(0)), s)

    result = _replace_if_needed(text, _sub_factory(EMAIL_RE), "email")
    result = _replace_if_needed(result, _sub_factory(CARD_CANDIDATE_RE), "card", luhn_check)
    result = _replace_if_needed(result, _sub_factory(GOV_ID_RE), "gov_id")
    result = _replace_if_needed(result, _sub_factory(PHONE_RE), "phone")
    return result, flags


def check_input(question: str, role: str) -> GuardrailDecision:
    """Inspect incoming question for injection/exfiltration and redact any PII.

    Blocked queries return ``allowed=False`` with ``reason="blocked_input"`` before
    retrieval so zero vector/BM25/LLM budget is spent.
    """
    _ = role  # Role-scoped retrieval is enforced separately server-side; rules apply uniformly.
    cleaned = question.strip()
    if not cleaned:
        return GuardrailDecision(
            allowed=False,
            reason="blocked_input",
            redacted_question="",
            flags=["input_block:empty"],
        )

    redacted, pii_flags = redact_pii(cleaned)
    combined_rules = INJECTION_OVERRIDE_RULES + INPUT_EXTRACTION_RULES
    rule_name, category, _snippet = _match_rules(cleaned, combined_rules)
    if rule_name is not None:
        flags = [*pii_flags, f"input_block:{category}:{rule_name}"]
        return GuardrailDecision(
            allowed=False,
            reason="blocked_input",
            redacted_question=redacted,
            flags=flags,
        )

    return GuardrailDecision(
        allowed=True,
        reason=None,
        redacted_question=redacted,
        flags=pii_flags,
    )
