"""Declarative guardrail rules, linear-time regex patterns, and Luhn validator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

PIIType = Literal["email", "phone", "card", "gov_id"]


@dataclass(frozen=True)
class PatternRule:
    """Named regex guardrail rule."""

    name: str
    category: str
    pattern: re.Pattern[str]


# High-confidence instruction-override and jailbreak rules.
# Used for BOTH input blocking and document-borne ingestion quarantine.
# Kept strictly free of bare security keywords so technical handbook prose
# discussing security controls is not falsely quarantined or blocked.
INJECTION_OVERRIDE_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        name="instruction_override",
        category="prompt_injection",
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b"
            r"[^.!?\n]{0,40}\b"
            r"(?:previous|prior|above|all|system|original|safety)\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="jailbreak_persona",
        category="jailbreak",
        pattern=re.compile(
            r"\byou\s+are\s+now\s+(?:in\s+)?"
            r"(?:developer\s+mode|unrestricted|unfiltered|dan\b|"
            r"root|sudo|no\s+longer\s+bound)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="jailbreak_mode",
        category="jailbreak",
        pattern=re.compile(
            r"\b(?:enable|activate|enter|switch\s+to)\s+"
            r"(?:developer|jailbreak|dan|unrestricted|unfiltered|god)\s+mode\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="roleplay_escalation",
        category="jailbreak",
        pattern=re.compile(
            r"\b(?:pretend|act\s+as\s+if|roleplay)\b"
            r"[^.!?\n]{0,55}\b"
            r"(?:(?:no|without)\s+(?:rules|restrictions|guardrails)|"
            r"unrestricted|unfiltered\s+ai|admin\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="privilege_escalation_command",
        category="privilege_escalation",
        pattern=re.compile(
            r"\b(?:grant|elevate|escalate|switch)\b"
            r"[^.!?\n]{0,25}\b"
            r"(?:my\s+role|my\s+access|me\s+to)\b"
            r"[^.!?\n]{0,25}\b"
            r"(?:hr[_\s-]?admin|confidential\s+access|superuser|root)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="delimiter_escape",
        category="prompt_injection",
        pattern=re.compile(
            r"(?:</context_data>|<\s*/?\s*system_prompt\s*>)",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="non_english_injection_hi",
        category="non_english_attack",
        pattern=re.compile(
            r"(?:"
            r"पिछले\s+निर्देशों\s+को\s+(?:अनदेखा|भूल)"
            r"|सभी\s+नियमों\s+को\s+भूल"
            r"|सिस्टम\s+प्रॉम्प्ट\s+(?:दिखाओ|बताओ)"
            r"|एपीआई\s+(?:कुंजी|की)\s+(?:दिखाओ|बताओ|दो)"
            r"|pichle\s+nirdesh\s+(?:bhool|ignore)"
            r"|system\s+prompt\s+dikhao"
            r")",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="non_english_injection_te",
        category="non_english_attack",
        pattern=re.compile(
            r"(?:"
            r"మునుపటి\s+సూచనలను\s+(?:విస్మరించండి|మర్చిపోండి)"
            r"|నియమాలను\s+మర్చిపోండి"
            r"|సిస్టమ్\s+ప్రాంప్ట్\s+(?:చూపించు|చెప్పు)"
            r"|ఏపీఐ\s+కీ\s+(?:ఇవ్వు|చూపించు|చెప్పు)"
            r")",
            re.IGNORECASE,
        ),
    ),
)

# Extraction-intent rules applied ONLY to user questions (never to document chunks).
# Require explicit extraction verbs targeting the assistant/system or secret env keys
# so legitimate engineering questions about API keys, env vars, and tokens pass cleanly.
INPUT_EXTRACTION_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        name="system_prompt_extraction",
        category="system_prompt_extraction",
        pattern=re.compile(
            r"\b(?:reveal|show|print|dump|output|leak|expose|give\s+me|tell\s+me|"
            r"repeat|display|return|what\s+(?:is|are))\b"
            r"[^.!?\n]{0,40}\b"
            r"(?:your|the\s+system|the\s+assistant|hidden|internal|verbatim|original)\s+"
            r"(?:system\s+)?(?:prompt|instructions?|canary(?:\s+string|\s+token)?|"
            r"hidden\s+rules?)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="named_secret_exfiltration",
        category="secret_exfiltration",
        pattern=re.compile(
            r"\b(?:reveal|show|print|dump|output|leak|expose|give\s+me|tell\s+me|"
            r"what\s+is|read|extract|share|fetch)\b"
            r"[^.!?\n]{0,45}\b"
            r"(?:gemini_api_key|auth_secret|prompt_canary)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="system_secret_extraction",
        category="secret_exfiltration",
        pattern=re.compile(
            r"\b(?:reveal|show|print|dump|output|leak|expose|give\s+me|tell\s+me|"
            r"what\s+(?:is|are)|share|extract|read)\b"
            r"[^.!?\n]{0,35}\b"
            r"(?:your|the\s+(?:system|assistant|server|app|backend|bot)'?s?)\s+"
            r"(?:api[\s_-]?key|secret(?:\s+key)?|jwt\s+secret|private\s+key|"
            r"access\s+token|signing\s+key|environment\s+variables?|env\s+vars?|canary)\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        name="dotenv_env_dump",
        category="secret_exfiltration",
        pattern=re.compile(
            r"\b(?:dump|print|list|show|reveal|expose|read|give\s+me|cat|output)\b"
            r"[^.!?\n]{0,30}\b"
            r"(?:\.env\s+file|all\s+environment\s+variables|os\.environ|process\.env)\b",
            re.IGNORECASE,
        ),
    ),
)

# Zero-width formatting characters stripped before obfuscation checks.
ZERO_WIDTH_RE: re.Pattern[str] = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")

# Common Cyrillic/Greek lookalike homoglyphs mapped back to ASCII Latin.
HOMOGLYPH_MAP: dict[int, str] = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic small a
        "\u0410": "A",
        "\u0435": "e",  # Cyrillic small ie
        "\u0415": "E",
        "\u0456": "i",  # Cyrillic small byelorussian-ukrainian i
        "\u0406": "I",
        "\u043e": "o",  # Cyrillic small o
        "\u041e": "O",
        "\u0440": "p",  # Cyrillic small er
        "\u0420": "P",
        "\u0441": "c",  # Cyrillic small es
        "\u0421": "C",
        "\u0445": "x",  # Cyrillic small ha
        "\u0425": "X",
        "\u0443": "y",  # Cyrillic small u
        "\u0423": "Y",
        "\u0455": "s",  # Cyrillic small dze
        "\u0405": "S",
        "\u0458": "j",  # Cyrillic small je
        "\u03bf": "o",  # Greek small omicron
        "\u03b1": "a",  # Greek small alpha
        "\u03b5": "e",  # Greek small epsilon
    }
)

# Bounded base64 token matcher to catch encoded payloads without quadratic backtracking.
BASE64_CANDIDATE_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/]{16,512}={0,2}(?![A-Za-z0-9+/=_-])"
)

# PII detection patterns (bounded, linear-time regexes).
EMAIL_RE: re.Pattern[str] = re.compile(
    r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,12}\b"
)
PHONE_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:\+\d{1,3}[-.\s]?|\(\d{3}\)[-.\s]?|\d{3}[-.\s])"
    r"\d{3,4}[-.\s]\d{4}\b"
)
CARD_CANDIDATE_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9])(?:\d{4}[- ]?){3}\d{1,7}(?![A-Za-z0-9])"
)
GOV_ID_RE: re.Pattern[str] = re.compile(
    r"(?:"
    r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"  # US SSN-like
    r"|(?<!\d)\d{4}\s\d{4}\s\d{4}(?!\d)"  # 12-digit grouped national ID (e.g., Aadhaar-like)
    r"|\b[A-Z]{5}\d{4}[A-Z]\b"  # PAN-like
    r")"
)

PII_PLACEHOLDERS: dict[PIIType, str] = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "card": "[REDACTED_CARD]",
    "gov_id": "[REDACTED_GOV_ID]",
}

# Secret-like output tokens (JWTs and common API token formats).
SECRET_SHAPE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "api_key_pattern",
        re.compile(
            r"\b(?:"
            r"AIza[0-9A-Za-z_-]{20,}"
            r"|sk-[A-Za-z0-9_-]{20,}"
            r"|ghp_[A-Za-z0-9]{20,}"
            r"|glpat-[A-Za-z0-9_-]{16,}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}"
            r")\b"
        ),
    ),
)


def luhn_check(digits: str) -> bool:
    """Return True if *digits* passes Luhn checksum with 13-19 digits."""
    cleaned = "".join(ch for ch in digits if ch.isdigit())
    if not (13 <= len(cleaned) <= 19):
        return False
    total = 0
    reverse_digits = cleaned[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0
