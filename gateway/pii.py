"""PII detection and reversible redaction.

Before a prompt leaves your infrastructure, values such as emails, phone numbers, card numbers,
Aadhaar and PAN numbers, and API keys are replaced by typed placeholders (<EMAIL_1>). The
mapping stays inside the gateway, so the placeholders in the LLM's answer can be restored for
the caller without the provider ever seeing the raw values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PATTERNS: dict[str, re.Pattern[str]] = {
    # Order matters: more specific patterns first so digits are not claimed twice.
    "API_KEY": re.compile(
        r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|AIza[0-9A-Za-z_-]{35})\b"
    ),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    "AADHAAR": re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "PHONE": re.compile(r"(?<![\w+])(?:\+?\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?)?\d{3,5}[ -]?\d{3,5}[ -]?\d{0,4}\b"),
    "IP_ADDRESS": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
}


def luhn_valid(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _accept(kind: str, value: str) -> bool:
    digits = sum(c.isdigit() for c in value)
    if kind == "CREDIT_CARD":
        return luhn_valid(value)
    if kind == "PHONE":
        return 10 <= digits <= 13
    return True


@dataclass
class RedactionResult:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)  # placeholder -> original

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for placeholder in self.mapping:
            kind = placeholder.strip("<>").rsplit("_", 1)[0]
            out[kind] = out.get(kind, 0) + 1
        return out


def redact(
    text: str, enabled: set[str] | None = None, mapping: dict[str, str] | None = None
) -> RedactionResult:
    """Replace PII with placeholders. Pass the same `mapping` across several texts (for example
    every message in a conversation) to keep placeholders consistent between them."""
    mapping = {} if mapping is None else mapping
    reverse = {v: k for k, v in mapping.items()}
    counters: dict[str, int] = {}
    for placeholder in mapping:
        kind, _, num = placeholder.strip("<>").rpartition("_")
        counters[kind] = max(counters.get(kind, 0), int(num))

    for kind, pattern in PATTERNS.items():
        if enabled is not None and kind not in enabled:
            continue

        def replace(m: re.Match[str], kind: str = kind) -> str:
            value = m.group(0)
            if value.startswith("<") or not _accept(kind, value):
                return value
            if value in reverse:  # same value -> same placeholder
                return reverse[value]
            counters[kind] = counters.get(kind, 0) + 1
            placeholder = f"<{kind}_{counters[kind]}>"
            mapping[placeholder] = value
            reverse[value] = placeholder
            return placeholder

        text = pattern.sub(replace, text)
    return RedactionResult(text, mapping)


def restore(text: str, mapping: dict[str, str]) -> str:
    for placeholder, original in mapping.items():
        text = text.replace(placeholder, original)
    return text
