"""Client-side redaction: secrets are masked before data leaves the process.
(The server redacts again on ingestion - defence in depth.)"""
from __future__ import annotations

import re
from typing import Any, Callable, Union

Replacement = Union[str, Callable[["re.Match[str]"], str]]

PATTERNS: list[tuple[re.Pattern[str], Replacement]] = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"), "[REDACTED:anthropic_key]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "[REDACTED:api_key]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED:aws_key]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{10,}"), "Bearer [REDACTED:token]"),
    (re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b(\s*[:=]\s*)['\"]?[^\s'\",;]{4,}['\"]?"),
     lambda m: f"{m.group(1)}{m.group(2)}[REDACTED:secret]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED:email]"),
]


def redact(text: str | None, max_chars: int = 10_000) -> str | None:
    if text is None:
        return None
    for pattern, replacement in PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > max_chars:
        text = f"{text[:max_chars]}… [truncated {len(text) - max_chars} chars]"
    return text


def redact_value(value: Any, max_chars: int = 10_000) -> Any:
    if isinstance(value, str):
        return redact(value, max_chars)
    if isinstance(value, dict):
        return {k: redact_value(v, max_chars) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(v, max_chars) for v in value]
    return value
