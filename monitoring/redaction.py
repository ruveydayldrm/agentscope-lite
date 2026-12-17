"""Secret / PII redaction applied to every payload before it is persisted.

Patterns are deliberately conservative (keys, tokens, credentials, e-mails).
Configure with AGENTSCOPE_REDACT=0 (disable) and AGENTSCOPE_MAX_PAYLOAD_CHARS,
or extend at runtime with add_pattern().
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Union

Replacement = Union[str, Callable[[re.Match], str]]

ENABLED = os.getenv("AGENTSCOPE_REDACT", "1") != "0"
MAX_PAYLOAD_CHARS = int(os.getenv("AGENTSCOPE_MAX_PAYLOAD_CHARS", "10000"))

PATTERNS: list[tuple[str, re.Pattern, Replacement]] = [
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"), "[REDACTED:anthropic_key]"),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "[REDACTED:api_key]"),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED:aws_key]"),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{10,}"), "Bearer [REDACTED:token]"),
    ("credential_assignment",
     re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b(\s*[:=]\s*)['\"]?[^\s'\",;]{4,}['\"]?"),
     lambda m: f"{m.group(1)}{m.group(2)}[REDACTED:secret]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED:email]"),
]


def add_pattern(name: str, pattern: str, replacement: Replacement | None = None) -> None:
    PATTERNS.append((name, re.compile(pattern), replacement or f"[REDACTED:{name}]"))


def redact(text: str | None) -> str | None:
    if text is None:
        return None
    if ENABLED:
        for _name, pattern, replacement in PATTERNS:
            text = pattern.sub(replacement, text)
    if len(text) > MAX_PAYLOAD_CHARS:
        text = f"{text[:MAX_PAYLOAD_CHARS]}… [truncated {len(text) - MAX_PAYLOAD_CHARS} chars]"
    return text


def redact_value(value: Any) -> Any:
    """Recursively redact strings inside dicts/lists (used for span attributes)."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(v) for v in value]
    return value
