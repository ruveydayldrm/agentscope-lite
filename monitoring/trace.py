"""Hierarchical spans. In-memory while the agent runs; persisted by the tracker."""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator, Optional


def utcnow() -> datetime:
    """Naive UTC timestamp (SQLite has no timezone support)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def to_text(value: Any) -> Optional[str]:
    """Serialize span payloads: strings as-is, structures as JSON."""
    if value is None or isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


@dataclass
class SpanRecord:
    name: str
    kind: str = "custom"
    parent_id: Optional[str] = None
    attributes: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    start_time: datetime = field(default_factory=utcnow)
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = None
    status: str = "running"
    error: Optional[str] = None
    input: Optional[str] = None
    output: Optional[str] = None
    model_name: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def set_input(self, value: Any) -> None:
        self.input = to_text(value)

    def set_output(self, value: Any) -> None:
        self.output = to_text(value)

    def finish(self, status: str = "success", error: Optional[str] = None) -> None:
        # perf_counter is monotonic -> accurate durations even if the wall clock changes.
        self.duration_ms = (time.perf_counter() - self._t0) * 1000
        self.end_time = utcnow()
        self.status = status
        self.error = error

    def set_usage(self, model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> None:
        self.model_name = model
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class Trace:
    """Collects spans; nesting follows the `with` structure via an internal stack."""

    def __init__(self) -> None:
        self.spans: list[SpanRecord] = []
        self._stack: list[SpanRecord] = []

    @property
    def current(self) -> Optional[SpanRecord]:
        return self._stack[-1] if self._stack else None

    @contextmanager
    def span(self, name: str, kind: str = "custom", input: Any = None, **attributes: Any) -> Iterator[SpanRecord]:
        record = SpanRecord(
            name=name,
            kind=kind,
            parent_id=self.current.id if self.current else None,
            attributes=dict(attributes),
            input=to_text(input),
        )
        self.spans.append(record)
        self._stack.append(record)
        try:
            yield record
        except BaseException as exc:
            record.finish("error", f"{type(exc).__name__}: {exc}")
            raise
        else:
            record.finish("success")
        finally:
            self._stack.pop()


def build_tree(spans: list[Any]) -> list[tuple[int, Any]]:
    """Flatten spans (records or ORM rows) into depth-first (depth, span) pairs."""
    children: dict[Optional[str], list[Any]] = {}
    for s in spans:
        children.setdefault(s.parent_id, []).append(s)

    ordered: list[tuple[int, Any]] = []

    def walk(parent: Optional[str], depth: int) -> None:
        for s in sorted(children.get(parent, []), key=lambda x: x.start_time):
            ordered.append((depth, s))
            walk(s.id, depth + 1)

    walk(None, 0)
    return ordered
