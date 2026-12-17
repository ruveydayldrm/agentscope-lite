"""Single persistence path for traces.

Both integration modes end here:
  * embedded  - monitoring.tracker (in-process)            -> store_trace()
  * remote    - agentscope_sdk -> POST /ingest/traces       -> store_trace()

So validation, redaction and pricing are defined exactly once.
Ingestion is idempotent: a trace id that already exists is skipped, which makes
client retries safe.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.orm import Session

from database.models import Execution, Span
from monitoring.pricing import calculate_cost, lookup_price
from monitoring.redaction import redact, redact_value

ID_PATTERN = r"^[A-Za-z0-9_-]+$"
MAX_TEXT = 1_000_000  # hard request limit; stored payloads are truncated further by redaction


def _naive_utc(value: Optional[datetime]) -> Optional[datetime]:
    if value is not None and value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


class UsageIn(BaseModel):
    model: Optional[str] = Field(None, max_length=100)
    input_tokens: Optional[int] = Field(None, ge=0)
    output_tokens: Optional[int] = Field(None, ge=0)


class SpanIn(BaseModel):
    id: str = Field(..., min_length=1, max_length=32, pattern=ID_PATTERN)
    parent_id: Optional[str] = Field(None, max_length=32)
    name: str = Field(..., min_length=1, max_length=100)
    kind: str = Field("custom", max_length=32)
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = Field(None, ge=0)
    status: str = Field("success", pattern=r"^(success|error)$")
    error: Optional[str] = Field(None, max_length=MAX_TEXT)
    input: Optional[str] = Field(None, max_length=MAX_TEXT)
    output: Optional[str] = Field(None, max_length=MAX_TEXT)
    model_name: Optional[str] = Field(None, max_length=100)
    input_tokens: Optional[int] = Field(None, ge=0)
    output_tokens: Optional[int] = Field(None, ge=0)
    attributes: dict[str, Any] = Field(default_factory=dict)

    _times = field_validator("start_time", "end_time")(_naive_utc)


class TraceIn(BaseModel):
    id: str = Field(..., min_length=1, max_length=32, pattern=ID_PATTERN)
    agent_name: str = Field(..., min_length=1, max_length=100)
    input: str = Field("", max_length=MAX_TEXT)
    output: Optional[str] = Field(None, max_length=MAX_TEXT)
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = Field(None, ge=0)
    status: str = Field("success", pattern=r"^(success|error)$")
    error: Optional[str] = Field(None, max_length=MAX_TEXT)
    mode: str = Field("live", max_length=16)
    agent_version: Optional[str] = Field(None, max_length=32)
    prompt_version: Optional[str] = Field(None, max_length=32)
    usage: list[UsageIn] = Field(default_factory=list, max_length=1000)
    spans: list[SpanIn] = Field(default_factory=list, max_length=500)

    _times = field_validator("start_time", "end_time")(_naive_utc)

    @model_validator(mode="after")
    def _check_hierarchy(self) -> "TraceIn":
        ids = [s.id for s in self.spans]
        if len(ids) != len(set(ids)):
            raise ValueError("span ids must be unique within a trace")
        known = set(ids)
        orphans = [s.id for s in self.spans if s.parent_id is not None and s.parent_id not in known]
        if orphans:
            raise ValueError(f"spans reference unknown parent ids: {orphans[:5]}")
        return self


class IngestBatch(BaseModel):
    traces: list[TraceIn] = Field(..., min_length=1, max_length=100)


def _sum(values: list[Optional[int]]) -> Optional[int]:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def store_trace(session: Session, trace: TraceIn) -> Optional[Execution]:
    """Persist one trace. Returns None if it was already stored (idempotent retries)."""
    if session.get(Execution, trace.id) is not None:
        return None

    # Usage per LLM call; if the client did not send it, derive it from the spans.
    usage = trace.usage or [UsageIn(model=s.model_name, input_tokens=s.input_tokens, output_tokens=s.output_tokens)
                            for s in trace.spans if s.model_name]
    costs = [calculate_cost(u.input_tokens, u.output_tokens, lookup_price(session, u.model)) for u in usage]
    # A partial sum would understate the real cost, so one unknown makes the total unknown.
    total_cost = None if not costs or any(c is None for c in costs) else round(sum(costs), 8)  # type: ignore[arg-type]

    execution = Execution(
        id=trace.id, agent_name=trace.agent_name, user_input=redact(trace.input) or "",
        agent_output=redact(trace.output), start_time=trace.start_time, end_time=trace.end_time,
        duration_ms=trace.duration_ms, status=trace.status, mode=trace.mode,
        agent_version=trace.agent_version, prompt_version=trace.prompt_version,
        model_name=next((u.model for u in reversed(usage) if u.model), None),
        input_tokens=_sum([u.input_tokens for u in usage]), output_tokens=_sum([u.output_tokens for u in usage]),
        estimated_cost=total_cost, error=redact(trace.error),
    )
    execution.spans = [
        Span(id=s.id, parent_id=s.parent_id, name=s.name, kind=s.kind, start_time=s.start_time,
             end_time=s.end_time, duration_ms=s.duration_ms, status=s.status, error=redact(s.error),
             input=redact(s.input), output=redact(s.output), model_name=s.model_name,
             input_tokens=s.input_tokens, output_tokens=s.output_tokens,
             estimated_cost=(calculate_cost(s.input_tokens, s.output_tokens, lookup_price(session, s.model_name))
                             if s.model_name else None),
             attributes=redact_value(s.attributes))
        for s in trace.spans
    ]
    session.add(execution)
    return execution
