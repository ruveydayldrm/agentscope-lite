"""Framework-independent execution tracker.

Usage:
    with tracker.execution("my-agent", user_input, agent_version="1.2.0", prompt_version="v2") as run:
        with run.span("llm_call", kind="llm", input=prompt) as span:
            resp = call_llm(...)
            run.record_usage(resp.model, resp.input_tokens, resp.output_tokens)
            span.set_output(resp.text)
        run.set_output(resp.text)

Everything is redacted (secrets, e-mails) and size-limited before it is persisted.
"""
from __future__ import annotations

import functools
import logging
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from database.connection import session_scope
from database.models import Execution, Span
from monitoring.pricing import calculate_cost, lookup_price
from monitoring.redaction import redact, redact_value
from monitoring.trace import SpanRecord, Trace, utcnow

logger = logging.getLogger("agentscope")


class ExecutionContext:
    """Mutable state of one running execution, handed to the agent code."""

    def __init__(self, agent_name: str, user_input: str, mode: str = "live",
                 agent_version: Optional[str] = None, prompt_version: Optional[str] = None) -> None:
        self.id = uuid.uuid4().hex
        self.agent_name = agent_name
        self.user_input = user_input
        self.mode = mode
        self.agent_version = agent_version
        self.prompt_version = prompt_version
        self.trace = Trace()
        self.output: Optional[str] = None
        self.model_name: Optional[str] = None
        self.input_tokens: Optional[int] = None
        self.output_tokens: Optional[int] = None
        self.start_time = utcnow()
        self.end_time = None
        self.duration_ms: Optional[float] = None
        self.status = "running"
        self.error: Optional[str] = None
        self.estimated_cost: Optional[float] = None  # filled in at persist time from the price table
        # (model, input, output) per call: lets one execution mix several models correctly.
        self._usage: list[tuple[Optional[str], Optional[int], Optional[int]]] = []

    def span(self, name: str, kind: str = "custom", input: Any = None, **attributes: Any):
        return self.trace.span(name, kind, input=input, **attributes)

    def record_usage(self, model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> None:
        """Record usage reported by the provider. `None` means unknown and stays unknown."""
        self.model_name = model or self.model_name
        self._usage.append((model, input_tokens, output_tokens))
        if input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + input_tokens
        if output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + output_tokens
        if self.trace.current is not None:
            self.trace.current.set_usage(model, input_tokens, output_tokens)

    def set_output(self, output: Any) -> None:
        self.output = None if output is None else str(output)


class AgentTracker:
    def __init__(self, session_factory: Callable = session_scope) -> None:
        self._session_factory = session_factory

    @contextmanager
    def execution(self, agent_name: str, user_input: str, mode: str = "live",
                  agent_version: Optional[str] = None, prompt_version: Optional[str] = None,
                  ) -> Iterator[ExecutionContext]:
        ctx = ExecutionContext(agent_name, user_input, mode, agent_version, prompt_version)
        t0 = time.perf_counter()
        try:
            yield ctx
            ctx.status = "success"
        except Exception as exc:
            ctx.status, ctx.error = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ctx.duration_ms = (time.perf_counter() - t0) * 1000
            ctx.end_time = utcnow()
            self._persist(ctx)

    def track(self, agent_name: str, mode: str = "live", agent_version: Optional[str] = None) -> Callable:
        """Decorator for plain functions `fn(user_input, ...) -> output`."""

        def decorator(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def wrapper(user_input: str, *args: Any, **kwargs: Any) -> Any:
                with self.execution(agent_name, user_input, mode, agent_version) as ctx:
                    result = fn(user_input, *args, **kwargs)
                    ctx.set_output(result)
                    return result

            return wrapper

        return decorator

    def _persist(self, ctx: ExecutionContext) -> None:
        # Monitoring must never break the monitored agent: log and continue on DB errors.
        try:
            with self._session_factory() as session:
                ctx.estimated_cost = _execution_cost(session, ctx._usage)
                execution = Execution(
                    id=ctx.id, agent_name=ctx.agent_name, user_input=redact(ctx.user_input),
                    agent_output=redact(ctx.output), start_time=ctx.start_time, end_time=ctx.end_time,
                    duration_ms=ctx.duration_ms, status=ctx.status, mode=ctx.mode,
                    agent_version=ctx.agent_version, prompt_version=ctx.prompt_version,
                    model_name=ctx.model_name, input_tokens=ctx.input_tokens,
                    output_tokens=ctx.output_tokens, estimated_cost=ctx.estimated_cost, error=redact(ctx.error),
                )
                execution.spans = [_to_row(session, s) for s in ctx.trace.spans]
                session.add(execution)
        except Exception:  # pragma: no cover - defensive
            logger.exception("AgentScope: failed to persist execution %s", ctx.id)


def _execution_cost(session, usage: list[tuple[Optional[str], Optional[int], Optional[int]]]) -> Optional[float]:
    """Sum of per-call costs; None if any call is unpriced or has unknown tokens."""
    if not usage:
        return None
    costs = [calculate_cost(i, o, lookup_price(session, m)) for m, i, o in usage]
    return None if any(c is None for c in costs) else round(sum(costs), 8)  # type: ignore[arg-type]


def _to_row(session, s: SpanRecord) -> Span:
    cost = (calculate_cost(s.input_tokens, s.output_tokens, lookup_price(session, s.model_name))
            if s.model_name else None)
    return Span(
        id=s.id, parent_id=s.parent_id, name=s.name, kind=s.kind, start_time=s.start_time,
        end_time=s.end_time, duration_ms=s.duration_ms, status=s.status, error=redact(s.error),
        input=redact(s.input), output=redact(s.output), model_name=s.model_name,
        input_tokens=s.input_tokens, output_tokens=s.output_tokens, estimated_cost=cost,
        attributes=redact_value(s.attributes),
    )


tracker = AgentTracker()
