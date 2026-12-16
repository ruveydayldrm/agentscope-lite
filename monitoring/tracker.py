"""Framework-independent execution tracker.

Usage:
    with tracker.execution("my-agent", user_input) as run:
        with run.span("llm_call", kind="llm"):
            resp = call_llm(...)
            run.record_usage(resp.model, resp.input_tokens, resp.output_tokens)
        run.set_output(resp.text)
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
from monitoring.metrics import calculate_cost
from monitoring.trace import SpanRecord, Trace, utcnow

logger = logging.getLogger("agentscope")


class ExecutionContext:
    """Mutable state of one running execution, handed to the agent code."""

    def __init__(self, agent_name: str, user_input: str, mode: str = "live") -> None:
        self.id = uuid.uuid4().hex
        self.agent_name = agent_name
        self.user_input = user_input
        self.mode = mode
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

    def span(self, name: str, kind: str = "custom", **attributes: Any):
        return self.trace.span(name, kind, **attributes)

    def record_usage(self, model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> None:
        """Record usage reported by the provider. `None` means unknown and stays unknown."""
        self.model_name = model or self.model_name
        if input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + input_tokens
        if output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + output_tokens
        if self.trace.current is not None:
            self.trace.current.set_usage(model, input_tokens, output_tokens)

    def set_output(self, output: Any) -> None:
        self.output = None if output is None else str(output)

    @property
    def estimated_cost(self) -> Optional[float]:
        return calculate_cost(self.model_name, self.input_tokens, self.output_tokens)


class AgentTracker:
    def __init__(self, session_factory: Callable = session_scope) -> None:
        self._session_factory = session_factory

    @contextmanager
    def execution(self, agent_name: str, user_input: str, mode: str = "live") -> Iterator[ExecutionContext]:
        ctx = ExecutionContext(agent_name, user_input, mode)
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

    def track(self, agent_name: str, mode: str = "live") -> Callable:
        """Decorator for plain functions `fn(user_input, ...) -> output`."""

        def decorator(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def wrapper(user_input: str, *args: Any, **kwargs: Any) -> Any:
                with self.execution(agent_name, user_input, mode) as ctx:
                    result = fn(user_input, *args, **kwargs)
                    ctx.set_output(result)
                    return result

            return wrapper

        return decorator

    def _persist(self, ctx: ExecutionContext) -> None:
        # Monitoring must never break the monitored agent: log and continue on DB errors.
        try:
            with self._session_factory() as session:
                execution = Execution(
                    id=ctx.id, agent_name=ctx.agent_name, user_input=ctx.user_input,
                    agent_output=ctx.output, start_time=ctx.start_time, end_time=ctx.end_time,
                    duration_ms=ctx.duration_ms, status=ctx.status, mode=ctx.mode,
                    model_name=ctx.model_name, input_tokens=ctx.input_tokens,
                    output_tokens=ctx.output_tokens, estimated_cost=ctx.estimated_cost, error=ctx.error,
                )
                execution.spans = [_to_row(s) for s in ctx.trace.spans]
                session.add(execution)
        except Exception:  # pragma: no cover - defensive
            logger.exception("AgentScope: failed to persist execution %s", ctx.id)


def _to_row(s: SpanRecord) -> Span:
    return Span(
        id=s.id, parent_id=s.parent_id, name=s.name, kind=s.kind, start_time=s.start_time,
        end_time=s.end_time, duration_ms=s.duration_ms, status=s.status, error=s.error,
        model_name=s.model_name, input_tokens=s.input_tokens, output_tokens=s.output_tokens,
        attributes=s.attributes,
    )


tracker = AgentTracker()
