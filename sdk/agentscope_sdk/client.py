"""Public SDK API: AgentScope client, traces, spans and the @observe decorator.

Context propagation uses contextvars, so nesting works across function calls,
threads started with copied contexts, and asyncio tasks (each task inherits the
span that was current when it was created).
"""
from __future__ import annotations

import atexit
import functools
import inspect
import json
import os
import random
import time
import traceback
import uuid
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any, Callable, Optional, TypeVar

import httpx

from agentscope_sdk.redaction import redact, redact_value
from agentscope_sdk.transport import BatchTransport

F = TypeVar("F", bound=Callable[..., Any])

_current_trace: ContextVar[Optional["Trace"]] = ContextVar("agentscope_trace", default=None)
_current_span: ContextVar[Optional["Span"]] = ContextVar("agentscope_span", default=None)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_text(value: Any) -> Optional[str]:
    if value is None or isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def current_trace() -> Optional["Trace"]:
    return _current_trace.get()


def current_span() -> Optional["Span"]:
    return _current_span.get()


class Span:
    def __init__(self, trace: "Trace", name: str, kind: str, parent_id: Optional[str],
                 input: Any, attributes: dict[str, Any]) -> None:
        self.trace = trace
        self.id = uuid.uuid4().hex
        self.parent_id = parent_id
        self.name, self.kind = name, kind
        self.input = _to_text(input)
        self.output: Optional[str] = None
        self.attributes = dict(attributes)
        self.model_name: Optional[str] = None
        self.input_tokens: Optional[int] = None
        self.output_tokens: Optional[int] = None
        self.status, self.error = "success", None
        self.start_time, self.end_time = _now(), None
        self.duration_ms: Optional[float] = None
        self._t0 = time.perf_counter()

    def set_input(self, value: Any) -> None:
        self.input = _to_text(value)

    def set_output(self, value: Any) -> None:
        self.output = _to_text(value)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def record_usage(self, model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> None:
        """Token usage as reported by the provider. Leave None when unknown: it is never estimated."""
        self.model_name = model
        self.input_tokens, self.output_tokens = input_tokens, output_tokens
        self.trace._usage.append({"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens})

    def _finish(self, exc: Optional[BaseException]) -> None:
        self.duration_ms = (time.perf_counter() - self._t0) * 1000
        self.end_time = _now()
        if exc is not None:
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"
            self.attributes["exception.stacktrace"] = "".join(traceback.format_exception(exc))[-4000:]

    def _to_dict(self, clean: Callable[[Any], Any]) -> dict[str, Any]:
        return {"id": self.id, "parent_id": self.parent_id, "name": self.name, "kind": self.kind,
                "start_time": self.start_time, "end_time": self.end_time, "duration_ms": self.duration_ms,
                "status": self.status, "error": clean(self.error), "input": clean(self.input),
                "output": clean(self.output), "model_name": self.model_name, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "attributes": clean(self.attributes)}


class _SpanScope:
    """Context manager (sync and async) that opens a span under the current one."""

    def __init__(self, trace: "Trace", name: str, kind: str, input: Any, attributes: dict[str, Any]) -> None:
        self._args = (trace, name, kind, input, attributes)
        self._token: Optional[Token] = None
        self.span: Optional[Span] = None

    def __enter__(self) -> Span:
        trace, name, kind, input, attributes = self._args
        parent = _current_span.get()
        self.span = Span(trace, name, kind, parent.id if parent and parent.trace is trace else None, input, attributes)
        trace._spans.append(self.span)
        self._token = _current_span.set(self.span)
        return self.span

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        assert self.span is not None and self._token is not None
        self.span._finish(exc)
        _current_span.reset(self._token)

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        self.__exit__(exc_type, exc, tb)


class Trace:
    def __init__(self, client: "AgentScope", agent_name: str, input: Any, agent_version: Optional[str],
                 prompt_version: Optional[str], mode: str, sampled: bool) -> None:
        self.client = client
        self.id = uuid.uuid4().hex
        self.agent_name, self.mode = agent_name, mode
        self.agent_version, self.prompt_version = agent_version, prompt_version
        self.input = _to_text(input) or ""
        self.output: Optional[str] = None
        self.sampled = sampled
        self.status, self.error = "success", None
        self.start_time, self.end_time = _now(), None
        self.duration_ms: Optional[float] = None
        self._spans: list[Span] = []
        self._usage: list[dict[str, Any]] = []
        self._t0 = time.perf_counter()

    def span(self, name: str, kind: str = "custom", input: Any = None, **attributes: Any) -> _SpanScope:
        return _SpanScope(self, name, kind, input, attributes)

    def set_output(self, value: Any) -> None:
        self.output = _to_text(value)

    def record_usage(self, model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> None:
        """Usage of an LLM call made outside any span."""
        self._usage.append({"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens})

    def _finish(self, exc: Optional[BaseException]) -> None:
        self.duration_ms = (time.perf_counter() - self._t0) * 1000
        self.end_time = _now()
        if exc is not None:
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"

    def to_dict(self) -> dict[str, Any]:
        c = self.client
        clean = (lambda v: redact_value(v, c.max_payload_chars)) if c.redact else (lambda v: v)
        return {"id": self.id, "agent_name": self.agent_name, "input": clean(self.input),
                "output": clean(self.output), "start_time": self.start_time, "end_time": self.end_time,
                "duration_ms": self.duration_ms, "status": self.status, "error": clean(self.error),
                "mode": self.mode, "agent_version": self.agent_version, "prompt_version": self.prompt_version,
                "usage": self._usage, "spans": [s._to_dict(clean) for s in self._spans]}


class _TraceScope:
    def __init__(self, trace: Trace) -> None:
        self.trace = trace
        self._tokens: tuple[Token, Token] | None = None

    def __enter__(self) -> Trace:
        self._tokens = (_current_trace.set(self.trace), _current_span.set(None))
        return self.trace

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        assert self._tokens is not None
        self.trace._finish(exc)
        _current_span.reset(self._tokens[1])
        _current_trace.reset(self._tokens[0])
        self.trace.client._submit(self.trace)  # exceptions are recorded, never swallowed

    async def __aenter__(self) -> Trace:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        self.__exit__(exc_type, exc, tb)


class AgentScope:
    """Entry point.

    client = AgentScope(endpoint="http://localhost:8000")
    with client.trace("support-agent", input=question, agent_version="1.0") as trace:
        with trace.span("retrieve", kind="retrieval", input=query) as span:
            span.set_output(docs)
        trace.set_output(answer)
    """

    def __init__(self, endpoint: Optional[str] = None, api_key: Optional[str] = None, *,
                 sample_rate: Optional[float] = None, enabled: bool = True, redact: bool = True,
                 max_payload_chars: int = 10_000, batch_size: int = 20, flush_interval: float = 2.0,
                 max_retries: int = 3, backoff: float = 0.5, timeout: float = 5.0,
                 http_client: Optional[httpx.Client] = None) -> None:
        self.endpoint = endpoint or os.getenv("AGENTSCOPE_ENDPOINT", "http://localhost:8000")
        rate = sample_rate if sample_rate is not None else float(os.getenv("AGENTSCOPE_SAMPLE_RATE", "1.0"))
        if not 0.0 <= rate <= 1.0:
            raise ValueError("sample_rate must be between 0 and 1")
        self.sample_rate, self.enabled = rate, enabled
        self.redact, self.max_payload_chars = redact, max_payload_chars
        self.transport: Optional[BatchTransport] = None
        if enabled:
            self.transport = BatchTransport(
                self.endpoint, api_key or os.getenv("AGENTSCOPE_API_KEY"), batch_size=batch_size,
                flush_interval=flush_interval, max_retries=max_retries, backoff=backoff, timeout=timeout,
                http_client=http_client)
            atexit.register(self.close)

    def trace(self, agent_name: str, input: Any = None, *, agent_version: Optional[str] = None,
              prompt_version: Optional[str] = None, mode: str = "live") -> _TraceScope:
        sampled = self.enabled and random.random() < self.sample_rate
        return _TraceScope(Trace(self, agent_name, input, agent_version, prompt_version, mode, sampled))

    def _submit(self, trace: Trace) -> None:
        if trace.sampled and self.transport is not None:
            self.transport.enqueue(trace.to_dict())

    def flush(self, timeout: float = 10.0) -> bool:
        return self.transport.flush(timeout) if self.transport else True

    def close(self) -> None:
        if self.transport is not None:
            self.transport.close()

    @property
    def stats(self) -> dict[str, int]:
        return dict(self.transport.stats) if self.transport else {}


def observe(name: Optional[str] = None, kind: str = "custom", capture_io: bool = True) -> Callable[[F], F]:
    """Turn a function (sync or async) into a span of the current trace.
    Outside a trace it is a transparent no-op, so instrumented code also runs untraced."""

    def decorator(fn: F) -> F:
        span_name = name or fn.__name__

        def _input(args: tuple, kwargs: dict) -> Any:
            return {"args": list(args), "kwargs": kwargs} if capture_io else None

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                trace = _current_trace.get()
                if trace is None:
                    return await fn(*args, **kwargs)
                async with trace.span(span_name, kind, input=_input(args, kwargs)) as span:
                    result = await fn(*args, **kwargs)
                    if capture_io:
                        span.set_output(result)
                    return result
            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            trace = _current_trace.get()
            if trace is None:
                return fn(*args, **kwargs)
            with trace.span(span_name, kind, input=_input(args, kwargs)) as span:
                result = fn(*args, **kwargs)
                if capture_io:
                    span.set_output(result)
                return result
        return wrapper  # type: ignore[return-value]

    return decorator
