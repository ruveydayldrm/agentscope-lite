import time

import pytest
from sqlalchemy import select

from database.connection import session_scope
from database.models import Execution, Span
from monitoring.pricing import set_model_price
from monitoring.trace import build_tree
from monitoring.tracker import AgentTracker

tracker = AgentTracker()


def _get(execution_id: str) -> Execution:
    with session_scope() as s:
        e = s.get(Execution, execution_id)
        _ = e.spans, e.evaluations  # load relationships before session closes
        return e


def test_successful_execution_is_persisted():
    with tracker.execution("agent-a", "hello") as run:
        run.set_output("world")
    e = _get(run.id)
    assert (e.agent_name, e.user_input, e.agent_output, e.status, e.error) == ("agent-a", "hello", "world", "success", None)
    assert e.start_time <= e.end_time


def test_failed_execution_records_error_and_reraises():
    with pytest.raises(ValueError):
        with tracker.execution("agent-a", "boom") as run:
            raise ValueError("bad input")
    e = _get(run.id)
    assert e.status == "error"
    assert e.error == "ValueError: bad input"


def test_latency_measurement():
    with tracker.execution("agent-a", "x") as run:
        with run.span("sleep"):
            time.sleep(0.05)
    e = _get(run.id)
    assert e.duration_ms >= 50
    assert e.spans[0].duration_ms >= 50
    assert e.spans[0].duration_ms <= e.duration_ms


def test_nested_spans_hierarchy_and_status():
    with pytest.raises(RuntimeError):
        with tracker.execution("agent-a", "x") as run:
            with run.span("llm_call", kind="llm"):
                pass
            with run.span("tool_call", kind="tool") as tool:
                with run.span("inner"):
                    pass
            with run.span("final_response", kind="response"):
                raise RuntimeError("tool failed")
    with session_scope() as s:
        spans = {sp.name: sp for sp in s.scalars(select(Span).where(Span.execution_id == run.id))}
        tree = [(d, sp.name) for d, sp in build_tree(list(spans.values()))]
    assert spans["inner"].parent_id == tool.id
    assert spans["llm_call"].parent_id is None
    assert spans["final_response"].status == "error"
    assert spans["tool_call"].status == "success"
    assert tree == [(0, "llm_call"), (0, "tool_call"), (1, "inner"), (0, "final_response")]


def test_token_recording_and_cost():
    with session_scope() as s:
        set_model_price(s, "test-model", 1.0, 2.0, source="unit-test")  # $ per 1M tokens
    with tracker.execution("agent-a", "x") as run:
        with run.span("llm_1", kind="llm"):
            run.record_usage("test-model", 1000, 500)
        with run.span("llm_2", kind="llm"):
            run.record_usage("test-model", 2000, 1500)
    e = _get(run.id)
    assert (e.input_tokens, e.output_tokens) == (3000, 2000)
    assert e.estimated_cost == pytest.approx(3000 * 1e-6 + 2000 * 2e-6)
    spans = {sp.name: sp for sp in e.spans}
    assert spans["llm_1"].input_tokens == 1000 and spans["llm_2"].input_tokens == 2000
    assert spans["llm_1"].estimated_cost == pytest.approx(1000 * 1e-6 + 500 * 2e-6)


def test_cost_is_none_if_any_model_is_unpriced():
    with session_scope() as s:
        set_model_price(s, "priced", 1.0, 1.0, source="unit-test")
    with tracker.execution("agent-a", "x") as run:
        run.record_usage("priced", 100, 100)
        run.record_usage("unpriced-model", 100, 100)
    e = _get(run.id)
    assert e.input_tokens == 200 and e.estimated_cost is None  # partial cost would understate the truth


def test_versions_and_span_io_are_recorded_and_redacted():
    with tracker.execution("agent-a", "my key is sk-ant-abcdefghijklmnop", agent_version="2.0.0",
                           prompt_version="v3") as run:
        with run.span("tool", kind="tool", input={"query": "mail me at jane@example.com"}) as span:
            span.set_output("token=supersecretvalue ok")
        run.set_output("done")
    e = _get(run.id)
    assert (e.agent_version, e.prompt_version) == ("2.0.0", "v3")
    assert "sk-ant" not in e.user_input and "[REDACTED:anthropic_key]" in e.user_input
    sp = e.spans[0]
    assert "jane@example.com" not in sp.input and "[REDACTED:email]" in sp.input
    assert sp.output == "token=[REDACTED:secret] ok"


def test_unknown_usage_stays_none():
    with tracker.execution("agent-a", "x", mode="mock") as run:
        run.record_usage("mock-llm", None, None)
    e = _get(run.id)
    assert e.input_tokens is None and e.output_tokens is None and e.estimated_cost is None
    assert e.mode == "mock"


def test_decorator():
    @tracker.track("decorated")
    def upper(text: str) -> str:
        return text.upper()

    assert upper("abc") == "ABC"
    with session_scope() as s:
        e = s.scalars(select(Execution).where(Execution.agent_name == "decorated")).one()
        assert e.agent_output == "ABC"
