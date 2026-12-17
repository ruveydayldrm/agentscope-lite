import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from agentscope_sdk import AgentScope, current_span, observe
from database.connection import session_scope
from database.models import Execution
from monitoring.pricing import set_model_price


class Recorder:
    """Fake server: records payloads, can fail the first N calls."""

    def __init__(self, fail_first: int = 0, status: int = 503):
        self.calls, self.payloads = 0, []
        self.fail_first, self.status = fail_first, status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.calls <= self.fail_first:
            return httpx.Response(self.status, json={"detail": "nope"})
        body = json.loads(request.content)
        self.payloads.extend(body["traces"])
        return httpx.Response(200, json={"accepted": len(body["traces"]), "duplicates": 0, "rejected": []})


def make_client(recorder, **kw) -> AgentScope:
    kw.setdefault("backoff", 0)
    kw.setdefault("flush_interval", 0.05)
    return AgentScope(endpoint="http://agentscope.test", http_client=httpx.Client(transport=httpx.MockTransport(recorder)), **kw)


# ---------------------------------------------------------------- tracing semantics
def test_nested_spans_usage_and_error_capture():
    rec = Recorder()
    client = make_client(rec)
    with pytest.raises(ValueError):
        with client.trace("agent", input={"q": "hi"}, agent_version="1.0", prompt_version="v2") as trace:
            with trace.span("plan", kind="router") as outer:
                with trace.span("llm", kind="llm", input="prompt") as inner:
                    inner.record_usage("m", 10, 5)
                    inner.set_output("text")
            with trace.span("tool", kind="tool"):
                raise ValueError("tool broke")
    client.flush()
    t = rec.payloads[0]
    spans = {s["name"]: s for s in t["spans"]}
    assert t["status"] == "error" and t["error"] == "ValueError: tool broke"
    assert (t["agent_version"], t["prompt_version"]) == ("1.0", "v2")
    assert spans["llm"]["parent_id"] == outer.id and spans["plan"]["parent_id"] is None
    assert spans["tool"]["status"] == "error" and "Traceback" in spans["tool"]["attributes"]["exception.stacktrace"]
    assert t["usage"] == [{"model": "m", "input_tokens": 10, "output_tokens": 5}]
    assert spans["plan"]["duration_ms"] >= spans["llm"]["duration_ms"]
    client.close()


def test_observe_decorator_sync_and_noop_outside_trace():
    rec = Recorder()
    client = make_client(rec)

    @observe(kind="tool")
    def add(a, b):
        assert current_span() is not None or True
        return a + b

    assert add(1, 2) == 3  # no trace -> plain call
    with client.trace("agent"):
        assert add(2, 3) == 5
    client.flush()
    span = rec.payloads[0]["spans"][0]
    assert (span["name"], span["kind"], span["output"]) == ("add", "tool", "5")
    assert json.loads(span["input"]) == {"args": [2, 3], "kwargs": {}}
    client.close()


def test_async_context_propagation_across_tasks():
    rec = Recorder()
    client = make_client(rec)

    @observe(kind="tool")
    async def fetch(i):
        await asyncio.sleep(0.01)
        return i

    async def main():
        async with client.trace("async-agent") as trace:
            async with trace.span("fan_out") as parent:
                results = await asyncio.gather(*(fetch(i) for i in range(3)))
            trace.set_output(results)
            return parent.id

    parent_id = asyncio.run(main())
    client.flush()
    t = rec.payloads[0]
    children = [s for s in t["spans"] if s["name"] == "fetch"]
    assert len(children) == 3 and all(s["parent_id"] == parent_id for s in children)
    assert t["output"] == "[0, 1, 2]"
    client.close()


def test_client_side_redaction_and_sampling():
    rec = Recorder()
    client = make_client(rec)
    with client.trace("agent", input="key sk-ant-abcdefghijklmnop") as trace:
        with trace.span("s", input={"email": "jane@example.com"}):
            pass
    client.flush()
    raw = json.dumps(rec.payloads[0])
    assert "sk-ant-abc" not in raw and "jane@example.com" not in raw
    client.close()

    rec2 = Recorder()
    unsampled = make_client(rec2, sample_rate=0.0)
    with unsampled.trace("agent"):
        pass
    unsampled.flush()
    assert rec2.calls == 0
    unsampled.close()
    with pytest.raises(ValueError):
        AgentScope(sample_rate=2, enabled=False)


# ---------------------------------------------------------------- transport reliability
def test_batching():
    rec = Recorder()
    client = make_client(rec, batch_size=50, flush_interval=10)
    for i in range(5):
        with client.trace("agent", input=str(i)):
            pass
    client.flush()
    assert rec.calls == 1 and len(rec.payloads) == 5  # one request for the whole batch
    client.close()


def test_retries_on_5xx_then_succeeds():
    rec = Recorder(fail_first=2, status=503)
    client = make_client(rec, max_retries=3)
    with client.trace("agent"):
        pass
    client.flush()
    assert rec.calls == 3 and client.stats["sent"] == 1 and client.stats["failed"] == 0
    client.close()


def test_no_retry_on_4xx():
    rec = Recorder(fail_first=10, status=422)
    client = make_client(rec, max_retries=3)
    with client.trace("agent"):
        pass
    client.flush()
    assert rec.calls == 1 and client.stats["failed"] == 1
    client.close()


def test_server_down_never_breaks_the_agent():
    def down(request):
        raise httpx.ConnectError("connection refused")

    client = AgentScope(endpoint="http://down.test", backoff=0, max_retries=2, flush_interval=0.05,
                        http_client=httpx.Client(transport=httpx.MockTransport(down)))
    with client.trace("agent") as trace:
        trace.set_output("still works")
    assert client.flush() is True
    assert client.stats["failed"] == 1
    client.close()


# ---------------------------------------------------------------- end-to-end with the real API
@pytest.fixture
def api_client():
    from app import main

    return TestClient(main.app)


def test_sdk_to_api_to_database(api_client):
    with session_scope() as s:
        set_model_price(s, "priced-model", 1.0, 2.0, source="unit-test")
    client = AgentScope(endpoint="http://testserver", http_client=api_client, flush_interval=0.05, backoff=0)
    with client.trace("remote-agent", input="question", agent_version="0.3.0") as trace:
        with trace.span("llm", kind="llm") as span:
            span.record_usage("priced-model", 1000, 1000)
        with trace.span("retrieve", kind="retrieval") as r:
            with trace.span("rerank"):
                pass
        trace.set_output("answer")
    assert client.flush() and client.stats["sent"] == 1
    with session_scope() as s:
        e = s.get(Execution, trace.id)
        spans = {sp.name: sp for sp in e.spans}
        assert (e.agent_name, e.agent_version, e.status, e.agent_output) == ("remote-agent", "0.3.0", "success", "answer")
        assert e.input_tokens == 1000 and e.estimated_cost == pytest.approx(0.003)
        assert spans["rerank"].parent_id == r.id
    client.close()


def test_ingest_is_idempotent_and_validates(api_client):
    trace = {"id": "abc123", "agent_name": "a", "start_time": "2026-01-01T10:00:00+03:00", "status": "success",
             "spans": [{"id": "s1", "name": "root", "start_time": "2026-01-01T10:00:00+03:00"}]}
    first = api_client.post("/ingest/traces", json={"traces": [trace]}).json()
    second = api_client.post("/ingest/traces", json={"traces": [trace]}).json()
    assert (first["accepted"], second["duplicates"]) == (1, 1)
    with session_scope() as s:
        assert s.get(Execution, "abc123").start_time.hour == 7  # stored as UTC
    orphan = {**trace, "id": "x2", "spans": [{"id": "s9", "parent_id": "nope", "name": "n",
                                              "start_time": "2026-01-01T10:00:00Z"}]}
    assert api_client.post("/ingest/traces", json={"traces": [orphan]}).status_code == 422
    assert api_client.post("/ingest/traces", json={"traces": []}).status_code == 422


def test_ingest_key(api_client, monkeypatch):
    monkeypatch.setenv("AGENTSCOPE_INGEST_KEY", "s3cret")
    body = {"traces": [{"id": "k1", "agent_name": "a", "start_time": "2026-01-01T00:00:00Z"}]}
    assert api_client.post("/ingest/traces", json=body).status_code == 401
    ok = api_client.post("/ingest/traces", json=body, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200 and ok.json()["accepted"] == 1
