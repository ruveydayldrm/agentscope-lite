import pytest
from fastapi.testclient import TestClient

from agents.demo_agent import DemoAgent, calculator, heuristic_route
from agents.llm import MockLLM
from database.connection import session_scope
from database.models import Execution


@pytest.fixture
def agent():
    return DemoAgent(llm=MockLLM())


def test_calculator_is_safe():
    assert calculator("(12 + 30) * 2") == "84"
    with pytest.raises(ValueError):
        calculator("__import__('os')")


def test_routing():
    assert heuristic_route("What is 3 * 4?") == ("calculator", "3 * 4")
    assert heuristic_route("what time is it")[0] == "clock"
    assert heuristic_route("Tell me a story") == (None, "")


def test_agent_tool_path_is_traced(agent):
    result = agent.run("What is (12 + 30) * 2?")
    assert result.status == "success" and "84" in result.answer and result.mode == "mock"
    with session_scope() as s:
        e = s.get(Execution, result.execution_id)
        names = [sp.name for sp in e.spans]
        assert names[:2] == ["route", "tool:calculator"] and "final_response" in names
        # mock mode never fabricates usage
        assert e.input_tokens is None and e.estimated_cost is None and e.model_name == "mock-llm"


def test_agent_failure_is_recorded(agent):
    result = agent.run("What is 10 / 0?")
    assert result.status == "error" and "ZeroDivisionError" in result.error
    with session_scope() as s:
        e = s.get(Execution, result.execution_id)
        tool_span = next(sp for sp in e.spans if sp.kind == "tool")
        assert e.status == "error" and tool_span.status == "error"


def test_api_flow(monkeypatch, agent):
    from app import main

    monkeypatch.setattr(main, "_agent", agent)
    client = TestClient(main.app)
    run = client.post("/agent/run", json={"question": "What is 6 * 7?"}).json()
    assert run["status"] == "success"
    detail = client.get(f"/executions/{run['execution_id']}").json()
    assert detail["spans"][0]["name"] == "route"
    evals = client.post(f"/executions/{run['execution_id']}/evaluate", json={"keywords": ["42"]}).json()
    assert any(e["evaluator"] == "keyword_match" and e["passed"] for e in evals)
    assert client.get("/metrics").json()["total"] == 1
    assert client.get("/executions/nope").status_code == 404
