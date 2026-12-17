import json

import pytest
from fastapi.testclient import TestClient

from agents.baseline import baseline_answer
from agents.demo_agent import DemoAgent
from agents.llm import MockLLM
from database.connection import session_scope
from database.models import Execution, Experiment
from experiments import (FunctionTarget, compare_experiments, create_dataset, load_jsonl_file, parse_jsonl,
                         run_experiment)

ITEMS = [
    {"input": "What is 2 + 2?", "eval": {"contains": ["4"]}},
    {"input": "What is 3 * 3?", "eval": {"contains": ["9"]}},
    {"input": "Say hello", "expected": "hello"},
]


def _dataset(name="qa"):
    with session_scope() as s:
        return create_dataset(s, name, parse_jsonl(json.dumps(i) for i in ITEMS)).id


ANSWERS_A = {"What is 2 + 2?": "4", "What is 3 * 3?": "6", "Say hello": "hello"}
ANSWERS_B = {"What is 2 + 2?": "5", "What is 3 * 3?": "9", "Say hello": "hello"}


def _target(answers, name="agent", version="1"):
    return FunctionTarget(lambda q: answers[q], name=name, version=version)


# ---------------------------------------------------------------- datasets
def test_parse_jsonl_validates_and_maps_expected():
    items = parse_jsonl(json.dumps(i) for i in ITEMS)
    assert items[2].eval_config() == {"expected": "hello"}
    assert items[0].eval_config() == {"contains": ["4"]}


@pytest.mark.parametrize("lines, msg", [
    (['{"input": "ok"}', "{not json"], "line 2"),
    (['{"input": ""}'], "line 1"),
    (['{"input": "x", "eval": {"max_chars": 0}}'], "line 1"),
    (["", "  "], "empty"),
])
def test_parse_jsonl_rejects_bad_lines(lines, msg):
    with pytest.raises(ValueError, match=msg):
        parse_jsonl(lines)


def test_dataset_names_are_unique():
    _dataset()
    with pytest.raises(ValueError, match="already exists"):
        _dataset()


def test_bundled_demo_dataset_loads():
    from database.connection import PROJECT_ROOT
    with session_scope() as s:
        ds = load_jsonl_file(s, PROJECT_ROOT / "datasets" / "demo_qa.jsonl")
        assert ds.name == "demo_qa" and len(ds.items) == 10


# ---------------------------------------------------------------- runs
def test_run_experiment_scores_each_item_and_links_traces():
    ds = _dataset()
    exp_id = run_experiment(ds, _target(ANSWERS_A))
    with session_scope() as s:
        exp = s.get(Experiment, exp_id)
        assert exp.status == "completed" and exp.finished_at is not None
        assert [r.passed for r in exp.results] == [True, False, True]
        assert exp.summary["pass_rate"] == pytest.approx(2 / 3)
        assert exp.summary["errors"] == 0
        assert exp.summary["total_cost_usd"] is None  # no priced model: unknown, not zero
        assert exp.summary["evaluator_pass_rates"]["contains"] == 0.5
        for r in exp.results:
            assert s.get(Execution, r.execution_id).agent_name == "agent"


def test_agent_exception_becomes_failed_item_not_crash():
    ds = _dataset()

    def flaky(q):
        if "3 * 3" in q:
            raise RuntimeError("tool timeout")
        return ANSWERS_A[q]

    exp_id = run_experiment(ds, FunctionTarget(flaky, name="flaky"))
    with session_scope() as s:
        exp = s.get(Experiment, exp_id)
        failed = exp.results[1]
        assert failed.status == "error" and not failed.passed and "tool timeout" in failed.output
        assert exp.summary["errors"] == 1


def test_compare_finds_improvements_and_regressions():
    ds = _dataset()
    a = run_experiment(ds, _target(ANSWERS_A, version="1"))
    b = run_experiment(ds, _target(ANSWERS_B, version="2"))
    c = compare_experiments(a, b)
    assert c["counts"] == {"improved": 1, "regressed": 1, "unchanged_pass": 1, "unchanged_fail": 0}
    changes = {it["input"]: it["change"] for it in c["items"]}
    assert changes["What is 2 + 2?"] == "regressed" and changes["What is 3 * 3?"] == "improved"
    assert c["deltas"]["pass_rate"] == pytest.approx(0)
    assert c["deltas"]["total_cost_usd"] is None


def test_compare_rejects_different_datasets():
    a = run_experiment(_dataset("one"), _target(ANSWERS_A))
    b = run_experiment(_dataset("two"), _target(ANSWERS_A))
    with pytest.raises(ValueError, match="different datasets"):
        compare_experiments(a, b)


def test_demo_agent_vs_baseline_on_demo_dataset():
    from database.connection import PROJECT_ROOT
    with session_scope() as s:
        load_jsonl_file(s, PROJECT_ROOT / "datasets" / "demo_qa.jsonl")
    base = run_experiment("demo_qa", FunctionTarget(baseline_answer, name="baseline-agent"))
    agent = run_experiment("demo_qa", DemoAgent(llm=MockLLM()))
    c = compare_experiments(base, agent)
    assert c["counts"]["improved"] >= 4  # tool questions the baseline cannot answer
    assert c["counts"]["regressed"] >= 1  # division by zero: baseline handles it, the agent errors


# ---------------------------------------------------------------- API
def test_experiment_api_flow(monkeypatch):
    from app import main
    monkeypatch.setattr(main, "_agents", {"v1": DemoAgent(llm=MockLLM())})
    client = TestClient(main.app)
    body = {"name": "api-ds", "items": ITEMS}
    assert client.post("/datasets", json=body).status_code == 201
    assert client.post("/datasets", json=body).status_code == 409
    assert client.post("/datasets", json={"name": "bad", "items": [{"input": ""}]}).status_code == 422
    assert client.get("/datasets/api-ds").json()["items"][2]["eval_config"] == {"expected": "hello"}

    a = client.post("/experiments", json={"dataset": "api-ds", "agent": "baseline"})
    b = client.post("/experiments", json={"dataset": "api-ds", "agent": "demo"})
    assert a.status_code == b.status_code == 201
    assert len(a.json()["results"]) == 3
    assert client.post("/experiments", json={"dataset": "nope"}).status_code == 404
    assert client.post("/experiments", json={"dataset": "api-ds", "prompt_version": "v9"}).status_code == 422

    listed = client.get("/experiments", params={"dataset": "api-ds"}).json()
    assert {e["id"] for e in listed} == {a.json()["id"], b.json()["id"]}
    cmp = client.get("/experiments/compare", params={"baseline": a.json()["id"], "candidate": b.json()["id"]})
    assert cmp.status_code == 200 and len(cmp.json()["items"]) == 3
    assert client.get("/experiments/compare", params={"baseline": "x", "candidate": "y"}).status_code == 404
