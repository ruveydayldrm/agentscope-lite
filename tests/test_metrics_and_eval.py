import pytest

from agents.llm import LLMResponse, MockLLM
from database.connection import session_scope
from database.models import Evaluation
from evaluation.evaluators import (LLMJudge, evaluate_execution, exact_match, json_validity, keyword_match,
                                   relevance_score, response_length)
from monitoring.metrics import agent_comparison, calculate_cost, summarize
from monitoring.tracker import AgentTracker

tracker = AgentTracker()


# ---------------------------------------------------------------- cost
def test_cost_known_model_and_prefix():
    assert calculate_cost("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert calculate_cost("gpt-4o-mini-2024-07-18", 1_000_000, 0) == pytest.approx(0.15)


def test_cost_unknown_is_none():
    assert calculate_cost("unknown-model", 10, 10) is None
    assert calculate_cost("gpt-4o", None, 10) is None


# ---------------------------------------------------------------- aggregate metrics
def test_summary_from_db():
    for i in range(3):
        with tracker.execution("a", f"q{i}") as run:
            run.set_output("ok")
    with pytest.raises(RuntimeError):
        with tracker.execution("b", "q"):
            raise RuntimeError
    with session_scope() as s:
        summary = summarize(s)
        comp = {r["agent_name"]: r for r in agent_comparison(s)}
    assert (summary.total, summary.succeeded, summary.failed) == (4, 3, 1)
    assert summary.success_rate == 0.75 and summary.failure_rate == 0.25
    assert summary.avg_latency_ms is not None
    assert comp["a"]["success_rate"] == 1.0 and comp["b"]["success_rate"] == 0.0


# ---------------------------------------------------------------- deterministic evaluators
def test_exact_match():
    assert exact_match("  Paris ", "paris").passed
    assert not exact_match("Paris", "paris", case_sensitive=True).passed


def test_keyword_match():
    r = keyword_match("The answer is 84", ["84", "answer", "pizza"])
    assert r.score == pytest.approx(2 / 3) and not r.passed
    assert r.details["missing"] == ["pizza"]


def test_response_length():
    assert response_length("hello", 1, 10).score == 1.0
    too_long = response_length("x" * 20, 1, 10)
    assert not too_long.passed and too_long.score == 0.5
    assert not response_length("", 1, 10).passed


def test_json_validity():
    assert json_validity('{"a": 1}').passed
    assert not json_validity("{a: 1}").passed


def test_relevance():
    assert relevance_score("What is the capital of France?", "The capital of France is Paris.").score == 1.0
    assert relevance_score("What is the capital of France?", "I like pizza.").score == 0.0


def test_evaluate_execution_persists_deterministic_kind():
    with tracker.execution("a", "What is 2+2?") as run:
        run.set_output("4")
    results = evaluate_execution(run.id, expected="4", keywords=["4"])
    assert {r.evaluator for r in results} >= {"exact_match", "keyword_match", "response_length", "relevance"}
    with session_scope() as s:
        rows = s.query(Evaluation).filter_by(execution_id=run.id).all()
        assert len(rows) == len(results) and all(r.kind == "deterministic" for r in rows)


# ---------------------------------------------------------------- LLM judge
class FakeJudgeLLM(MockLLM):
    is_mock = False  # stands in for a live provider in tests

    def complete(self, prompt, system=""):
        return LLMResponse('{"score": 5, "reasoning": "correct"}', "judge-model", 10, 5)


def test_llm_judge_is_labeled_and_normalized():
    r = LLMJudge(FakeJudgeLLM()).evaluate("q", "a")
    assert r.kind == "llm_judge" and r.score == 1.0 and r.passed


def test_llm_judge_refuses_mock():
    with pytest.raises(ValueError):
        LLMJudge(MockLLM())
