import json

import pytest
from sqlalchemy import create_engine, text

from agents.llm import LLMResponse, MockLLM
from database import connection
from database.connection import session_scope
from database.models import Evaluation
from evaluation.evaluators import (EvalConfig, EvalInput, EvalResult, LLMJudge, NotEvaluable, contains,
                                   cost_threshold, evaluate_execution, exact_match, json_schema_validation,
                                   json_validity, keyword_match, latency_threshold, regex_match,
                                   register_evaluator, relevance_score, response_length, run_suite)
from monitoring import redaction
from monitoring.metrics import agent_comparison, summarize
from monitoring.pricing import calculate_cost, load_pricing_file, lookup_price, set_model_price
from monitoring.tracker import AgentTracker

tracker = AgentTracker()


# ---------------------------------------------------------------- pricing
def test_pricing_lookup_and_cost(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"models": {"gpt-4o-mini": {"input": 0.15, "output": 0.6, "source": "x", "as_of": "d"}}}))
    with session_scope() as s:
        assert load_pricing_file(s, f) == 1
    with session_scope() as s:
        price = lookup_price(s, "gpt-4o-mini-2024-07-18")  # prefix match for dated variants
        assert price.model == "gpt-4o-mini" and price.source == "x" and price.price_as_of == "d"
        assert calculate_cost(1_000_000, 1_000_000, price) == pytest.approx(0.75)
        assert lookup_price(s, "unknown-model") is None
    assert calculate_cost(10, 10, None) is None
    assert calculate_cost(None, 10, price) is None


def test_pricing_requires_source():
    with session_scope() as s, pytest.raises(ValueError):
        set_model_price(s, "m", 1, 1, source=" ")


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


def test_contains_vs_keyword_coverage():
    assert contains("The answer is 84", ["answer", "84"]).passed
    r = contains("The answer is 84", ["84", "pizza"])
    assert not r.passed and r.details["missing"] == ["pizza"]
    k = keyword_match("The answer is 84", ["84", "answer", "pizza"], threshold=0.6)
    assert k.score == pytest.approx(2 / 3) and k.passed


def test_regex():
    assert regex_match("at 12:30:01", r"\d{2}:\d{2}:\d{2}").passed
    assert not regex_match("no time", r"\d+").passed
    with pytest.raises(NotEvaluable):
        regex_match("x", "(unclosed")


def test_response_length():
    assert response_length("hello", 1, 10).score == 1.0
    too_long = response_length("x" * 20, 1, 10)
    assert not too_long.passed and too_long.score == 0.5
    assert not response_length("", 1, 10).passed


def test_json_validity_and_schema():
    assert json_validity('{"a": 1}').passed
    assert not json_validity("{a: 1}").passed
    schema = {"type": "object", "required": ["name"], "properties": {"age": {"type": "integer"}}}
    assert json_schema_validation('{"name": "x", "age": 3}', schema).passed
    bad = json_schema_validation('{"age": "old"}', schema)
    assert not bad.passed and len(bad.details["errors"]) == 2
    with pytest.raises(NotEvaluable):
        json_schema_validation("{}", {"type": "not-a-type"})


def test_relevance():
    assert relevance_score("What is the capital of France?", "The capital of France is Paris.").score == 1.0
    assert relevance_score("What is the capital of France?", "I like pizza.").score == 0.0


def test_thresholds_skip_when_unknown():
    assert latency_threshold(120, 200).passed and not latency_threshold(300, 200).passed
    assert cost_threshold(0.001, 0.01).passed
    with pytest.raises(NotEvaluable):
        cost_threshold(None, 0.01)


def test_suite_reports_skipped_instead_of_failing():
    report = run_suite(EvalInput("q?", "answer", duration_ms=None, cost_usd=None),
                       EvalConfig(max_latency_ms=100, max_cost_usd=0.1, judge_criteria=["relevance"],
                                  custom=["missing"]))
    assert {"latency_threshold", "cost_threshold", "llm_judge:relevance", "missing"} <= set(report.skipped)
    assert all(r.evaluator not in report.skipped for r in report.results)


def test_custom_evaluator():
    @register_evaluator("ends_with_period")
    def _ends(item: EvalInput) -> EvalResult:
        ok = item.output.endswith(".")
        return EvalResult("ends_with_period", float(ok), ok)

    report = run_suite(EvalInput("q", "Done."), EvalConfig(custom=["ends_with_period"]))
    assert any(r.evaluator == "ends_with_period" and r.passed for r in report.results)


def test_evaluate_execution_persists_with_tool_context():
    with tracker.execution("a", "What is 2+2?") as run:
        with run.span("tool:calculator", kind="tool", input="2+2") as sp:
            sp.set_output("4")
        run.set_output("4")
    report = evaluate_execution(run.id, EvalConfig(expected="4", contains=["4"]))
    assert {r.evaluator for r in report.results} >= {"exact_match", "contains", "response_length"}
    with session_scope() as s:
        rows = s.query(Evaluation).filter_by(execution_id=run.id).all()
        assert len(rows) == len(report.results) and all(r.kind == "deterministic" for r in rows)


# ---------------------------------------------------------------- LLM judge
class FakeJudgeLLM(MockLLM):
    is_mock = False  # stands in for a live provider in tests

    def __init__(self, reply: str):
        super().__init__("judge-model")
        self.reply, self.prompts = reply, []

    def complete(self, prompt, system=""):
        self.prompts.append(prompt)
        return LLMResponse(self.reply, "judge-model", 10, 5)


def test_llm_judge_structured_output():
    llm = FakeJudgeLLM('Sure! {"score": 5, "reasoning": "Uses the tool result."}')
    r = LLMJudge(llm).evaluate(EvalInput("q", "a", context="tool:calc -> 4"), "groundedness")
    assert (r.kind, r.evaluator, r.score, r.passed) == ("llm_judge", "llm_judge:groundedness", 1.0, True)
    assert r.reasoning == "Uses the tool result." and r.judge_model == "judge-model"
    assert "tool:calc -> 4" in llm.prompts[0]  # context reaches the judge


@pytest.mark.parametrize("reply", ['{"score": 9, "reasoning": "x"}', "not json", '{"score": 3}'])
def test_llm_judge_rejects_invalid_output(reply):
    with pytest.raises(NotEvaluable):
        LLMJudge(FakeJudgeLLM(reply)).evaluate(EvalInput("q", "a"), "relevance")


def test_llm_judge_refuses_mock():
    with pytest.raises(ValueError):
        LLMJudge(MockLLM())


# ---------------------------------------------------------------- redaction & migration
def test_redaction_patterns_and_truncation(monkeypatch):
    out = redaction.redact("Authorization: Bearer abc.def.ghijklmnop, key sk-1234567890abcdefXYZ, AKIAABCDEFGHIJKLMNOP")
    assert "abc.def" not in out and "sk-1234" not in out and "AKIA" not in out
    monkeypatch.setattr(redaction, "MAX_PAYLOAD_CHARS", 10)
    assert redaction.redact("x" * 25).endswith("[truncated 15 chars]")
    monkeypatch.setattr(redaction, "ENABLED", False)
    assert redaction.redact("a@b.co") == "a@b.co"


def test_additive_migration_on_old_database(tmp_path):
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    old = create_engine(url)
    with old.begin() as c:  # schema of v1.0 without the new columns
        c.execute(text("CREATE TABLE spans (id VARCHAR(32) PRIMARY KEY, execution_id VARCHAR(32), "
                       "parent_id VARCHAR(32), name VARCHAR(100), kind VARCHAR(32), start_time DATETIME, "
                       "end_time DATETIME, duration_ms FLOAT, status VARCHAR(16), error TEXT, "
                       "model_name VARCHAR(100), input_tokens INTEGER, output_tokens INTEGER, attributes JSON)"))
    old.dispose()
    engine = connection.configure(url)
    with engine.connect() as c:
        cols = {r[1] for r in c.execute(text("PRAGMA table_info(spans)"))}
    assert {"input", "output", "estimated_cost"} <= cols
