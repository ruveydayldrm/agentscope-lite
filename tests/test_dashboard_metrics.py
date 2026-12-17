from datetime import datetime, timedelta
from pathlib import Path

import pytest

from database.models import Execution
from monitoring.metrics import cost_breakdown, pick_bucket, summarize_rows, timeseries

T0 = datetime(2026, 1, 1, 12, 0, 0)


def _ex(minute, status="success", ms=10.0, model=None, cost=None, agent="a", tokens=None):
    return Execution(id=f"x{minute}{status}{ms}", agent_name=agent, user_input="q", status=status, mode="live",
                     start_time=T0 + timedelta(minutes=minute), duration_ms=ms, model_name=model,
                     estimated_cost=cost, input_tokens=tokens, output_tokens=tokens)


def test_percentiles_in_summary():
    s = summarize_rows([_ex(i, ms=float(v)) for i, v in enumerate(range(1, 101))])
    assert s.p50_latency_ms == pytest.approx(50.5)
    assert s.p90_latency_ms == pytest.approx(90.1)
    assert s.p95_latency_ms == pytest.approx(95.05)


def test_pick_bucket_scales_with_time_span():
    assert pick_bucket([_ex(0)]) == (60, "1min")
    assert pick_bucket([_ex(0), _ex(30)])[1] == "1min"
    assert pick_bucket([_ex(0), _ex(60 * 10)])[1] == "15min"
    assert pick_bucket([_ex(0), _ex(60 * 24 * 30)])[1] == "1d"


def test_timeseries_buckets_counts_and_latency():
    rows = [_ex(0, ms=10), _ex(0.5, ms=30, status="error"), _ex(2, ms=50)]
    series = timeseries(rows, bucket_seconds=60)
    assert [p["bucket"] for p in series] == [T0, T0 + timedelta(minutes=2)]
    assert (series[0]["succeeded"], series[0]["failed"]) == (1, 1)
    assert series[0]["p50_latency_ms"] == pytest.approx(20)
    assert series[1]["runs"] == 1
    assert timeseries([]) == []


def test_cost_breakdown_never_prices_unknown_as_zero():
    rows = [_ex(0, model="m1", cost=0.002, tokens=10), _ex(1, model="m1", cost=None),
            _ex(2, model="m2", cost=0.001, agent="b"), _ex(3)]
    by_model = {r["model_name"]: r for r in cost_breakdown(rows, "model_name")}
    assert by_model["m1"]["cost_usd"] == pytest.approx(0.002)
    assert (by_model["m1"]["priced_runs"], by_model["m1"]["unpriced_runs"]) == (1, 1)
    assert by_model["m1"]["tokens"] == 20
    assert by_model["(no model)"]["priced_runs"] == 0
    assert by_model["(no model)"]["cost_usd"] is None and by_model["(no model)"]["tokens"] is None
    by_agent = cost_breakdown(rows, "agent_name")
    assert by_agent[0]["agent_name"] == "a"  # most expensive first
    with pytest.raises(ValueError):
        cost_breakdown(rows, "user_input")


# ---------------------------------------------------------------- dashboard smoke test (headless)
APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture
def seeded():
    from agents.baseline import baseline_answer
    from agents.demo_agent import DemoAgent
    from agents.llm import MockLLM
    from database.connection import PROJECT_ROOT, session_scope
    from evaluation.evaluators import EvalConfig, evaluate_execution
    from experiments import FunctionTarget, load_jsonl_file, run_experiment

    agent = DemoAgent(llm=MockLLM())
    for q in ("What is 2 + 3?", "What is 1 / 0?"):
        evaluate_execution(agent.run(q).execution_id, EvalConfig(contains=["5"]))
    with session_scope() as s:
        load_jsonl_file(s, PROJECT_ROOT / "datasets" / "demo_qa.jsonl")
    run_experiment("demo_qa", FunctionTarget(baseline_answer, name="baseline-agent"))
    run_experiment("demo_qa", agent)


@pytest.mark.parametrize("page", ["overview", "traces", "experiments", "models"])
def test_dashboard_pages_render(seeded, page):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    import streamlit as st
    st.cache_data.clear()
    at = st_testing.AppTest.from_file(str(APP / "dashboard.py"), default_timeout=120).run()
    if page != "overview":
        at.switch_page(str(APP / "views" / f"{page}.py")).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.markdown) > 3
