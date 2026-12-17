"""Generate real execution records: runs the LangGraph demo agent (both prompt versions)
plus a plain-Python agent instrumented with @tracker.track (framework independence).

    python examples/run_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from agents.baseline import baseline_target  # noqa: E402
from agents.demo_agent import DemoAgent  # noqa: E402
from database.connection import PROJECT_ROOT, session_scope  # noqa: E402
from database.models import Dataset, Experiment, ModelPrice  # noqa: E402
from evaluation.evaluators import EvalConfig, evaluate_execution, get_judge  # noqa: E402
from experiments import compare_experiments, load_jsonl_file, run_experiment  # noqa: E402
from monitoring.pricing import load_pricing_file  # noqa: E402
from monitoring.tracker import tracker  # noqa: E402

# (question, evaluation config)
QUESTIONS = [
    ("What is (12 + 30) * 2?", EvalConfig(contains=["84"], max_latency_ms=1000)),
    ("Calculate 2 ^ 10 for me", EvalConfig(contains=["1024"], regex=r"\b1024\b")),
    ("What time is it now?", EvalConfig(regex=r"\d{2}:\d{2}:\d{2}")),
    ("How many words are in 'monitoring makes agents reliable'?", EvalConfig(contains=["4"])),
    ("What is 10 / 0?", EvalConfig()),  # real failure: ZeroDivisionError inside the tool
    ("Explain what an AI agent is.", EvalConfig(keywords=["agent", "tool", "goal"], keyword_threshold=0.5)),
]


@tracker.track("keyword-extractor", mode="no_llm", agent_version="0.1.0")
def keyword_extractor(text: str) -> str:
    """Tiny rule-based agent: no LLM, but still traced end to end."""
    words = [w.strip(".,!?").lower() for w in text.split()]
    return ", ".join(sorted({w for w in words if len(w) > 6}))


def main() -> None:
    with session_scope() as s:
        if s.scalar(select(ModelPrice).limit(1)) is None:
            n = load_pricing_file(s, PROJECT_ROOT / "config" / "pricing.json")
            print(f"Loaded {n} example model prices from config/pricing.json (verify them before relying on costs).")

    judge = get_judge()
    for prompt_version in ("v1", "v2"):
        agent = DemoAgent(prompt_version=prompt_version)
        print(f"\n== demo-agent v{agent.version} · prompt {prompt_version} · provider {agent.llm.provider} "
              f"(mode={agent.mode})")
        for question, config in QUESTIONS:
            if judge:
                config = config.model_copy(update={"judge_criteria": ["relevance", "groundedness"]})
            result = agent.run(question)
            icon = "OK " if result.status == "success" else "ERR"
            print(f"[{icon}] {result.duration_ms:7.1f} ms | {question}\n      -> {result.answer or result.error}")
            report = evaluate_execution(result.execution_id, config, judge)
            scores = ", ".join(f"{r.evaluator}={r.score:.2f}" for r in report.results)
            skipped = f" | skipped: {', '.join(report.skipped)}" if report.skipped else ""
            print(f"      eval: {scores}{skipped}")

    for text in ["Observability turns agent behaviour into measurable signals.",
                 "Deterministic evaluators complement language model judgments."]:
        keyword_extractor(text)
    run_experiments()
    print("\nDone. Start the dashboard with:  streamlit run app/dashboard.py")


def run_experiments() -> None:
    """Dataset -> three experiments -> item-by-item comparison."""
    with session_scope() as s:
        if s.scalar(select(Dataset).where(Dataset.name == "demo_qa")) is None:
            load_jsonl_file(s, PROJECT_ROOT / "datasets" / "demo_qa.jsonl",
                            description="Arithmetic, tool use, an edge case and one open question.")
    print("\n== experiments on dataset 'demo_qa'")
    ids = {}
    for label, target in [("baseline", baseline_target()),
                          ("agent v1", DemoAgent(prompt_version="v1")),
                          ("agent v2", DemoAgent(prompt_version="v2"))]:
        ids[label] = run_experiment("demo_qa", target, name=f"demo_qa · {label}")
        with session_scope() as s:
            sm = s.get(Experiment, ids[label]).summary
        print(f"   {label:9} pass rate {sm['pass_rate']:.0%}  errors {sm['errors']}  p50 {sm['p50_latency_ms']:.1f} ms")
    c = compare_experiments(ids["baseline"], ids["agent v1"])
    print(f"   baseline -> agent v1: {c['counts']}")


if __name__ == "__main__":
    main()
