"""Generate real execution records: runs the LangGraph demo agent plus a plain-Python
agent instrumented with the @tracker.track decorator (framework independence).

    python examples/run_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.demo_agent import DemoAgent  # noqa: E402
from evaluation.evaluators import evaluate_execution  # noqa: E402
from monitoring.tracker import tracker  # noqa: E402

# (question, expected exact answer or None, keywords)
QUESTIONS = [
    ("What is (12 + 30) * 2?", None, ["84"]),
    ("Calculate 2 ^ 10 for me", None, ["1024"]),
    ("What time is it now?", None, ["clock"]),
    ("How many words are in 'monitoring makes agents reliable'?", None, ["4"]),
    ("What is 10 / 0?", None, []),  # real failure: ZeroDivisionError inside the tool
    ("Explain what an AI agent is.", None, ["agent"]),
]


@tracker.track("keyword-extractor", mode="no_llm")
def keyword_extractor(text: str) -> str:
    """Tiny rule-based agent: no LLM, but still traced end to end."""
    words = [w.strip(".,!?").lower() for w in text.split()]
    return ", ".join(sorted({w for w in words if len(w) > 6}))


def main() -> None:
    agent = DemoAgent()
    print(f"LLM provider: {agent.llm.provider} (mode={agent.mode})\n")
    for question, expected, keywords in QUESTIONS:
        result = agent.run(question)
        icon = "OK " if result.status == "success" else "ERR"
        print(f"[{icon}] {result.duration_ms:7.1f} ms | {question}\n      -> {result.answer or result.error}")
        evals = evaluate_execution(result.execution_id, expected=expected, keywords=keywords)
        print("      eval: " + ", ".join(f"{e.evaluator}={e.score:.2f}" for e in evals))

    for text in ["Observability turns agent behaviour into measurable signals.",
                 "Deterministic evaluators complement language model judgments."]:
        keyword_extractor(text)
    print("\nDone. Start the dashboard with:  streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
