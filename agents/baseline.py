"""Rule-based baseline: arithmetic only, no LLM, no graph.

Experiments compare the LangGraph agent against it to answer a real question:
does the agent beat the simplest thing that could work?
"""
from __future__ import annotations

from agents.demo_agent import calculator, heuristic_route
from experiments.runner import FunctionTarget

BASELINE_VERSION = "0.1.0"


def baseline_answer(question: str) -> str:
    tool, tool_input = heuristic_route(question)
    if tool != "calculator":
        return "I can only answer arithmetic questions."
    try:
        return f"The answer is {calculator(tool_input)}."
    except ZeroDivisionError:
        return "That expression divides by zero, so it has no value."


def baseline_target() -> FunctionTarget:
    return FunctionTarget(baseline_answer, name="baseline-agent", version=BASELINE_VERSION)
