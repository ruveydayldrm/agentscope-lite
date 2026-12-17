"""Example LangGraph agent: route -> (tool) -> respond, fully traced by AgentScope.

Graph:   START -> route -> [tool, if needed] -> respond -> END
"""
from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from agents.llm import BaseLLM, get_llm
from monitoring.tracker import AgentTracker, ExecutionContext, tracker as default_tracker

# ---------------------------------------------------------------- tools
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Safe arithmetic (AST-based, no eval)."""
    value = _eval(ast.parse(expression.replace("^", "**"), mode="eval").body)
    return str(int(value)) if float(value).is_integer() else f"{value:.6g}"


def clock(_: str = "") -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def word_count(text: str) -> str:
    return str(len(text.split()))


TOOLS = {"calculator": calculator, "clock": clock, "word_count": word_count}

# ---------------------------------------------------------------- routing
_MATH = re.compile(r"[\d.\s+\-*/()%^]{3,}")
ROUTER_SYSTEM = (
    "Decide whether a tool is needed to answer the user. Tools: "
    "calculator(arithmetic expression), clock(no input), word_count(text). "
    'Reply with JSON only: {"tool": "calculator" | "clock" | "word_count" | null, "input": "<string>"}'
)
# Versioned system prompts: every execution records which one produced it.
ANSWER_PROMPTS = {
    "v1": "You are a concise assistant. If a tool result is given, base the answer on it.",
    "v2": ("You are a precise assistant. Answer in one or two sentences. If a tool result is given, "
           "state the result explicitly and do not add facts that are not in it."),
}
AGENT_VERSION = "1.1.0"


def heuristic_route(question: str) -> tuple[Optional[str], str]:
    """Rule-based router used in mock mode and as a fallback for unparsable LLM output."""
    for candidate in _MATH.findall(question):
        if re.search(r"\d\s*[+\-*/%^]\s*[\d(]", candidate):
            return "calculator", candidate.strip()
    if re.search(r"\b(time|date|today|saat|tarih)\b", question, re.I):
        return "clock", ""
    if re.search(r"how many words|count (the )?words|kelime", question, re.I):
        quoted = re.search(r"[\"'“](.+?)[\"'”]", question)
        return "word_count", quoted.group(1) if quoted else question
    return None, ""


class AgentState(TypedDict, total=False):
    question: str
    tool: Optional[str]
    tool_input: str
    tool_result: Optional[str]
    answer: str


@dataclass
class AgentRunResult:
    execution_id: str
    status: str
    answer: Optional[str]
    error: Optional[str]
    mode: str
    duration_ms: Optional[float]


class DemoAgent:
    name = "demo-agent"

    version = AGENT_VERSION

    def __init__(self, llm: Optional[BaseLLM] = None, tracker: Optional[AgentTracker] = None,
                 prompt_version: str = "v1") -> None:
        if prompt_version not in ANSWER_PROMPTS:
            raise ValueError(f"unknown prompt_version '{prompt_version}', choose from {sorted(ANSWER_PROMPTS)}")
        self.llm = llm or get_llm()
        self.tracker = tracker or default_tracker
        self.prompt_version = prompt_version
        self.graph = self._build_graph()

    @property
    def mode(self) -> str:
        return "mock" if self.llm.is_mock else "live"

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("route", self._route)
        g.add_node("tool", self._tool)
        g.add_node("respond", self._respond)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", lambda s: "tool" if s.get("tool") else "respond",
                                {"tool": "tool", "respond": "respond"})
        g.add_edge("tool", "respond")
        g.add_edge("respond", END)
        return g.compile()

    # -- nodes: the ExecutionContext travels via LangGraph's config, keeping nodes thread-safe
    def _route(self, state: AgentState, config: RunnableConfig) -> AgentState:
        ctx: ExecutionContext = config["configurable"]["ctx"]
        with ctx.span("route", kind="router", input=state["question"]) as span:
            if self.llm.is_mock:
                tool, tool_input = heuristic_route(state["question"])
                span.attributes["strategy"] = "heuristic"
            else:
                tool, tool_input = self._llm_route(ctx, state["question"])
                span.attributes["strategy"] = "llm"
            span.set_output({"tool": tool, "tool_input": tool_input})
        return {"tool": tool, "tool_input": tool_input}

    def _llm_route(self, ctx: ExecutionContext, question: str) -> tuple[Optional[str], str]:
        with ctx.span("llm_call", kind="llm", input=question, purpose="routing") as span:
            resp = self.llm.complete(question, system=ROUTER_SYSTEM)
            ctx.record_usage(resp.model, resp.input_tokens, resp.output_tokens)
            span.set_output(resp.text)
        try:
            data = json.loads(re.search(r"\{.*\}", resp.text, re.S).group(0))  # type: ignore[union-attr]
            tool = data.get("tool")
            return (tool, str(data.get("input") or "")) if tool in TOOLS else (None, "")
        except (AttributeError, json.JSONDecodeError):
            return heuristic_route(question)

    def _tool(self, state: AgentState, config: RunnableConfig) -> AgentState:
        ctx: ExecutionContext = config["configurable"]["ctx"]
        name = state["tool"]
        with ctx.span(f"tool:{name}", kind="tool", input=state.get("tool_input", "")) as span:
            result = TOOLS[name](state.get("tool_input", ""))  # type: ignore[index]
            span.set_output(result)
        return {"tool_result": result}

    def _respond(self, state: AgentState, config: RunnableConfig) -> AgentState:
        ctx: ExecutionContext = config["configurable"]["ctx"]
        prompt = f"Question: {state['question']}\n"
        if state.get("tool_result") is not None:
            prompt += f"Tool result ({state['tool']}): {state['tool_result']}\n"
        prompt += "Answer:"
        with ctx.span("final_response", kind="response", input=prompt) as response_span:
            with ctx.span("llm_call", kind="llm", input=prompt, purpose="answer",
                          system_prompt=self.prompt_version) as llm_span:
                resp = self.llm.complete(prompt, system=ANSWER_PROMPTS[self.prompt_version])
                ctx.record_usage(resp.model, resp.input_tokens, resp.output_tokens)
                llm_span.set_output(resp.text)
            response_span.set_output(resp.text)
        return {"answer": resp.text}

    def run(self, question: str) -> AgentRunResult:
        ctx: Optional[ExecutionContext] = None
        try:
            with self.tracker.execution(self.name, question, mode=self.mode, agent_version=self.version,
                                        prompt_version=self.prompt_version) as ctx:
                final = self.graph.invoke({"question": question}, config={"configurable": {"ctx": ctx}})
                ctx.set_output(final["answer"])
        except Exception:
            pass  # already recorded as status="error" by the tracker
        assert ctx is not None
        return AgentRunResult(ctx.id, ctx.status, ctx.output, ctx.error, ctx.mode, ctx.duration_ms)
