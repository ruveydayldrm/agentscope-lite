"""Evaluation engine.

Two clearly separated families (stored in `evaluations.kind`):
  * deterministic - pure functions, reproducible, no network.
  * llm_judge     - a model's *estimate*, not ground truth; requires a live provider (never mocked).

An evaluator that cannot produce an honest score (unknown latency/cost, unparsable
judge output, ...) raises NotEvaluable; it is reported as *skipped*, not as a failure.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import jsonschema
from pydantic import BaseModel, Field, ValidationError

from agents.llm import BaseLLM, get_llm
from database.connection import session_scope
from database.models import Evaluation, Execution
from monitoring.trace import utcnow

_STOPWORDS = set(
    "a an the is are was were be to of in on at for and or what how why who when which do does did "
    "can could would should i you it this that with from by as me my your please tell".split()
)


class NotEvaluable(Exception):
    """The evaluator has no honest basis for a score."""


@dataclass
class EvalInput:
    question: str
    output: str
    context: str = ""  # e.g. tool results; used by groundedness / tool-usage judges
    duration_ms: Optional[float] = None
    cost_usd: Optional[float] = None


@dataclass
class EvalResult:
    evaluator: str
    score: float  # normalized 0..1
    passed: bool
    kind: str = "deterministic"
    reasoning: Optional[str] = None
    judge_model: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvalReport:
    results: list[EvalResult] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)  # evaluator -> reason

    def to_dict(self) -> dict:
        return {"results": [r.to_dict() for r in self.results], "skipped": self.skipped}


class EvalConfig(BaseModel):
    """What to check. Everything is optional; length and relevance always run."""

    expected: Optional[str] = None
    contains: list[str] = []
    keywords: list[str] = []
    keyword_threshold: float = Field(1.0, ge=0, le=1)
    regex: Optional[str] = Field(None, max_length=500)
    expect_json: bool = False
    json_schema: Optional[dict[str, Any]] = None
    min_chars: int = Field(1, ge=0)
    max_chars: int = Field(2000, ge=1)
    max_latency_ms: Optional[float] = Field(None, gt=0)
    max_cost_usd: Optional[float] = Field(None, ge=0)
    custom: list[str] = []
    judge_criteria: list[str] = []


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9çğıöşü]+", text.lower()) if t not in _STOPWORDS}


# ---------------------------------------------------------------- deterministic
def exact_match(output: str, expected: str, case_sensitive: bool = False) -> EvalResult:
    a, b = output.strip(), expected.strip()
    ok = a == b if case_sensitive else a.lower() == b.lower()
    return EvalResult("exact_match", float(ok), ok, details={"expected": expected})


def contains(output: str, required: Sequence[str], case_sensitive: bool = False) -> EvalResult:
    """All required substrings must be present (binary)."""
    hay = output if case_sensitive else output.lower()
    missing = [s for s in required if (s if case_sensitive else s.lower()) not in hay]
    return EvalResult("contains", float(not missing), not missing, details={"missing": missing})


def keyword_match(output: str, keywords: Sequence[str], threshold: float = 1.0) -> EvalResult:
    """Keyword coverage: fraction of keywords found, passes at `threshold`."""
    if not keywords:
        return EvalResult("keyword_match", 1.0, True, details={"found": [], "missing": []})
    low = output.lower()
    found = [k for k in keywords if k.lower() in low]
    score = len(found) / len(keywords)
    return EvalResult("keyword_match", score, score >= threshold,
                      details={"found": found, "missing": [k for k in keywords if k not in found]})


def regex_match(output: str, pattern: str) -> EvalResult:
    try:
        match = re.search(pattern, output)
    except re.error as exc:
        raise NotEvaluable(f"invalid regex: {exc}") from exc
    return EvalResult("regex_match", float(bool(match)), bool(match),
                      details={"pattern": pattern, "match": match.group(0) if match else None})


def response_length(output: str, min_chars: int = 1, max_chars: int = 2000) -> EvalResult:
    n = len(output.strip())
    if n < min_chars:
        score = n / min_chars
    elif n > max_chars:
        score = max_chars / n
    else:
        score = 1.0
    return EvalResult("response_length", round(score, 4), min_chars <= n <= max_chars,
                      details={"chars": n, "min": min_chars, "max": max_chars})


def json_validity(output: str) -> EvalResult:
    try:
        json.loads(output)
        return EvalResult("json_validity", 1.0, True)
    except (json.JSONDecodeError, TypeError) as exc:
        return EvalResult("json_validity", 0.0, False, details={"error": str(exc)})


def json_schema_validation(output: str, schema: dict[str, Any]) -> EvalResult:
    try:
        jsonschema.Draft202012Validator.check_schema(schema)
    except jsonschema.SchemaError as exc:
        raise NotEvaluable(f"invalid JSON schema: {exc.message}") from exc
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        return EvalResult("json_schema", 0.0, False, details={"error": f"not JSON: {exc}"})
    errors = [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
              for e in jsonschema.Draft202012Validator(schema).iter_errors(data)]
    return EvalResult("json_schema", float(not errors), not errors, details={"errors": errors[:10]})


def relevance_score(question: str, output: str, threshold: float = 0.3) -> EvalResult:
    """Lexical relevance: share of the question's content words that appear in the answer.
    Cheap and transparent, but blind to synonyms - use the LLM judge for semantics."""
    q = _tokens(question)
    if not q:
        raise NotEvaluable("question has no content words")
    overlap = q & _tokens(output)
    score = len(overlap) / len(q)
    return EvalResult("relevance", round(score, 4), score >= threshold,
                      details={"overlap": sorted(overlap), "question_terms": len(q)})


def latency_threshold(duration_ms: Optional[float], max_ms: float) -> EvalResult:
    if duration_ms is None:
        raise NotEvaluable("latency unknown")
    ok = duration_ms <= max_ms
    return EvalResult("latency_threshold", float(ok), ok, details={"duration_ms": round(duration_ms, 2), "max_ms": max_ms})


def cost_threshold(cost_usd: Optional[float], max_usd: float) -> EvalResult:
    if cost_usd is None:
        raise NotEvaluable("cost unknown (no token usage reported or model not priced)")
    ok = cost_usd <= max_usd
    return EvalResult("cost_threshold", float(ok), ok, details={"cost_usd": cost_usd, "max_usd": max_usd})


# ---------------------------------------------------------------- custom evaluators
# Developers register their own Python functions in-process. Only code that is part of
# the deployment is ever executed: evaluator *names* come from requests, never code.
CUSTOM_EVALUATORS: dict[str, Callable[[EvalInput], EvalResult]] = {}


def register_evaluator(name: str) -> Callable:
    def decorator(fn: Callable[[EvalInput], EvalResult]) -> Callable[[EvalInput], EvalResult]:
        CUSTOM_EVALUATORS[name] = fn
        return fn
    return decorator


# ---------------------------------------------------------------- LLM-as-a-judge
JUDGE_CRITERIA: dict[str, str] = {
    "relevance": "Does the answer directly address the question?",
    "correctness": "Is the answer factually and logically correct?",
    "helpfulness": "Would the answer actually help the user accomplish their goal?",
    "groundedness": "Is every claim supported by the CONTEXT? Unsupported claims lower the score.",
    "instruction_following": "Does the answer follow the explicit instructions and constraints in the question?",
    "hallucination_risk": "5 = nothing fabricated; 1 = clearly invented facts, numbers or sources.",
    "tool_usage": "Given the tools used (see CONTEXT), was the tool choice appropriate and its result used correctly?",
}

JUDGE_PROMPT = """You are an impartial evaluator. Criterion: {criterion} - {description}

QUESTION:
{question}

CONTEXT (tool results / retrieved data, may be empty):
{context}

ANSWER:
{answer}

Rate the ANSWER on this criterion from 1 (very poor) to 5 (excellent).
Reply with JSON only: {{"score": <integer 1-5>, "reasoning": "<one or two sentences>"}}"""


class JudgeVerdict(BaseModel):
    """Structured judge output; out-of-range scores are rejected, not clamped."""

    score: int = Field(ge=1, le=5)
    reasoning: str = Field(min_length=1, max_length=2000)


class LLMJudge:
    def __init__(self, llm: BaseLLM, pass_threshold: int = 4) -> None:
        if llm.is_mock:
            raise ValueError("LLM-as-a-Judge needs a live provider; mock judgments would be fabricated.")
        self.llm = llm
        self.pass_threshold = pass_threshold

    def evaluate(self, item: EvalInput, criterion: str) -> EvalResult:
        if criterion not in JUDGE_CRITERIA:
            raise NotEvaluable(f"unknown criterion '{criterion}'")
        resp = self.llm.complete(JUDGE_PROMPT.format(
            criterion=criterion, description=JUDGE_CRITERIA[criterion], question=item.question,
            context=item.context or "(none)", answer=item.output))
        match = re.search(r"\{.*\}", resp.text, re.S)
        try:
            verdict = JudgeVerdict.model_validate_json(match.group(0) if match else resp.text)
        except ValidationError as exc:
            raise NotEvaluable(f"judge output failed validation: {exc.errors()[0]['msg']}") from exc
        return EvalResult(
            f"llm_judge:{criterion}", (verdict.score - 1) / 4, verdict.score >= self.pass_threshold,
            kind="llm_judge", reasoning=verdict.reasoning, judge_model=resp.model,
            details={"raw_score": verdict.score, "scale": "1-5", "judge_input_tokens": resp.input_tokens,
                     "judge_output_tokens": resp.output_tokens},
        )


def get_judge() -> Optional[LLMJudge]:
    """A judge on the configured provider, or None in mock mode."""
    llm = get_llm()
    return None if llm.is_mock else LLMJudge(llm)


# ---------------------------------------------------------------- suite
def run_suite(item: EvalInput, config: EvalConfig, judge: Optional[LLMJudge] = None) -> EvalReport:
    checks: list[tuple[str, Callable[[], EvalResult]]] = [
        ("response_length", lambda: response_length(item.output, config.min_chars, config.max_chars)),
        ("relevance", lambda: relevance_score(item.question, item.output)),
    ]
    if config.expected is not None:
        checks.append(("exact_match", lambda: exact_match(item.output, config.expected)))  # type: ignore[arg-type]
    if config.contains:
        checks.append(("contains", lambda: contains(item.output, config.contains)))
    if config.keywords:
        checks.append(("keyword_match", lambda: keyword_match(item.output, config.keywords, config.keyword_threshold)))
    if config.regex:
        checks.append(("regex_match", lambda: regex_match(item.output, config.regex)))  # type: ignore[arg-type]
    if config.expect_json:
        checks.append(("json_validity", lambda: json_validity(item.output)))
    if config.json_schema is not None:
        checks.append(("json_schema", lambda: json_schema_validation(item.output, config.json_schema)))  # type: ignore[arg-type]
    if config.max_latency_ms is not None:
        checks.append(("latency_threshold", lambda: latency_threshold(item.duration_ms, config.max_latency_ms)))  # type: ignore[arg-type]
    if config.max_cost_usd is not None:
        checks.append(("cost_threshold", lambda: cost_threshold(item.cost_usd, config.max_cost_usd)))  # type: ignore[arg-type]
    for name in config.custom:
        fn = CUSTOM_EVALUATORS.get(name)
        checks.append((name, (lambda f=fn: f(item)) if fn else _raise(f"custom evaluator '{name}' not registered")))
    for criterion in config.judge_criteria:
        if judge is None:
            checks.append((f"llm_judge:{criterion}", _raise("no live LLM provider configured for judging")))
        else:
            checks.append((f"llm_judge:{criterion}", lambda c=criterion: judge.evaluate(item, c)))

    report = EvalReport()
    for name, check in checks:
        try:
            report.results.append(check())
        except NotEvaluable as exc:
            report.skipped[name] = str(exc)
    return report


def _raise(reason: str) -> Callable[[], EvalResult]:
    def fail() -> EvalResult:
        raise NotEvaluable(reason)
    return fail


# ---------------------------------------------------------------- persistence
def evaluate_execution(execution_id: str, config: Optional[EvalConfig] = None,
                       judge: Optional[LLMJudge] = None) -> EvalReport:
    """Run evaluators on a stored execution and persist the results."""
    config = config or EvalConfig()
    with session_scope() as session:
        execution = session.get(Execution, execution_id)
        if execution is None:
            raise KeyError(f"execution {execution_id} not found")
        context = "\n".join(f"{s.name}: input={s.input!r} output={s.output!r}"
                            for s in execution.spans if s.kind == "tool")
        item = EvalInput(execution.user_input, execution.agent_output or "", context,
                         execution.duration_ms, execution.estimated_cost)
        report = run_suite(item, config, judge)
        now = utcnow()
        session.add_all(
            Evaluation(execution_id=execution_id, evaluator=r.evaluator, kind=r.kind, score=r.score,
                       passed=r.passed, reasoning=r.reasoning, judge_model=r.judge_model,
                       details=r.details, created_at=now)
            for r in report.results
        )
    return report
