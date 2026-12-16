"""Evaluation engine.

Two clearly separated families (stored in `evaluations.kind`):
  * deterministic - pure functions, reproducible, no network.
  * llm_judge     - a model's opinion; requires a live provider (never mocked).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

from agents.llm import BaseLLM
from database.connection import session_scope
from database.models import Evaluation, Execution
from monitoring.trace import utcnow

_STOPWORDS = set(
    "a an the is are was were be to of in on at for and or what how why who when which do does did "
    "can could would should i you it this that with from by as me my your please tell".split()
)


@dataclass
class EvalResult:
    evaluator: str
    score: float  # normalized 0..1
    passed: bool
    kind: str = "deterministic"
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9çğıöşü]+", text.lower()) if t not in _STOPWORDS}


# ---------------------------------------------------------------- deterministic
def exact_match(output: str, expected: str, case_sensitive: bool = False) -> EvalResult:
    a, b = output.strip(), expected.strip()
    ok = a == b if case_sensitive else a.lower() == b.lower()
    return EvalResult("exact_match", float(ok), ok, details={"expected": expected})


def keyword_match(output: str, keywords: Sequence[str], threshold: float = 1.0) -> EvalResult:
    if not keywords:
        return EvalResult("keyword_match", 1.0, True, details={"found": [], "missing": []})
    low = output.lower()
    found = [k for k in keywords if k.lower() in low]
    score = len(found) / len(keywords)
    return EvalResult("keyword_match", score, score >= threshold,
                      details={"found": found, "missing": [k for k in keywords if k not in found]})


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


def relevance_score(question: str, output: str, threshold: float = 0.3) -> EvalResult:
    """Lexical relevance: share of the question's content words that appear in the answer.
    Cheap and transparent, but blind to synonyms - use the LLM judge for semantics."""
    q = _tokens(question)
    if not q:
        return EvalResult("relevance", 1.0, True, details={"note": "no content words in question"})
    overlap = q & _tokens(output)
    score = len(overlap) / len(q)
    return EvalResult("relevance", round(score, 4), score >= threshold,
                      details={"overlap": sorted(overlap), "question_terms": len(q)})


def run_deterministic_suite(question: str, output: str, expected: Optional[str] = None,
                            keywords: Optional[Sequence[str]] = None, expect_json: bool = False) -> list[EvalResult]:
    results = [response_length(output), relevance_score(question, output)]
    if expected is not None:
        results.append(exact_match(output, expected))
    if keywords:
        results.append(keyword_match(output, keywords))
    if expect_json:
        results.append(json_validity(output))
    return results


# ---------------------------------------------------------------- LLM-as-a-judge
JUDGE_PROMPT = """Rate how well the ANSWER addresses the QUESTION (correctness, relevance, clarity).
QUESTION: {question}
ANSWER: {answer}
Reply with JSON only: {{"score": <integer 1-5>, "reasoning": "<one sentence>"}}"""


class LLMJudge:
    def __init__(self, llm: BaseLLM, pass_threshold: int = 4) -> None:
        if llm.is_mock:
            raise ValueError("LLM-as-a-Judge needs a live provider; mock judgments would be fabricated.")
        self.llm = llm
        self.pass_threshold = pass_threshold

    def evaluate(self, question: str, output: str) -> EvalResult:
        resp = self.llm.complete(JUDGE_PROMPT.format(question=question, answer=output))
        match = re.search(r"\{.*\}", resp.text, re.S)
        try:
            data = json.loads(match.group(0)) if match else {}
            raw = int(data["score"])
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            return EvalResult("llm_judge", 0.0, False, kind="llm_judge",
                              details={"error": "unparsable judge output", "raw": resp.text[:500]})
        raw = min(max(raw, 1), 5)
        return EvalResult("llm_judge", (raw - 1) / 4, raw >= self.pass_threshold, kind="llm_judge",
                          details={"raw_score": raw, "reasoning": data.get("reasoning"), "judge_model": resp.model,
                                   "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens})


# ---------------------------------------------------------------- persistence
def evaluate_execution(execution_id: str, expected: Optional[str] = None, keywords: Optional[Sequence[str]] = None,
                       expect_json: bool = False, judge: Optional[LLMJudge] = None) -> list[EvalResult]:
    """Run evaluators on a stored execution and persist the results."""
    with session_scope() as session:
        execution = session.get(Execution, execution_id)
        if execution is None:
            raise KeyError(f"execution {execution_id} not found")
        output = execution.agent_output or ""
        results = run_deterministic_suite(execution.user_input, output, expected, keywords, expect_json)
        if judge is not None:
            results.append(judge.evaluate(execution.user_input, output))
        now = utcnow()
        session.add_all(
            Evaluation(execution_id=execution_id, evaluator=r.evaluator, kind=r.kind, score=r.score,
                       passed=r.passed, details=r.details, created_at=now)
            for r in results
        )
    return results
