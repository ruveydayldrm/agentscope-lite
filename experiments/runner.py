"""Experiments: run an agent over a dataset, score every item, compare two runs.

Every item is a normal traced execution, so a failing item opens straight into its trace.
"""
from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from sqlalchemy import select

from database.connection import session_scope
from database.models import DatasetItem, Execution, Experiment, ExperimentResult
from evaluation.evaluators import EvalConfig, LLMJudge, evaluate_execution
from experiments.datasets import get_dataset
from monitoring.trace import utcnow
from monitoring.tracker import AgentTracker, tracker as default_tracker


# Always-on heuristics that are recorded but do not decide pass/fail: word overlap with the question
# says nothing about whether "84" is the right answer to "What is (12 + 30) * 2?".
ADVISORY = {"relevance"}


class Target(Protocol):
    """Anything with these attributes and a `run(question)` returning an object with `execution_id`.
    `DemoAgent` already fits; wrap plain functions with `FunctionTarget`."""

    name: str
    version: Optional[str]
    prompt_version: Optional[str]
    mode: str

    def run(self, question: str) -> Any: ...


@dataclass
class _Run:
    execution_id: str


@dataclass
class FunctionTarget:
    """Make a plain `fn(question) -> answer` experimentable. Exceptions become error executions."""

    fn: Callable[[str], Any]
    name: str
    version: Optional[str] = None
    prompt_version: Optional[str] = None
    mode: str = "no_llm"
    tracker: AgentTracker = field(default=default_tracker, repr=False)

    def run(self, question: str) -> _Run:
        ctx = None
        try:
            with self.tracker.execution(self.name, question, mode=self.mode, agent_version=self.version,
                                        prompt_version=self.prompt_version) as ctx:
                ctx.set_output(self.fn(question))
        except Exception:  # recorded on the execution by the tracker
            pass
        return _Run(ctx.id)  # type: ignore[union-attr]


def _percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _sum_known(values: list[Optional[float]]) -> Optional[float]:
    """Total only if every value is known: a partial sum would understate the real cost."""
    return None if not values or any(v is None for v in values) else float(sum(values))  # type: ignore[arg-type]


def summarize_results(results: list[ExperimentResult]) -> dict[str, Any]:
    n = len(results)
    scores = [r.score for r in results if r.score is not None]
    latencies = [r.duration_ms for r in results if r.duration_ms is not None]
    per_eval: dict[str, list[bool]] = {}
    for r in results:
        for name, s in (r.scores or {}).items():
            per_eval.setdefault(name, []).append(bool(s["passed"]))
    tokens = _sum_known([r.total_tokens for r in results])  # type: ignore[misc]
    return {
        "items": n,
        "passed": sum(r.passed for r in results),
        "pass_rate": (sum(r.passed for r in results) / n) if n else None,
        "errors": sum(r.status == "error" for r in results),
        "avg_score": statistics.fmean(scores) if scores else None,
        "p50_latency_ms": _percentile(latencies, 0.5),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "total_cost_usd": _sum_known([r.estimated_cost for r in results]),
        "total_tokens": None if tokens is None else int(tokens),
        "evaluator_pass_rates": {k: sum(v) / len(v) for k, v in sorted(per_eval.items())},
    }


def run_experiment(dataset: str | int, target: Target, name: Optional[str] = None,
                   judge: Optional[LLMJudge] = None, judge_criteria: Optional[list[str]] = None,
                   progress: Optional[Callable[[int, int], None]] = None) -> str:
    """Run `target` on every item of `dataset`, evaluate with each item's config, return the experiment id."""
    with session_scope() as s:
        ds = get_dataset(s, dataset)
        items = [(it.id, it.position, it.input, dict(it.eval_config)) for it in ds.items]
        exp = Experiment(
            id=uuid.uuid4().hex, dataset_id=ds.id, agent_name=target.name,
            name=name or f"{target.name} {target.version or ''} {target.prompt_version or ''}".strip(),
            agent_version=target.version, prompt_version=target.prompt_version, mode=target.mode,
            status="running", created_at=utcnow(),
            summary={"config": {"judge_criteria": judge_criteria or []}},
        )
        s.add(exp)
        exp_id = exp.id

    rows: list[ExperimentResult] = []
    try:
        for i, (item_id, position, question, raw_config) in enumerate(items, start=1):
            config = EvalConfig.model_validate(raw_config)
            if judge_criteria:
                config = config.model_copy(update={"judge_criteria": [*config.judge_criteria, *judge_criteria]})
            execution_id = target.run(question).execution_id
            report = evaluate_execution(execution_id, config, judge)
            with session_scope() as s:
                e = s.get(Execution, execution_id)
                tokens = (None if e.input_tokens is None or e.output_tokens is None
                          else e.input_tokens + e.output_tokens)
                gating = [r for r in report.results if r.evaluator not in ADVISORY]
                scores = {r.evaluator: {"score": r.score, "passed": r.passed,
                                        "gating": r.evaluator not in ADVISORY} for r in report.results}
                row = ExperimentResult(
                    experiment_id=exp_id, item_id=item_id, position=position, execution_id=execution_id,
                    status=e.status, output=e.agent_output or e.error,
                    passed=e.status == "success" and all(r.passed for r in gating),
                    score=statistics.fmean(r.score for r in gating) if gating else None,
                    duration_ms=e.duration_ms, estimated_cost=e.estimated_cost, total_tokens=tokens,
                    scores=scores, skipped=report.skipped,
                )
                s.add(row)
                s.flush()
                s.expunge(row)
                rows.append(row)
            if progress:
                progress(i, len(items))
        status = "completed"
    except Exception:
        status = "failed"
        raise
    finally:
        with session_scope() as s:
            exp = s.get(Experiment, exp_id)
            exp.status, exp.finished_at = status, utcnow()
            exp.summary = {**exp.summary, **summarize_results(rows)}
    return exp_id


# ---------------------------------------------------------------- comparison
def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else b - a


def compare_experiments(baseline_id: str, candidate_id: str) -> dict[str, Any]:
    """Item-by-item diff of two experiments on the same dataset (baseline -> candidate)."""
    with session_scope() as s:
        a, b = s.get(Experiment, baseline_id), s.get(Experiment, candidate_id)
        if a is None or b is None:
            raise KeyError("experiment not found")
        if a.dataset_id != b.dataset_id:
            raise ValueError("experiments ran on different datasets and cannot be compared item by item")
        b_by_item = {r.item_id: r for r in b.results}
        inputs = dict(s.execute(select(DatasetItem.id, DatasetItem.input)
                                .where(DatasetItem.dataset_id == a.dataset_id)).all())
        items = []
        for ra in a.results:
            rb = b_by_item.get(ra.item_id)
            if rb is None:
                continue
            change = ("improved" if rb.passed and not ra.passed else
                      "regressed" if ra.passed and not rb.passed else
                      "unchanged_pass" if ra.passed else "unchanged_fail")
            items.append({
                "position": ra.position, "input": inputs.get(ra.item_id),
                "item_id": ra.item_id, "change": change,
                "baseline": {"passed": ra.passed, "score": ra.score, "duration_ms": ra.duration_ms,
                             "output": ra.output, "execution_id": ra.execution_id, "status": ra.status},
                "candidate": {"passed": rb.passed, "score": rb.score, "duration_ms": rb.duration_ms,
                              "output": rb.output, "execution_id": rb.execution_id, "status": rb.status},
                "score_delta": _delta(ra.score, rb.score),
                "latency_delta_ms": _delta(ra.duration_ms, rb.duration_ms),
            })
        sa, sb = a.summary or {}, b.summary or {}
        metrics = ["pass_rate", "avg_score", "errors", "p50_latency_ms", "p95_latency_ms",
                   "total_cost_usd", "total_tokens"]
        return {
            "baseline": {"id": a.id, "name": a.name, "summary": sa},
            "candidate": {"id": b.id, "name": b.name, "summary": sb},
            "deltas": {m: _delta(sa.get(m), sb.get(m)) for m in metrics},
            "counts": {c: sum(it["change"] == c for it in items)
                       for c in ("improved", "regressed", "unchanged_pass", "unchanged_fail")},
            "items": items,
        }
