"""FastAPI service: run the demo agent, query executions/metrics, trigger evaluations.

Run:  uvicorn app.main:app --reload     (docs at http://localhost:8000/docs)
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select

from agents.demo_agent import DemoAgent
from database.connection import session_scope
from database.models import Execution
from evaluation.evaluators import evaluate_execution
from monitoring.metrics import agent_comparison, summarize
from monitoring.trace import build_tree

app = FastAPI(title="AgentScope Lite", version="1.0.0",
              description="Lightweight monitoring & evaluation for AI agents.")
_agent: Optional[DemoAgent] = None


def get_agent() -> DemoAgent:
    global _agent
    if _agent is None:
        _agent = DemoAgent()
    return _agent


class RunRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class EvaluateRequest(BaseModel):
    expected: Optional[str] = None
    keywords: list[str] = []
    expect_json: bool = False


def _execution_dict(e: Execution) -> dict[str, Any]:
    return {c.name: getattr(e, c.name) for c in Execution.__table__.columns}


@app.get("/health")
def health() -> dict:
    agent = get_agent()
    return {"status": "ok", "llm_provider": agent.llm.provider, "mode": agent.mode}


@app.post("/agent/run")
def run_agent(req: RunRequest) -> dict:
    return get_agent().run(req.question).__dict__


@app.get("/executions")
def list_executions(limit: int = Query(50, ge=1, le=500), agent_name: Optional[str] = None) -> list[dict]:
    with session_scope() as s:
        q = select(Execution).order_by(Execution.start_time.desc()).limit(limit)
        if agent_name:
            q = q.where(Execution.agent_name == agent_name)
        return [_execution_dict(e) for e in s.scalars(q)]


@app.get("/executions/{execution_id}")
def get_execution(execution_id: str) -> dict:
    with session_scope() as s:
        e = s.get(Execution, execution_id)
        if e is None:
            raise HTTPException(404, "execution not found")
        spans = [{"depth": d, "id": sp.id, "parent_id": sp.parent_id, "name": sp.name, "kind": sp.kind,
                  "status": sp.status, "duration_ms": sp.duration_ms, "error": sp.error,
                  "attributes": sp.attributes} for d, sp in build_tree(e.spans)]
        evals = [{"evaluator": v.evaluator, "kind": v.kind, "score": v.score, "passed": v.passed,
                  "details": v.details} for v in e.evaluations]
        return {**_execution_dict(e), "spans": spans, "evaluations": evals}


@app.post("/executions/{execution_id}/evaluate")
def evaluate(execution_id: str, req: EvaluateRequest) -> list[dict]:
    try:
        return [r.to_dict() for r in evaluate_execution(execution_id, req.expected, req.keywords, req.expect_json)]
    except KeyError:
        raise HTTPException(404, "execution not found")


@app.get("/metrics")
def metrics(agent_name: Optional[str] = None) -> dict:
    with session_scope() as s:
        return summarize(s, agent_name).to_dict()


@app.get("/metrics/agents")
def metrics_by_agent() -> list[dict]:
    with session_scope() as s:
        return agent_comparison(s)
