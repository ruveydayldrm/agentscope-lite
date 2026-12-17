"""FastAPI service: run the demo agent, query executions/metrics, evaluate, manage pricing.

Run:  uvicorn app.main:app --reload     (docs at http://localhost:8000/docs)
"""
from __future__ import annotations

import hmac
import os
from typing import Any, Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from agents.baseline import baseline_target
from agents.demo_agent import ANSWER_PROMPTS, DemoAgent
from database.connection import session_scope
from database.models import Dataset, Execution, Experiment, ModelPrice
from evaluation.evaluators import EvalConfig, evaluate_execution, get_judge
from experiments import compare_experiments, create_dataset, get_dataset, run_experiment
from experiments.datasets import MAX_ITEMS, DatasetItemIn
from monitoring.ingest import IngestBatch, store_trace
from monitoring.metrics import agent_comparison, summarize
from monitoring.pricing import set_model_price
from monitoring.trace import build_tree

app = FastAPI(title="AgentScope Lite", version="1.2.0",
              description="Lightweight monitoring & evaluation for AI agents.")
_agents: dict[str, DemoAgent] = {}


def get_agent(prompt_version: str = "v1") -> DemoAgent:
    if prompt_version not in _agents:
        _agents[prompt_version] = DemoAgent(prompt_version=prompt_version)
    return _agents[prompt_version]


class RunRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    prompt_version: str = "v1"


class PriceRequest(BaseModel):
    input_per_million: float = Field(..., ge=0)
    output_per_million: float = Field(..., ge=0)
    source: str = Field(..., min_length=1, max_length=300)
    price_as_of: Optional[str] = Field(None, max_length=32)


def _row_dict(row: Any) -> dict[str, Any]:
    return {c.name: getattr(row, c.name) for c in row.__table__.columns}


@app.get("/health")
def health() -> dict:
    agent = get_agent()
    return {"status": "ok", "llm_provider": agent.llm.provider, "mode": agent.mode,
            "agent_version": agent.version, "prompt_versions": sorted(ANSWER_PROMPTS)}


@app.post("/agent/run")
def run_agent(req: RunRequest) -> dict:
    if req.prompt_version not in ANSWER_PROMPTS:
        raise HTTPException(422, f"prompt_version must be one of {sorted(ANSWER_PROMPTS)}")
    return get_agent(req.prompt_version).run(req.question).__dict__


@app.get("/executions")
def list_executions(limit: int = Query(50, ge=1, le=500), agent_name: Optional[str] = None) -> list[dict]:
    with session_scope() as s:
        q = select(Execution).order_by(Execution.start_time.desc()).limit(limit)
        if agent_name:
            q = q.where(Execution.agent_name == agent_name)
        return [_row_dict(e) for e in s.scalars(q)]


@app.get("/executions/{execution_id}")
def get_execution(execution_id: str) -> dict:
    with session_scope() as s:
        e = s.get(Execution, execution_id)
        if e is None:
            raise HTTPException(404, "execution not found")
        spans = [{"depth": d, **_row_dict(sp)} for d, sp in build_tree(e.spans)]
        evals = [_row_dict(v) for v in e.evaluations]
        return {**_row_dict(e), "spans": spans, "evaluations": evals}


@app.post("/executions/{execution_id}/evaluate")
def evaluate(execution_id: str, config: EvalConfig) -> dict:
    judge = get_judge() if config.judge_criteria else None
    try:
        return evaluate_execution(execution_id, config, judge).to_dict()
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


def _check_ingest_key(authorization: Optional[str]) -> None:
    """If AGENTSCOPE_INGEST_KEY is set, require `Authorization: Bearer <key>` (constant-time compare)."""
    expected = os.getenv("AGENTSCOPE_INGEST_KEY")
    if not expected:
        return
    provided = (authorization or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(401, "invalid or missing ingest key")


@app.post("/ingest/traces")
def ingest_traces(batch: IngestBatch, authorization: Optional[str] = Header(None)) -> dict:
    """Receive traces from the SDK (or any HTTP client). Idempotent per trace id."""
    _check_ingest_key(authorization)
    accepted, duplicates, rejected = 0, 0, []
    with session_scope() as s:
        for trace in batch.traces:
            try:
                with s.begin_nested():  # one bad trace must not drop the rest of the batch
                    if store_trace(s, trace) is None:
                        duplicates += 1
                    else:
                        accepted += 1
            except IntegrityError:
                rejected.append(trace.id)
    return {"accepted": accepted, "duplicates": duplicates, "rejected": rejected}


# ---------------------------------------------------------------- datasets & experiments
class DatasetRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=1000)
    items: list[DatasetItemIn] = Field(..., min_length=1, max_length=MAX_ITEMS)


class ExperimentRequest(BaseModel):
    dataset: str = Field(..., description="dataset name or id")
    agent: Literal["demo", "baseline"] = "demo"
    prompt_version: str = "v1"
    name: Optional[str] = Field(None, max_length=150)
    judge_criteria: list[str] = []


@app.get("/datasets")
def list_datasets() -> list[dict]:
    with session_scope() as s:
        return [{**_row_dict(d), "items": len(d.items)} for d in s.scalars(select(Dataset).order_by(Dataset.id))]


@app.post("/datasets", status_code=201)
def post_dataset(req: DatasetRequest) -> dict:
    with session_scope() as s:
        try:
            ds = create_dataset(s, req.name, req.items, req.description)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return {**_row_dict(ds), "items": len(ds.items)}


@app.get("/datasets/{name_or_id}")
def get_dataset_items(name_or_id: str) -> dict:
    with session_scope() as s:
        try:
            ds = get_dataset(s, name_or_id)
        except KeyError:
            raise HTTPException(404, "dataset not found")
        return {**_row_dict(ds), "items": [_row_dict(i) for i in ds.items]}


@app.post("/experiments", status_code=201)
def post_experiment(req: ExperimentRequest) -> dict:
    """Runs synchronously: fine for small datasets, the CLI is better for large ones."""
    if req.agent == "demo" and req.prompt_version not in ANSWER_PROMPTS:
        raise HTTPException(422, f"prompt_version must be one of {sorted(ANSWER_PROMPTS)}")
    target = baseline_target() if req.agent == "baseline" else get_agent(req.prompt_version)
    judge = get_judge() if req.judge_criteria else None
    try:
        exp_id = run_experiment(req.dataset, target, req.name, judge, req.judge_criteria)
    except KeyError:
        raise HTTPException(404, "dataset not found")
    return get_experiment(exp_id)


@app.get("/experiments")
def list_experiments(dataset: Optional[str] = None) -> list[dict]:
    with session_scope() as s:
        q = select(Experiment).order_by(Experiment.created_at.desc())
        if dataset:
            try:
                q = q.where(Experiment.dataset_id == get_dataset(s, dataset).id)
            except KeyError:
                raise HTTPException(404, "dataset not found")
        return [_row_dict(e) for e in s.scalars(q)]


@app.get("/experiments/compare")
def compare(baseline: str, candidate: str) -> dict:
    try:
        return compare_experiments(baseline, candidate)
    except KeyError:
        raise HTTPException(404, "experiment not found")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict:
    with session_scope() as s:
        e = s.get(Experiment, experiment_id)
        if e is None:
            raise HTTPException(404, "experiment not found")
        return {**_row_dict(e), "results": [_row_dict(r) for r in e.results]}


@app.get("/pricing")
def list_pricing() -> list[dict]:
    with session_scope() as s:
        return [_row_dict(p) for p in s.scalars(select(ModelPrice).order_by(ModelPrice.model))]


@app.put("/pricing/{model}")
def put_pricing(model: str, req: PriceRequest) -> dict:
    with session_scope() as s:
        return _row_dict(set_model_price(s, model, req.input_per_million, req.output_per_million,
                                         req.source, req.price_as_of))
