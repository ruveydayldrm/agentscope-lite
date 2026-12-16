"""Cost calculation and aggregate metrics computed from persisted executions."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Execution

# USD per 1M tokens (input, output). Prices change: verify against your provider
# and override with register_model_price() or AGENTSCOPE_PRICING='{"model": [in, out]}'.
PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
if os.getenv("AGENTSCOPE_PRICING"):
    PRICING_PER_MILLION.update({k: tuple(v) for k, v in json.loads(os.environ["AGENTSCOPE_PRICING"]).items()})


def register_model_price(model: str, input_per_million: float, output_per_million: float) -> None:
    PRICING_PER_MILLION[model] = (input_per_million, output_per_million)


def calculate_cost(model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> Optional[float]:
    """Return USD cost, or None when tokens or the model price are unknown (never guessed)."""
    if not model or input_tokens is None or output_tokens is None:
        return None
    price = PRICING_PER_MILLION.get(model)
    if price is None:  # allow dated variants, e.g. "gpt-4o-mini-2024-07-18"
        prefixes = [m for m in PRICING_PER_MILLION if model.startswith(m)]
        price = PRICING_PER_MILLION[max(prefixes, key=len)] if prefixes else None
    if price is None:
        return None
    return round(input_tokens * price[0] / 1e6 + output_tokens * price[1] / 1e6, 8)


@dataclass
class Summary:
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    success_rate: float = 0.0
    failure_rate: float = 0.0
    avg_latency_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost: float = 0.0
    live_runs: int = 0
    mock_runs: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _percentile(values: list[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize_rows(rows: list[Execution]) -> Summary:
    s = Summary(total=len(rows))
    if not rows:
        return s
    s.succeeded = sum(r.status == "success" for r in rows)
    s.failed = s.total - s.succeeded
    s.success_rate = s.succeeded / s.total
    s.failure_rate = s.failed / s.total
    latencies = [r.duration_ms for r in rows if r.duration_ms is not None]
    s.avg_latency_ms = sum(latencies) / len(latencies) if latencies else None
    s.p95_latency_ms = _percentile(latencies, 0.95)
    s.input_tokens = sum(r.input_tokens or 0 for r in rows)
    s.output_tokens = sum(r.output_tokens or 0 for r in rows)
    s.total_cost = round(sum(r.estimated_cost or 0.0 for r in rows), 8)
    s.live_runs = sum(r.mode == "live" for r in rows)
    s.mock_runs = sum(r.mode == "mock" for r in rows)
    return s


def summarize(session: Session, agent_name: Optional[str] = None) -> Summary:
    query = select(Execution)
    if agent_name:
        query = query.where(Execution.agent_name == agent_name)
    return summarize_rows(list(session.scalars(query)))


def agent_comparison(session: Session) -> list[dict]:
    rows = list(session.scalars(select(Execution)))
    by_agent: dict[str, list[Execution]] = {}
    for r in rows:
        by_agent.setdefault(r.agent_name, []).append(r)
    return [{"agent_name": name, **summarize_rows(items).to_dict()} for name, items in sorted(by_agent.items())]
