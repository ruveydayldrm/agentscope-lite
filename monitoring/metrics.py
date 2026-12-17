"""Aggregate metrics computed from persisted executions (pricing lives in pricing.py)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Execution


@dataclass
class Summary:
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    success_rate: float = 0.0
    failure_rate: float = 0.0
    avg_latency_ms: Optional[float] = None
    p50_latency_ms: Optional[float] = None
    p90_latency_ms: Optional[float] = None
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
    s.p50_latency_ms = _percentile(latencies, 0.50)
    s.p90_latency_ms = _percentile(latencies, 0.90)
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


BUCKETS = [(60, "1min"), (300, "5min"), (900, "15min"), (3600, "1h"), (6 * 3600, "6h"), (86400, "1d")]


def pick_bucket(rows: list[Execution], target_points: int = 40) -> tuple[int, str]:
    """Smallest bucket that keeps the series at roughly `target_points` points."""
    times = [r.start_time for r in rows if r.start_time is not None]
    if len(times) < 2:
        return BUCKETS[0]
    span = (max(times) - min(times)).total_seconds()
    return next((b for b in BUCKETS if span / b[0] <= target_points), BUCKETS[-1])


def timeseries(rows: list[Execution], bucket_seconds: Optional[int] = None) -> list[dict]:
    """Per time bucket: runs, successes, failures and latency p50/p90/p95."""
    if not rows:
        return []
    size = bucket_seconds or pick_bucket(rows)[0]
    groups: dict[datetime, list[Execution]] = {}
    for r in rows:
        ts = r.start_time.timestamp() if r.start_time.tzinfo else r.start_time.replace(tzinfo=timezone.utc).timestamp()
        key = datetime.fromtimestamp(ts - ts % size, tz=timezone.utc).replace(tzinfo=None)
        groups.setdefault(key, []).append(r)
    out = []
    for key in sorted(groups):
        s = summarize_rows(groups[key])
        out.append({"bucket": key, "runs": s.total, "succeeded": s.succeeded, "failed": s.failed,
                    "p50_latency_ms": s.p50_latency_ms, "p90_latency_ms": s.p90_latency_ms,
                    "p95_latency_ms": s.p95_latency_ms})
    return out


def cost_breakdown(rows: list[Execution], by: str) -> list[dict]:
    """Known cost per `model_name` or `agent_name`. Unpriced runs are counted, never priced at $0."""
    if by not in ("model_name", "agent_name"):
        raise ValueError("by must be 'model_name' or 'agent_name'")
    acc: dict[str, dict] = {}
    for r in rows:
        key = getattr(r, by) or "(no model)"
        a = acc.setdefault(key, {by: key, "runs": 0, "priced_runs": 0, "unpriced_runs": 0, "cost_usd": None,
                                 "tokens": None})
        a["runs"] += 1
        if r.input_tokens is not None or r.output_tokens is not None:
            a["tokens"] = (a["tokens"] or 0) + (r.input_tokens or 0) + (r.output_tokens or 0)
        if r.estimated_cost is None:
            a["unpriced_runs"] += 1
        else:
            a["priced_runs"] += 1
            a["cost_usd"] = (a["cost_usd"] or 0.0) + r.estimated_cost
    return sorted(acc.values(), key=lambda a: (-(a["cost_usd"] or 0.0), a[by]))


def agent_comparison(session: Session) -> list[dict]:
    rows = list(session.scalars(select(Execution)))
    by_agent: dict[str, list[Execution]] = {}
    for r in rows:
        by_agent.setdefault(r.agent_name, []).append(r)
    return [{"agent_name": name, **summarize_rows(items).to_dict()} for name, items in sorted(by_agent.items())]
