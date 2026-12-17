"""Datasets: JSONL files of test inputs, each with its own evaluation config.

One JSON object per line:
    {"input": "What is 2+2?", "eval": {"contains": ["4"]}, "metadata": {"category": "math"}}
`expected` is a shortcut for `eval.expected` (exact match). Any EvalConfig field is allowed in `eval`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Dataset, DatasetItem
from evaluation.evaluators import EvalConfig
from monitoring.trace import utcnow

MAX_ITEMS = 1000


class DatasetItemIn(BaseModel):
    input: str = Field(..., min_length=1, max_length=10_000)
    expected: Optional[str] = None
    eval: EvalConfig = Field(default_factory=EvalConfig)
    metadata: dict[str, Any] = {}

    def eval_config(self) -> dict[str, Any]:
        config = self.eval
        if self.expected is not None and config.expected is None:
            config = config.model_copy(update={"expected": self.expected})
        return config.model_dump(exclude_defaults=True)


def parse_jsonl(lines: Iterable[str]) -> list[DatasetItemIn]:
    """Validate every line; errors name the line so a broken file is easy to fix."""
    items: list[DatasetItemIn] = []
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            items.append(DatasetItemIn.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"line {n}: {exc}") from exc
    if not items:
        raise ValueError("dataset is empty")
    if len(items) > MAX_ITEMS:
        raise ValueError(f"dataset has {len(items)} items; the limit is {MAX_ITEMS}")
    return items


def create_dataset(session: Session, name: str, items: list[DatasetItemIn],
                   description: Optional[str] = None) -> Dataset:
    """Datasets are immutable once created, so experiments on them stay comparable."""
    if session.scalar(select(Dataset).where(Dataset.name == name)) is not None:
        raise ValueError(f"dataset '{name}' already exists; choose another name")
    dataset = Dataset(name=name, description=description, created_at=utcnow())
    dataset.items = [DatasetItem(position=i, input=it.input, eval_config=it.eval_config(), meta=it.metadata)
                     for i, it in enumerate(items)]
    session.add(dataset)
    session.flush()
    return dataset


def load_jsonl_file(session: Session, path: str | Path, name: Optional[str] = None,
                    description: Optional[str] = None) -> Dataset:
    path = Path(path)
    items = parse_jsonl(path.read_text(encoding="utf-8").splitlines())
    return create_dataset(session, name or path.stem, items, description)


def get_dataset(session: Session, name_or_id: str | int) -> Dataset:
    if isinstance(name_or_id, int) or str(name_or_id).isdigit():
        dataset = session.get(Dataset, int(name_or_id))
    else:
        dataset = session.scalar(select(Dataset).where(Dataset.name == name_or_id))
    if dataset is None:
        raise KeyError(f"dataset '{name_or_id}' not found")
    return dataset
