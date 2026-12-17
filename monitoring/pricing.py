"""Model pricing stored in the database, with source and date.

No price is treated as authoritative by the code: prices come from the user
(CLI, API or a JSON file). Unknown model -> cost is None, never guessed.

CLI:
    python -m monitoring.pricing list
    python -m monitoring.pricing load config/pricing.json
    python -m monitoring.pricing set gpt-4o-mini 0.15 0.60 --source https://openai.com/api/pricing --as-of 2024-07-18
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.connection import session_scope
from database.models import ModelPrice
from monitoring.trace import utcnow


def calculate_cost(input_tokens: Optional[int], output_tokens: Optional[int],
                   price: Optional[ModelPrice]) -> Optional[float]:
    """USD = in x price_in/1M + out x price_out/1M. None if anything is unknown."""
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return round(input_tokens * price.input_per_million / 1e6 + output_tokens * price.output_per_million / 1e6, 8)


def lookup_price(session: Session, model: Optional[str]) -> Optional[ModelPrice]:
    """Exact match first, then the longest prefix (e.g. 'gpt-4o-mini-2024-07-18' -> 'gpt-4o-mini')."""
    if not model:
        return None
    exact = session.get(ModelPrice, model)
    if exact is not None:
        return exact
    candidates = [p for p in session.scalars(select(ModelPrice)) if model.startswith(p.model)]
    return max(candidates, key=lambda p: len(p.model)) if candidates else None


def set_model_price(session: Session, model: str, input_per_million: float, output_per_million: float,
                    source: str, price_as_of: Optional[str] = None) -> ModelPrice:
    if input_per_million < 0 or output_per_million < 0:
        raise ValueError("prices must be non-negative")
    if not source.strip():
        raise ValueError("a pricing source is required")
    price = session.get(ModelPrice, model) or ModelPrice(model=model)
    price.input_per_million, price.output_per_million = input_per_million, output_per_million
    price.source, price.price_as_of, price.updated_at = source, price_as_of, utcnow()
    session.add(price)
    return price


def load_pricing_file(session: Session, path: str | Path) -> int:
    """File format: {"models": {"<model>": {"input": .., "output": .., "source": .., "as_of": ..}}}"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for model, p in data["models"].items():
        set_model_price(session, model, float(p["input"]), float(p["output"]), p["source"], p.get("as_of"))
    return len(data["models"])


def _main() -> None:
    parser = argparse.ArgumentParser(description="Manage AgentScope model pricing")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    load = sub.add_parser("load")
    load.add_argument("path")
    s = sub.add_parser("set")
    s.add_argument("model")
    s.add_argument("input_per_million", type=float)
    s.add_argument("output_per_million", type=float)
    s.add_argument("--source", required=True)
    s.add_argument("--as-of")
    args = parser.parse_args()

    with session_scope() as session:
        if args.cmd == "load":
            print(f"Loaded {load_pricing_file(session, args.path)} model prices.")
        elif args.cmd == "set":
            set_model_price(session, args.model, args.input_per_million, args.output_per_million,
                            args.source, args.as_of)
            print(f"Saved price for {args.model}.")
        else:
            for p in session.scalars(select(ModelPrice).order_by(ModelPrice.model)):
                print(f"{p.model:<32} in ${p.input_per_million}/1M  out ${p.output_per_million}/1M  "
                      f"as of {p.price_as_of or '?'}  ({p.source})")


if __name__ == "__main__":
    _main()
