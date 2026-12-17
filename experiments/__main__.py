"""CLI:
    python -m experiments load datasets/demo_qa.jsonl [--name demo-qa]
    python -m experiments run --dataset demo-qa [--prompt-version v2] [--baseline] [--name ...]
    python -m experiments list
    python -m experiments compare <baseline_id> <candidate_id>
"""
from __future__ import annotations

import argparse
import sys

from sqlalchemy import select

from database.connection import session_scope
from database.models import Experiment
from experiments import compare_experiments, load_jsonl_file, run_experiment


def _fmt(v, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.1%}" if pct else f"{v:+.2f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m experiments")
    sub = p.add_subparsers(dest="cmd", required=True)
    ld = sub.add_parser("load", help="import a JSONL dataset")
    ld.add_argument("path")
    ld.add_argument("--name")
    ld.add_argument("--description")
    rn = sub.add_parser("run", help="run an agent over a dataset")
    rn.add_argument("--dataset", required=True)
    rn.add_argument("--prompt-version", default="v1")
    rn.add_argument("--baseline", action="store_true", help="use the rule-based baseline agent")
    rn.add_argument("--name")
    sub.add_parser("list", help="list experiments")
    cp = sub.add_parser("compare", help="compare two experiments")
    cp.add_argument("baseline")
    cp.add_argument("candidate")
    args = p.parse_args(argv)

    if args.cmd == "load":
        with session_scope() as s:
            ds = load_jsonl_file(s, args.path, args.name, args.description)
            print(f"dataset '{ds.name}' (id {ds.id}) with {len(ds.items)} items")
    elif args.cmd == "run":
        from agents.baseline import baseline_target
        from agents.demo_agent import DemoAgent
        target = baseline_target() if args.baseline else DemoAgent(prompt_version=args.prompt_version)
        exp_id = run_experiment(args.dataset, target, args.name,
                                progress=lambda i, n: print(f"\r{i}/{n}", end="", file=sys.stderr))
        with session_scope() as s:
            summary = s.get(Experiment, exp_id).summary
        print(f"\nexperiment {exp_id}: pass rate {summary['pass_rate']:.0%}, "
              f"{summary['errors']} errors, avg score {summary['avg_score'] or 0:.2f}")
    elif args.cmd == "list":
        with session_scope() as s:
            for e in s.scalars(select(Experiment).order_by(Experiment.created_at.desc())):
                rate = e.summary.get("pass_rate")
                print(f"{e.id}  {e.status:9}  {'n/a' if rate is None else f'{rate:.0%}':>4}  {e.name}")
    else:
        c = compare_experiments(args.baseline, args.candidate)
        print(f"{c['baseline']['name']}  ->  {c['candidate']['name']}")
        print(f"pass rate {_fmt(c['deltas']['pass_rate'], pct=True)} | avg score {_fmt(c['deltas']['avg_score'])} "
              f"| p50 latency {_fmt(c['deltas']['p50_latency_ms'])} ms")
        print(", ".join(f"{k}: {v}" for k, v in c["counts"].items()))
        for it in c["items"]:
            if it["change"] in ("improved", "regressed"):
                print(f"  [{it['change'].upper():9}] {it['input']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
