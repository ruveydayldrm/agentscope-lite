import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import select

from app.ui import C, chart, header, kpi, layout
from database.connection import session_scope
from database.models import Dataset, Experiment
from experiments import compare_experiments
from experiments.runner import ADVISORY

CHANGE_LABEL = {"regressed": "▼ regressed", "improved": "▲ improved",
                "unchanged_fail": "• still failing", "unchanged_pass": "✓ still passing"}


def fmt_delta(v, unit: str = "", pct: bool = False) -> str:
    if v is None:
        return "—"
    return f"{v:+.0%}" if pct else f"{v:+.2f}{unit}"


header("Experiments", "Same dataset, different agent versions: what improved, what regressed")

with session_scope() as s:
    datasets = {d.name: (d.id, len(d.items), d.description) for d in s.scalars(select(Dataset).order_by(Dataset.id))}
if not datasets:
    st.info("No datasets yet. Load one with `python -m experiments load datasets/demo_qa.jsonl` "
            "and run `python -m experiments run --dataset demo_qa`.")
    st.stop()

ds_name = st.selectbox("Dataset", list(datasets), key="exp_ds")
ds_id, n_items, ds_desc = datasets[ds_name]
st.caption(f"{n_items} items" + (f" · {ds_desc}" if ds_desc else ""))
with session_scope() as s:
    exps = [dict(id=e.id, name=e.name, agent=e.agent_name, version=e.agent_version, prompt=e.prompt_version,
                 mode=e.mode, status=e.status, created=e.created_at,
                 **{k: e.summary.get(k) for k in ("pass_rate", "avg_score", "errors", "p50_latency_ms",
                                                  "p95_latency_ms", "total_cost_usd")})
            for e in s.scalars(select(Experiment).where(Experiment.dataset_id == ds_id)
                               .order_by(Experiment.created_at.desc()))]
if not exps:
    st.info(f"No experiments on '{ds_name}' yet: `python -m experiments run --dataset {ds_name}`")
    st.stop()

board = pd.DataFrame(exps).sort_values(["pass_rate", "avg_score"], ascending=False)
st.markdown('<div class="card-title">Leaderboard</div>', unsafe_allow_html=True)
st.dataframe(board.drop(columns=["id"]).assign(pass_rate=board["pass_rate"] * 100), hide_index=True, width="stretch",
             column_config={
                 "pass_rate": st.column_config.ProgressColumn("Pass rate", format="%.0f%%", min_value=0, max_value=100),
                 "avg_score": st.column_config.NumberColumn("Avg score", format="%.2f"),
                 "p50_latency_ms": st.column_config.NumberColumn("p50 ms", format="%.1f"),
                 "p95_latency_ms": st.column_config.NumberColumn("p95 ms", format="%.1f"),
                 "total_cost_usd": st.column_config.NumberColumn("Cost USD", format="%.5f"),
                 "created": st.column_config.DatetimeColumn("Created", format="YYYY-MM-DD HH:mm"),
             })

if len(exps) < 2:
    st.info("Run a second experiment on this dataset to compare them side by side.")
    st.stop()

labels = {e["id"]: f"{e['name']} · {e['created']:%m-%d %H:%M}" for e in exps}
ids = [e["id"] for e in exps]
c1, c2 = st.columns(2)
base_id = c1.selectbox("Baseline", ids, index=len(ids) - 1, format_func=labels.get, key="exp_a")
cand_id = c2.selectbox("Candidate", ids, index=0, format_func=labels.get, key="exp_b")
if base_id == cand_id:
    st.warning("Pick two different experiments.")
    st.stop()

cmp = compare_experiments(base_id, cand_id)
d, counts = cmp["deltas"], cmp["counts"]
sa, sb = cmp["baseline"]["summary"], cmp["candidate"]["summary"]
k = st.columns(5)
pr = d["pass_rate"] or 0
kpi(k[0], "Pass rate Δ", fmt_delta(d["pass_rate"], pct=True),
    f"{sa.get('pass_rate') or 0:.0%} → {sb.get('pass_rate') or 0:.0%}",
    C["success"] if pr > 0 else C["error"] if pr < 0 else C["text"])
kpi(k[1], "Avg score Δ", fmt_delta(d["avg_score"]), "mean of gating evaluators", C["accent"])
kpi(k[2], "p50 latency Δ", fmt_delta(d["p50_latency_ms"], " ms"), "candidate − baseline")
kpi(k[3], "Improved", str(counts["improved"]), "fail → pass", C["success"])
kpi(k[4], "Regressed", str(counts["regressed"]), "pass → fail", C["error"])
st.write("")

left, right = st.columns(2)
with left:
    ra, rb = sa.get("evaluator_pass_rates", {}), sb.get("evaluator_pass_rates", {})
    names = sorted((set(ra) | set(rb)) - ADVISORY)
    fig = go.Figure([go.Bar(name="baseline", y=names, x=[ra.get(n) for n in names], orientation="h",
                            marker_color=C["muted"]),
                     go.Bar(name="candidate", y=names, x=[rb.get(n) for n in names], orientation="h",
                            marker_color=C["primary"])])
    fig.update_layout(barmode="group", xaxis_tickformat=".0%", xaxis_range=[0, 1])
    chart("Pass rate by evaluator", layout(fig, 320))
with right:
    order = ["regressed", "improved", "unchanged_fail", "unchanged_pass"]
    fig = go.Figure(go.Bar(x=[counts[o] for o in order], y=[CHANGE_LABEL[o] for o in order], orientation="h",
                           marker_color=[C["error"], C["success"], C["muted"], C["accent"]]))
    chart("Item outcomes", layout(fig, 320))

rank = {c: i for i, c in enumerate(order)}
items = sorted(cmp["items"], key=lambda it: (rank[it["change"]], it["position"]))
st.markdown('<div class="card-title">Item by item (regressions first)</div>', unsafe_allow_html=True)
st.dataframe(pd.DataFrame([{
    "change": CHANGE_LABEL[it["change"]], "input": it["input"],
    "baseline output": it["baseline"]["output"], "candidate output": it["candidate"]["output"],
    "score Δ": it["score_delta"], "latency Δ ms": it["latency_delta_ms"],
    "candidate trace": it["candidate"]["execution_id"],
} for it in items]), hide_index=True, width="stretch",
    column_config={"score Δ": st.column_config.NumberColumn(format="%+.2f"),
                   "latency Δ ms": st.column_config.NumberColumn(format="%+.1f")})
st.caption("Search any trace id on the **Traces** page. `relevance` is advisory and does not decide pass/fail.")
