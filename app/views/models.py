import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import select

from app.ui import C, chart, empty_state, filtered, header, layout, load_eval_stats, load_executions, to_rows
from database.connection import session_scope
from database.models import ModelPrice
from monitoring.metrics import cost_breakdown, summarize_rows

header("Agents & models", "Leaderboard by version, and where the money goes")
if empty_state():
    st.stop()
df = filtered(load_executions())
if df.empty:
    st.warning("No executions match the sidebar filters.")
    st.stop()

# ------------------------------------------------------------------ leaderboard
evals = load_eval_stats()
df = df.merge(evals, on="id", how="left")
rows = []
keyed = df.assign(_v=df["agent_version"].fillna("?"), _p=df["prompt_version"].fillna("-"))
for (name, ver, prm), g in keyed.groupby(["agent_name", "_v", "_p"]):
    s = summarize_rows(to_rows(g))
    rated = g[g["eval_count"].notna()]
    rows.append({
        "agent": name, "version": None if ver == "?" else ver, "prompt": None if prm == "-" else prm,
        "label": " ".join(p for p in (name, None if ver == "?" else f"v{ver}", None if prm == "-" else prm) if p),
        "runs": s.total, "success_rate": s.success_rate * 100,
        "eval_score": rated["eval_score"].mean() if not rated.empty else None,
        "eval_pass_rate": rated["eval_pass_rate"].mean() * 100 if not rated.empty else None,
        "evaluated_runs": len(rated),
        "p50_ms": s.p50_latency_ms, "p95_ms": s.p95_latency_ms,
        "cost_usd": None if g["estimated_cost"].isna().all() else g["estimated_cost"].sum(),
    })
board = pd.DataFrame(rows).sort_values(["eval_score", "success_rate"], ascending=False, na_position="last")
st.markdown('<div class="card-title">Leaderboard · agent × version × prompt</div>', unsafe_allow_html=True)
st.dataframe(board.drop(columns=["label"]), hide_index=True, width="stretch", column_config={
    "success_rate": st.column_config.ProgressColumn("Success", format="%.0f%%", min_value=0, max_value=100),
    "eval_score": st.column_config.NumberColumn("Eval score", format="%.2f",
                                                help="Mean score of gating evaluators on evaluated runs"),
    "eval_pass_rate": st.column_config.ProgressColumn("Eval pass", format="%.0f%%", min_value=0, max_value=100),
    "p50_ms": st.column_config.NumberColumn("p50 ms", format="%.1f"),
    "p95_ms": st.column_config.NumberColumn("p95 ms", format="%.1f"),
    "cost_usd": st.column_config.NumberColumn("Cost", format="$%.6f"),
})
st.caption("Eval columns only count runs that were evaluated. Cost is empty when no run of that row was priced.")

left, right = st.columns(2)
with left:
    fig = go.Figure([go.Bar(x=board["label"], y=board["p50_ms"], name="p50", marker_color=C["accent"]),
                     go.Bar(x=board["label"], y=board["p95_ms"], name="p95", marker_color=C["primary"])])
    chart("Latency by agent version (ms)", layout(fig))
with right:
    fig = go.Figure(go.Bar(x=board["label"], y=board["success_rate"] / 100, marker_color=C["success"],
                           text=[f"{v:.0f}%" for v in board["success_rate"]], textposition="outside"))
    chart("Success rate by agent version", layout(fig).update_yaxes(tickformat=".0%", range=[0, 1.15]))

# ------------------------------------------------------------------ cost
st.divider()
recs = to_rows(df)
by_model, by_agent = cost_breakdown(recs, "model_name"), cost_breakdown(recs, "agent_name")
if not any(r["priced_runs"] for r in by_model):
    st.info("Cost by model / agent: no priced runs yet. Mock and no-LLM runs have no cost, and nothing is "
            "estimated. Add a provider key and a price (`PUT /pricing/{model}`) to see real costs.", icon="ℹ️")
else:
    left, right = st.columns(2)
    for col, data, key, title in ((left, by_model, "model_name", "Cost by model (USD)"),
                                  (right, by_agent, "agent_name", "Cost by agent (USD)")):
        with col:
            priced = [r for r in data if r["priced_runs"]]
            fig = go.Figure(go.Bar(x=[r[key] for r in priced], y=[r["cost_usd"] for r in priced],  # priced only
                                   marker_color=C["primary"],
                                   customdata=[[r["priced_runs"], r["unpriced_runs"], r["tokens"]] for r in priced],
                                   hovertemplate="%{x}<br>$%{y:.6f}<br>%{customdata[0]} priced · "
                                                 "%{customdata[1]} unpriced · %{customdata[2]} tokens<extra></extra>"))
            chart(title, layout(fig))
st.dataframe(pd.DataFrame(by_model), hide_index=True, width="stretch",
             column_config={"cost_usd": st.column_config.NumberColumn("Known cost", format="$%.6f")})

with st.expander("Model pricing (used for cost estimates)"):
    with session_scope() as s:
        prices = [{"model": p.model, "input $/1M": p.input_per_million, "output $/1M": p.output_per_million,
                   "as of": p.price_as_of, "source": p.source, "updated (UTC)": p.updated_at}
                  for p in s.scalars(select(ModelPrice).order_by(ModelPrice.model))]
    if prices:
        st.dataframe(pd.DataFrame(prices), hide_index=True, width="stretch")
    else:
        st.caption("No prices stored, so costs show as unavailable.")
    st.caption("Manage with `python -m monitoring.pricing load config/pricing.json` or `PUT /pricing/{model}`. "
               "Verify prices against the source: they change.")
