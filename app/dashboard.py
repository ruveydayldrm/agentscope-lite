"""AgentScope Lite - Streamlit dashboard. Every number comes from SQLite records.

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sqlalchemy import select  # noqa: E402

from database.connection import session_scope  # noqa: E402
from database.models import Dataset, Evaluation, Execution, Experiment, ModelPrice, Span  # noqa: E402
from experiments import compare_experiments  # noqa: E402
from monitoring.metrics import summarize_rows  # noqa: E402
from monitoring.trace import build_tree  # noqa: E402

C = dict(bg="#090B14", surface="#141A2A", primary="#8B5CF6", accent="#22D3EE", success="#34D399",
         error="#FB7185", text="#F1F5F9", muted="#8B93A7", border="#232B40")

st.set_page_config(page_title="AgentScope Lite", page_icon="◎", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 10% -10%, #8B5CF61a, transparent), {C['bg']}; color:{C['text']}; }}
[data-testid="stSidebar"] {{ background:{C['surface']}; border-right:1px solid {C['border']}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; }}
.brand {{ font-size:1.6rem; font-weight:700; letter-spacing:-.02em; }}
.brand span {{ background:linear-gradient(90deg,{C['primary']},{C['accent']}); -webkit-background-clip:text; color:transparent; }}
.sub {{ color:{C['muted']}; font-size:.9rem; margin-top:-.2rem; }}
.kpi {{ background:{C['surface']}; border:1px solid {C['border']}; border-radius:14px; padding:16px 18px; height:100%; }}
.kpi-label {{ color:{C['muted']}; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; font-weight:600; }}
.kpi-value {{ font-size:1.65rem; font-weight:700; margin-top:6px; letter-spacing:-.02em; }}
.kpi-sub {{ color:{C['muted']}; font-size:.75rem; margin-top:2px; }}
.badge {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:600;
          border:1px solid {C['border']}; margin-left:6px; }}
.card-title {{ font-weight:600; font-size:.95rem; margin:4px 0 2px; }}
.mono {{ font-family:'JetBrains Mono', monospace; font-size:.8rem; }}
[data-testid="stDataFrame"] {{ border:1px solid {C['border']}; border-radius:12px; }}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; }}
.stTabs [data-baseweb="tab"] {{ background:{C['surface']}; border-radius:8px; padding:6px 14px; border:1px solid {C['border']}; }}
.stTabs [aria-selected="true"] {{ border-color:{C['primary']}; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data(ttl=5)
def load_executions() -> pd.DataFrame:
    with session_scope() as s:
        rows = list(s.scalars(select(Execution).order_by(Execution.start_time)))
        return pd.DataFrame([{c.name: getattr(r, c.name) for c in Execution.__table__.columns} for r in rows])


def load_trace(execution_id: str) -> tuple[list[tuple[int, Span]], list[Evaluation]]:
    with session_scope() as s:
        e = s.get(Execution, execution_id)
        return build_tree(list(e.spans)), list(e.evaluations)


def to_rows(frame: pd.DataFrame) -> list[Execution]:
    """DataFrame -> transient Execution objects (NaN -> None so metrics stay correct)."""
    clean = frame.astype(object).where(frame.notna(), None)
    return [Execution(**r) for r in clean.to_dict("records")]


def layout(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor=C["surface"], plot_bgcolor=C["surface"],
        font=dict(family="Inter", color=C["text"], size=12), margin=dict(l=12, r=12, t=12, b=12),
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=C["border"], zeroline=False), yaxis=dict(gridcolor=C["border"], zeroline=False),
        hoverlabel=dict(bgcolor=C["bg"], bordercolor=C["border"], font_family="Inter"),
    )
    return fig


def kpi(col, label: str, value: str, sub: str = "", color: str = C["text"]) -> None:
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div>'
                 f'<div class="kpi-value" style="color:{color}">{value}</div>'
                 f'<div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def chart(title: str, fig: go.Figure) -> None:
    st.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('<div class="brand"><span>◎ AgentScope</span> Lite</div>', unsafe_allow_html=True)
    st.caption("Monitor · Trace · Evaluate")
    st.divider()
    st.markdown("**Run demo agent**")
    from agents.demo_agent import ANSWER_PROMPTS, DemoAgent

    question = st.text_input("Question", placeholder="What is (12 + 30) * 2?", label_visibility="collapsed")
    prompt_version = st.selectbox("Prompt version", sorted(ANSWER_PROMPTS), help="System prompt used for the answer")
    if st.button("Run ▶", type="primary", use_container_width=True) and question.strip():
        result = DemoAgent(prompt_version=prompt_version).run(question.strip())
        st.cache_data.clear()
        (st.success if result.status == "success" else st.error)(
            result.answer or result.error or "", icon="✅" if result.status == "success" else "⚠️")
    st.divider()

df_all = load_executions()
if df_all.empty:
    st.markdown('<div class="brand"><span>◎ AgentScope</span> Lite</div>', unsafe_allow_html=True)
    st.info("No executions recorded yet. Run `python examples/run_demo.py` or use the sidebar.")
    st.stop()

with st.sidebar:
    agents = sorted(df_all["agent_name"].unique())
    sel_agents = st.multiselect("Agents", agents, default=agents)
    modes = sorted(df_all["mode"].unique())
    sel_modes = st.multiselect("Mode", modes, default=modes)
    if st.button("↻ Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df = df_all[df_all["agent_name"].isin(sel_agents) & df_all["mode"].isin(sel_modes)].copy()

# ------------------------------------------------------------------ header + KPIs
st.markdown('<div class="brand">Agent <span>Observability</span></div>'
            f'<div class="sub">{len(df)} executions · last run {df_all["start_time"].max():%Y-%m-%d %H:%M:%S} UTC</div>',
            unsafe_allow_html=True)
st.write("")

summary = summarize_rows(to_rows(df)) if not df.empty else None
if summary is None:
    st.warning("No executions match the current filters.")
    st.stop()

cols = st.columns(6)
kpi(cols[0], "Executions", f"{summary.total}", f"{summary.live_runs} live · {summary.mock_runs} mock")
kpi(cols[1], "Success rate", f"{summary.success_rate:.0%}", f"{summary.succeeded} succeeded", C["success"])
kpi(cols[2], "Failure rate", f"{summary.failure_rate:.0%}", f"{summary.failed} failed", C["error"])
kpi(cols[3], "Avg latency", f"{summary.avg_latency_ms:.0f} ms" if summary.avg_latency_ms is not None else "—",
    f"p95 {summary.p95_latency_ms:.0f} ms" if summary.p95_latency_ms is not None else "", C["accent"])
tok = summary.input_tokens + summary.output_tokens
kpi(cols[4], "Tokens", f"{tok:,}" if summary.live_runs else "—",
    f"in {summary.input_tokens:,} · out {summary.output_tokens:,}" if summary.live_runs else "not tracked in mock mode")
kpi(cols[5], "Est. cost", f"${summary.total_cost:.4f}" if summary.live_runs else "—", "USD, priced models only",
    C["primary"])
st.write("")

tab_overview, tab_runs, tab_agents, tab_exp = st.tabs(
    ["Overview", "Executions & traces", "Agent comparison", "Experiments"])

# ------------------------------------------------------------------ overview
with tab_overview:
    left, right = st.columns([2, 1])
    with left:
        fig = go.Figure()
        for status, color in (("success", C["success"]), ("error", C["error"])):
            d = df[df["status"] == status]
            fig.add_trace(go.Scatter(x=d["start_time"], y=d["duration_ms"], mode="markers", name=status,
                                     marker=dict(color=color, size=9, line=dict(width=1, color=C["bg"])),
                                     customdata=d[["agent_name", "user_input"]],
                                     hovertemplate="%{customdata[0]}<br>%{y:.1f} ms<br>%{customdata[1]}<extra></extra>"))
        trend = df.sort_values("start_time")["duration_ms"].rolling(5, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=df.sort_values("start_time")["start_time"], y=trend, name="rolling avg",
                                 line=dict(color=C["primary"], width=2, shape="spline")))
        chart("Latency per execution (ms)", layout(fig).update_yaxes(rangemode="tozero"))
    with right:
        counts = df["status"].value_counts()
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.68, sort=False,
                               marker=dict(colors=[C["success"] if s == "success" else C["error"] for s in counts.index],
                                           line=dict(color=C["surface"], width=3))))
        fig.add_annotation(text=f"<b>{summary.success_rate:.0%}</b><br><span style='font-size:11px'>success</span>",
                           showarrow=False, font=dict(size=22, color=C["text"]))
        chart("Success / failure", layout(fig).update_layout(showlegend=True))

    live = df[df["input_tokens"].notna() | df["output_tokens"].notna()]
    if live.empty:
        st.info("Token usage chart: no live LLM runs yet. Demo/mock runs do not report tokens. "
                "Nothing is estimated or fabricated.", icon="ℹ️")
    else:
        fig = go.Figure([
            go.Bar(x=live["start_time"], y=live["input_tokens"], name="input", marker_color=C["primary"]),
            go.Bar(x=live["start_time"], y=live["output_tokens"], name="output", marker_color=C["accent"]),
        ])
        chart("Token usage per live execution", layout(fig).update_layout(barmode="stack"))

# ------------------------------------------------------------------ executions & traces
with tab_runs:
    table = df.sort_values("start_time", ascending=False)[
        ["start_time", "agent_name", "agent_version", "prompt_version", "status", "mode", "duration_ms",
         "model_name", "input_tokens",
         "output_tokens", "estimated_cost", "user_input", "agent_output", "error", "id"]]
    st.dataframe(table, use_container_width=True, hide_index=True, height=280, column_config={
        "start_time": st.column_config.DatetimeColumn("Started (UTC)", format="MMM DD HH:mm:ss"),
        "duration_ms": st.column_config.NumberColumn("Latency", format="%.1f ms"),
        "estimated_cost": st.column_config.NumberColumn("Cost", format="$%.6f"),
        "id": st.column_config.TextColumn("Execution ID"),
    })

    options = table["id"].tolist()
    label = {r.id: f"{r.start_time:%H:%M:%S} · {r.agent_name} · {r.status} · {r.user_input[:50]}"
             for r in table.itertuples()}
    exec_id = st.selectbox("Inspect trace", options, format_func=label.get)
    if exec_id:
        row = table[table["id"] == exec_id].iloc[0]
        tree, evals = load_trace(exec_id)
        c1, c2 = st.columns([3, 2])
        with c1:
            if tree:
                t0 = min(sp.start_time for _, sp in tree)
                ys = [(" " * d) + ("└ " if d else "") + sp.name for d, sp in tree][::-1]
                spans = [sp for _, sp in tree][::-1]
                kind_color = {"router": C["muted"], "llm": C["primary"], "tool": C["accent"], "response": C["success"]}
                fig = go.Figure(go.Bar(
                    y=ys, x=[sp.duration_ms or 0 for sp in spans], orientation="h",
                    base=[(sp.start_time - t0).total_seconds() * 1000 for sp in spans],
                    marker=dict(color=[C["error"] if sp.status == "error" else kind_color.get(sp.kind, C["muted"])
                                       for sp in spans]),
                    customdata=[[sp.kind, sp.status, sp.error or ""] for sp in spans],
                    hovertemplate="%{y}<br>%{x:.2f} ms · %{customdata[0]} · %{customdata[1]}"
                                  "<br>%{customdata[2]}<extra></extra>"))
                chart(f"Trace waterfall · total {row['duration_ms']:.1f} ms",
                      layout(fig, 60 + 34 * len(spans)).update_xaxes(title="ms since start"))
            else:
                st.caption("No spans recorded for this execution.")
        with c2:
            st.markdown('<div class="card-title">Input</div>', unsafe_allow_html=True)
            st.code(row["user_input"], language=None)
            st.markdown('<div class="card-title">Output</div>', unsafe_allow_html=True)
            st.code(row["agent_output"] or row["error"] or "—", language=None)
            if row["agent_version"] or row["prompt_version"]:
                st.caption(f"agent v{row['agent_version'] or '?'} · prompt {row['prompt_version'] or '?'}")

        if tree:
            st.markdown('<div class="card-title">Span inspector</div>', unsafe_allow_html=True)
            span_labels = {sp.id: f"{'· ' * d}{sp.name}  ({sp.kind}, {sp.duration_ms or 0:.2f} ms, {sp.status})"
                           for d, sp in tree}
            span_id = st.selectbox("Span", list(span_labels), format_func=span_labels.get,
                                   label_visibility="collapsed")
            sp = next(s for _, s in tree if s.id == span_id)
            i1, i2 = st.columns(2)
            i1.caption("Input (redacted)")
            i1.code(sp.input or "—", language=None)
            i2.caption("Output (redacted)")
            i2.code(sp.output or "—", language=None)
            meta = {"model": sp.model_name, "input_tokens": sp.input_tokens, "output_tokens": sp.output_tokens,
                    "estimated_cost_usd": sp.estimated_cost, "error": sp.error, "attributes": sp.attributes}
            st.json({k: v for k, v in meta.items() if v not in (None, {}, "")}, expanded=False)

        st.markdown('<div class="card-title">Evaluation</div>', unsafe_allow_html=True)
        with st.form(f"eval-{exec_id}"):
            e1, e2, e3 = st.columns(3)
            expected = e1.text_input("Expected output (exact match)")
            contains_txt = e2.text_input("Must contain (comma separated)")
            keywords = e3.text_input("Keyword coverage (comma separated)")
            f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
            regex = f1.text_input("Regex")
            max_latency = f2.number_input("Max latency ms", min_value=0.0, value=0.0, step=50.0)
            max_cost = f3.number_input("Max cost $", min_value=0.0, value=0.0, step=0.001, format="%.4f")
            expect_json = f4.checkbox("Expect JSON")
            from evaluation.evaluators import JUDGE_CRITERIA, EvalConfig, evaluate_execution, get_judge

            criteria = st.multiselect("🤖 LLM judge criteria (needs a live provider; otherwise reported as skipped)",
                                      list(JUDGE_CRITERIA))
            if st.form_submit_button("Run evaluators"):
                split = lambda s: [x.strip() for x in s.split(",") if x.strip()]  # noqa: E731
                config = EvalConfig(expected=expected or None, contains=split(contains_txt), keywords=split(keywords),
                                    regex=regex or None, expect_json=expect_json,
                                    max_latency_ms=max_latency or None, max_cost_usd=max_cost or None,
                                    judge_criteria=criteria)
                report = evaluate_execution(exec_id, config, get_judge() if criteria else None)
                st.session_state["eval_skipped"] = report.skipped
                st.rerun()
        for name, reason in st.session_state.pop("eval_skipped", {}).items():
            st.info(f"Skipped **{name}**: {reason}", icon="⏭️")
        if evals:
            st.dataframe(pd.DataFrame([{"evaluator": v.evaluator, "type": "🤖 LLM judge (estimate)"
                                        if v.kind == "llm_judge" else "📐 deterministic",
                                        "score": round(v.score, 3), "passed": "✅" if v.passed else "❌",
                                        "reasoning": v.reasoning or "", "judge": v.judge_model or "",
                                        "details": str(v.details)}
                                       for v in evals]), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ agent comparison
with tab_agents:
    rows = []
    keyed = df.assign(_v=df["agent_version"].fillna("?"), _p=df["prompt_version"].fillna("-"))
    for (name, ver, prm), g in keyed.groupby(["agent_name", "_v", "_p"]):
        s = summarize_rows(to_rows(g.drop(columns=["_v", "_p"])))
        label = name if ver == "?" else f"{name} v{ver}" + ("" if prm == "-" else f" · {prm}")
        rows.append({"agent": label, "runs": s.total, "success_rate": s.success_rate,
                     "avg_latency_ms": s.avg_latency_ms, "p95_latency_ms": s.p95_latency_ms,
                     "tokens": s.input_tokens + s.output_tokens, "cost_usd": s.total_cost})
    comp = pd.DataFrame(rows)
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=comp["agent"], y=comp["success_rate"], marker_color=C["success"],
                               text=[f"{v:.0%}" for v in comp["success_rate"]], textposition="outside"))
        chart("Success rate by agent", layout(fig).update_yaxes(tickformat=".0%", range=[0, 1.15]))
    with b:
        fig = go.Figure([go.Bar(x=comp["agent"], y=comp["avg_latency_ms"], name="avg", marker_color=C["accent"]),
                         go.Bar(x=comp["agent"], y=comp["p95_latency_ms"], name="p95", marker_color=C["primary"])])
        chart("Latency by agent (ms)", layout(fig))
    st.dataframe(comp.assign(success_rate=comp["success_rate"] * 100), hide_index=True,
                 use_container_width=True, column_config={
        "success_rate": st.column_config.ProgressColumn("Success", format="%.0f%%", min_value=0, max_value=100),
        "avg_latency_ms": st.column_config.NumberColumn("Avg ms", format="%.1f"),
        "p95_latency_ms": st.column_config.NumberColumn("p95 ms", format="%.1f"),
        "cost_usd": st.column_config.NumberColumn("Cost", format="$%.6f"),
    })

    with st.expander("Model pricing (used for cost estimates)"):
        with session_scope() as s:
            prices = [{"model": p.model, "input $/1M": p.input_per_million, "output $/1M": p.output_per_million,
                       "as of": p.price_as_of, "source": p.source, "updated (UTC)": p.updated_at}
                      for p in s.scalars(select(ModelPrice).order_by(ModelPrice.model))]
        if prices:
            st.dataframe(pd.DataFrame(prices), hide_index=True, use_container_width=True)
        else:
            st.caption("No prices stored, so costs show as unavailable.")
        st.caption("Manage with `python -m monitoring.pricing load config/pricing.json` or `PUT /pricing/{model}`. "
                   "Verify prices against the source: they change.")

# ------------------------------------------------------------------ experiments
CHANGE_LABEL = {"regressed": "▼ regressed", "improved": "▲ improved",
                "unchanged_fail": "• still failing", "unchanged_pass": "✓ still passing"}


def _fmt_delta(v, unit: str = "", pct: bool = False) -> str:
    if v is None:
        return "—"
    return f"{v:+.0%}" if pct else f"{v:+.2f}{unit}"


with tab_exp:
    with session_scope() as s:
        datasets = {d.name: (d.id, len(d.items), d.description) for d in s.scalars(select(Dataset).order_by(Dataset.id))}
    if not datasets:
        st.info("No datasets yet. Load one with `python -m experiments load datasets/demo_qa.jsonl` "
                "and run `python -m experiments run --dataset demo_qa`.")
    else:
        ds_name = st.selectbox("Dataset", list(datasets), key="exp_ds")
        ds_id, n_items, ds_desc = datasets[ds_name]
        st.caption(f"{n_items} items" + (f" · {ds_desc}" if ds_desc else ""))
        with session_scope() as s:
            exps = [dict(id=e.id, name=e.name, agent=e.agent_name, version=e.agent_version, prompt=e.prompt_version,
                         mode=e.mode, status=e.status, created=e.created_at, **{k: e.summary.get(k) for k in (
                             "pass_rate", "avg_score", "errors", "p50_latency_ms", "p95_latency_ms", "total_cost_usd")})
                    for e in s.scalars(select(Experiment).where(Experiment.dataset_id == ds_id)
                                       .order_by(Experiment.created_at.desc()))]
        if not exps:
            st.info(f"No experiments on '{ds_name}' yet: `python -m experiments run --dataset {ds_name}`")
        else:
            board = pd.DataFrame(exps).sort_values(["pass_rate", "avg_score"], ascending=False)
            st.markdown('<div class="card-title">Leaderboard</div>', unsafe_allow_html=True)
            st.dataframe(
                board.drop(columns=["id"]).assign(pass_rate=board["pass_rate"] * 100), hide_index=True,
                use_container_width=True,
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
            else:
                labels = {e["id"]: f"{e['name']} · {e['created']:%m-%d %H:%M}" for e in exps}
                ids = [e["id"] for e in exps]
                c1, c2 = st.columns(2)
                base_id = c1.selectbox("Baseline", ids, index=len(ids) - 1, format_func=labels.get, key="exp_a")
                cand_id = c2.selectbox("Candidate", ids, index=0, format_func=labels.get, key="exp_b")
                if base_id == cand_id:
                    st.warning("Pick two different experiments.")
                else:
                    cmp = compare_experiments(base_id, cand_id)
                    d, counts = cmp["deltas"], cmp["counts"]
                    k = st.columns(5)
                    pr = d["pass_rate"]
                    kpi(k[0], "Pass rate Δ", _fmt_delta(pr, pct=True),
                        f"{cmp['baseline']['summary'].get('pass_rate', 0):.0%} → {cmp['candidate']['summary'].get('pass_rate', 0):.0%}",
                        C["success"] if (pr or 0) > 0 else C["error"] if (pr or 0) < 0 else C["text"])
                    kpi(k[1], "Avg score Δ", _fmt_delta(d["avg_score"]), "mean of gating evaluators", C["accent"])
                    kpi(k[2], "p50 latency Δ", _fmt_delta(d["p50_latency_ms"], " ms"), "candidate − baseline")
                    kpi(k[3], "Improved", str(counts["improved"]), "fail → pass", C["success"])
                    kpi(k[4], "Regressed", str(counts["regressed"]), "pass → fail", C["error"])
                    st.write("")

                    left, right = st.columns([1, 1])
                    with left:
                        ra = cmp["baseline"]["summary"].get("evaluator_pass_rates", {})
                        rb = cmp["candidate"]["summary"].get("evaluator_pass_rates", {})
                        names = sorted(set(ra) | set(rb))
                        fig = go.Figure([
                            go.Bar(name="baseline", y=names, x=[ra.get(n) for n in names], orientation="h",
                                   marker_color=C["muted"]),
                            go.Bar(name="candidate", y=names, x=[rb.get(n) for n in names], orientation="h",
                                   marker_color=C["primary"]),
                        ])
                        fig.update_layout(barmode="group", xaxis_tickformat=".0%", xaxis_range=[0, 1])
                        chart("Pass rate by evaluator", layout(fig, 320))
                    with right:
                        order = ["regressed", "improved", "unchanged_fail", "unchanged_pass"]
                        fig = go.Figure(go.Bar(
                            x=[counts[o] for o in order], y=[CHANGE_LABEL[o] for o in order], orientation="h",
                            marker_color=[C["error"], C["success"], C["muted"], C["accent"]]))
                        chart("Item outcomes", layout(fig, 320))

                    rank = {c: i for i, c in enumerate(["regressed", "improved", "unchanged_fail", "unchanged_pass"])}
                    items = sorted(cmp["items"], key=lambda it: (rank[it["change"]], it["position"]))
                    st.markdown('<div class="card-title">Item by item (regressions first)</div>', unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame([{
                        "change": CHANGE_LABEL[it["change"]], "input": it["input"],
                        "baseline output": it["baseline"]["output"], "candidate output": it["candidate"]["output"],
                        "score Δ": it["score_delta"], "latency Δ ms": it["latency_delta_ms"],
                        "candidate trace": it["candidate"]["execution_id"],
                    } for it in items]), hide_index=True, use_container_width=True,
                        column_config={"score Δ": st.column_config.NumberColumn(format="%+.2f"),
                                       "latency Δ ms": st.column_config.NumberColumn(format="%+.1f")})
                    st.caption("Open any trace id in the *Executions & traces* tab. `relevance` is advisory "
                               "and does not decide pass/fail.")
