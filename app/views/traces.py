import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui import C, chart, empty_state, filtered, header, layout, load_executions, load_trace
from evaluation.evaluators import JUDGE_CRITERIA, EvalConfig, evaluate_execution, get_judge

header("Traces", "Find an execution, open its span tree, evaluate it")
if empty_state():
    st.stop()

df = filtered(load_executions())

# ------------------------------------------------------------------ filters
f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
query = f1.text_input("Search input / output / error", placeholder="e.g. ZeroDivision, 1024, clock")
status = f2.multiselect("Status", ["success", "error"], placeholder="any")
versions = sorted(v for v in df["prompt_version"].dropna().unique())
prompt = f3.multiselect("Prompt version", versions, placeholder="any")
max_lat = float(df["duration_ms"].max() or 0) if not df.empty else 0.0
min_ms = f4.number_input("Min latency (ms)", min_value=0.0, max_value=max(max_lat, 1.0), value=0.0, step=5.0)

if query:
    text = (df["user_input"].fillna("") + " " + df["agent_output"].fillna("") + " " + df["error"].fillna(""))
    df = df[text.str.contains(query, case=False, regex=False)]
if status:
    df = df[df["status"].isin(status)]
if prompt:
    df = df[df["prompt_version"].isin(prompt)]
if min_ms:
    df = df[df["duration_ms"].fillna(0) >= min_ms]

if df.empty:
    st.warning("No executions match these filters.")
    st.stop()

table = df.sort_values("start_time", ascending=False)[
    ["start_time", "agent_name", "agent_version", "prompt_version", "status", "mode", "duration_ms",
     "model_name", "input_tokens", "output_tokens", "estimated_cost", "user_input", "agent_output", "error", "id"]
].reset_index(drop=True)
st.caption(f"{len(table)} executions · click a row to open its trace")
event = st.dataframe(table, width="stretch", hide_index=True, height=300, on_select="rerun",
                     selection_mode="single-row", key="trace_table", column_config={
    "start_time": st.column_config.DatetimeColumn("Started (UTC)", format="MMM DD HH:mm:ss"),
    "duration_ms": st.column_config.NumberColumn("Latency", format="%.1f ms"),
    "estimated_cost": st.column_config.NumberColumn("Cost", format="$%.6f"),
    "id": st.column_config.TextColumn("Execution ID"),
})
selected = event.selection.rows if event and event.selection else []
row = table.iloc[selected[0] if selected else 0]
exec_id = row["id"]

# ------------------------------------------------------------------ trace
st.divider()
badge = C["success"] if row["status"] == "success" else C["error"]
st.markdown(f'<div class="card-title">{row["agent_name"]} · <span style="color:{badge}">{row["status"]}</span> · '
            f'<span class="sub">{exec_id}</span></div>', unsafe_allow_html=True)
tree, evals = load_trace(exec_id)
c1, c2 = st.columns([3, 2])
with c1:
    if tree:
        t0 = min(sp.start_time for _, sp in tree)
        ys = [(" " * d) + ("└ " if d else "") + sp.name for d, sp in tree][::-1]
        spans = [sp for _, sp in tree][::-1]
        kind_color = {"router": C["muted"], "llm": C["primary"], "tool": C["accent"], "response": C["success"]}
        fig = go.Figure(go.Bar(
            y=ys, x=[sp.duration_ms or 0 for sp in spans], orientation="h",
            base=[(sp.start_time - t0).total_seconds() * 1000 for sp in spans],
            marker=dict(color=[C["error"] if sp.status == "error" else kind_color.get(sp.kind, C["muted"])
                               for sp in spans]),
            customdata=[[sp.kind, sp.status, sp.error or ""] for sp in spans],
            hovertemplate="%{y}<br>%{x:.2f} ms · %{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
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
    span_id = st.selectbox("Span", list(span_labels), format_func=span_labels.get, label_visibility="collapsed")
    sp = next(x for _, x in tree if x.id == span_id)
    i1, i2 = st.columns(2)
    i1.caption("Input (redacted)")
    i1.code(sp.input or "—", language=None)
    i2.caption("Output (redacted)")
    i2.code(sp.output or "—", language=None)
    meta = {"model": sp.model_name, "input_tokens": sp.input_tokens, "output_tokens": sp.output_tokens,
            "estimated_cost_usd": sp.estimated_cost, "error": sp.error, "attributes": sp.attributes}
    st.json({k: v for k, v in meta.items() if v not in (None, {}, "")}, expanded=False)

# ------------------------------------------------------------------ evaluation
st.markdown('<div class="card-title">Evaluation</div>', unsafe_allow_html=True)
with st.form(f"eval-{exec_id}"):
    e1, e2, e3 = st.columns(3)
    expected = e1.text_input("Expected output (exact match)")
    contains_txt = e2.text_input("Must contain (comma separated)")
    keywords = e3.text_input("Keyword coverage (comma separated)")
    g1, g2, g3, g4 = st.columns([2, 1, 1, 1])
    regex = g1.text_input("Regex")
    max_latency = g2.number_input("Max latency ms", min_value=0.0, value=0.0, step=50.0)
    max_cost = g3.number_input("Max cost $", min_value=0.0, value=0.0, step=0.001, format="%.4f")
    expect_json = g4.checkbox("Expect JSON")
    criteria = st.multiselect("🤖 LLM judge criteria (needs a live provider; otherwise reported as skipped)",
                              list(JUDGE_CRITERIA))
    if st.form_submit_button("Run evaluators"):
        split = lambda v: [x.strip() for x in v.split(",") if x.strip()]  # noqa: E731
        config = EvalConfig(expected=expected or None, contains=split(contains_txt), keywords=split(keywords),
                            regex=regex or None, expect_json=expect_json,
                            max_latency_ms=max_latency or None, max_cost_usd=max_cost or None,
                            judge_criteria=criteria)
        report = evaluate_execution(exec_id, config, get_judge() if criteria else None)
        st.session_state["eval_skipped"] = report.skipped
        st.cache_data.clear()
        st.rerun()
for name, reason in st.session_state.pop("eval_skipped", {}).items():
    st.info(f"Skipped **{name}**: {reason}", icon="⏭️")
if evals:
    st.dataframe(pd.DataFrame([{"evaluator": v.evaluator,
                                "type": "🤖 LLM judge (estimate)" if v.kind == "llm_judge" else "📐 deterministic",
                                "score": round(v.score, 3), "passed": "✅" if v.passed else "❌",
                                "reasoning": v.reasoning or "", "judge": v.judge_model or "",
                                "details": str(v.details)} for v in evals]), hide_index=True, width="stretch")
