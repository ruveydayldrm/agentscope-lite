import plotly.graph_objects as go
import streamlit as st

from app.ui import C, chart, empty_state, filtered, header, kpi, layout, load_executions, ms, to_rows
from monitoring.metrics import pick_bucket, summarize_rows, timeseries

header("Agent <span>Observability</span>", "Health of every agent at a glance")
if empty_state():
    st.stop()

df_all = load_executions()
df = filtered(df_all)
if df.empty:
    st.warning("No executions match the sidebar filters.")
    st.stop()

rows = to_rows(df)
s = summarize_rows(rows)
st.caption(f"{s.total} executions · last run {df_all['start_time'].max():%Y-%m-%d %H:%M:%S} UTC")

k = st.columns(6)
kpi(k[0], "Executions", f"{s.total}",
    f"{s.live_runs} live · {s.mock_runs} mock · {s.total - s.live_runs - s.mock_runs} no-LLM")
kpi(k[1], "Success rate", f"{s.success_rate:.0%}", f"{s.failed} failed",
    C["success"] if s.success_rate >= 0.9 else C["warning"] if s.success_rate >= 0.7 else C["error"])
kpi(k[2], "p50 latency", ms(s.p50_latency_ms), f"avg {ms(s.avg_latency_ms)}", C["accent"])
kpi(k[3], "p95 latency", ms(s.p95_latency_ms), f"p90 {ms(s.p90_latency_ms)}", C["primary"])
tok = s.input_tokens + s.output_tokens
kpi(k[4], "Tokens", f"{tok:,}" if s.live_runs else "—",
    f"in {s.input_tokens:,} · out {s.output_tokens:,}" if s.live_runs else "not tracked in mock mode")
kpi(k[5], "Est. cost", f"${s.total_cost:.4f}" if s.live_runs else "—", "USD, priced models only")
st.write("")

size, label = pick_bucket(rows)
series = timeseries(rows, size)
x = [p["bucket"] for p in series]
left, right = st.columns(2)
with left:
    fig = go.Figure([go.Bar(x=x, y=[p["succeeded"] for p in series], name="success", marker_color=C["success"]),
                     go.Bar(x=x, y=[p["failed"] for p in series], name="error", marker_color=C["error"])])
    chart(f"Runs over time · per {label}", layout(fig).update_layout(barmode="stack"))
with right:
    fig = go.Figure()
    for key, name, color, dash in (("p50_latency_ms", "p50", C["accent"], "solid"),
                                   ("p90_latency_ms", "p90", C["primary"], "solid"),
                                   ("p95_latency_ms", "p95", C["error"], "dot")):
        fig.add_trace(go.Scatter(x=x, y=[p[key] for p in series], name=name, mode="lines+markers",
                                 line=dict(color=color, width=2, dash=dash), marker=dict(size=6)))
    chart(f"Latency percentiles · per {label} (ms)", layout(fig).update_yaxes(rangemode="tozero"))

left, right = st.columns([1, 2])
with left:
    counts = df["status"].value_counts()
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.68, sort=False,
                           marker=dict(colors=[C["success"] if v == "success" else C["error"] for v in counts.index],
                                       line=dict(color=C["surface"], width=3))))
    fig.add_annotation(text=f"<b>{s.success_rate:.0%}</b><br><span style='font-size:11px'>success</span>",
                       showarrow=False, font=dict(size=22, color=C["text"]))
    chart("Success / failure", layout(fig))
with right:
    errors = df[df["status"] == "error"]
    if errors.empty:
        st.markdown('<div class="card-title">Top errors</div>', unsafe_allow_html=True)
        st.success("No failed executions in this range.")
    else:
        top = errors["error"].fillna("unknown").str.split(":").str[0].value_counts().head(6)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=C["error"]))
        chart("Top error types", layout(fig))

live = df[df["input_tokens"].notna() | df["output_tokens"].notna()]
if live.empty:
    st.info("Token usage: no live LLM runs yet. Mock runs do not report tokens, and nothing is estimated.", icon="ℹ️")
else:
    fig = go.Figure([go.Bar(x=live["start_time"], y=live["input_tokens"], name="input", marker_color=C["primary"]),
                     go.Bar(x=live["start_time"], y=live["output_tokens"], name="output", marker_color=C["accent"])])
    chart("Token usage per live execution", layout(fig).update_layout(barmode="stack"))
