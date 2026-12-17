"""Shared theme, data loaders, filters and chart helpers for the dashboard pages."""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import func, select

from database.connection import session_scope
from database.models import Evaluation, Execution, Span
from experiments.runner import ADVISORY
from monitoring.trace import build_tree, utcnow

C = dict(bg="#090B14", surface="#141A2A", primary="#8B5CF6", accent="#22D3EE", success="#34D399",
         error="#FB7185", warning="#FBBF24", text="#F1F5F9", muted="#8B93A7", border="#232B40")

RANGES = {"All time": None, "Last hour": timedelta(hours=1), "Last 24 hours": timedelta(days=1),
          "Last 7 days": timedelta(days=7)}

CSS = f"""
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
.card-title {{ font-weight:600; font-size:.95rem; margin:4px 0 2px; }}
[data-testid="stDataFrame"] {{ border:1px solid {C['border']}; border-radius:12px; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background:{C['primary']}26; border-radius:8px; }}
</style>"""


# ------------------------------------------------------------------ data
@st.cache_data(ttl=5)
def load_executions() -> pd.DataFrame:
    cols = [c.name for c in Execution.__table__.columns]
    with session_scope() as s:
        rows = list(s.scalars(select(Execution).order_by(Execution.start_time)))
        return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)


@st.cache_data(ttl=5)
def load_eval_stats() -> pd.DataFrame:
    """Per execution: mean score and pass ratio of its gating evaluations (advisory ones excluded)."""
    with session_scope() as s:
        q = (select(Evaluation.execution_id, func.avg(Evaluation.score), func.avg(Evaluation.passed),
                    func.count())
             .where(Evaluation.evaluator.notin_(ADVISORY)).group_by(Evaluation.execution_id))
        return pd.DataFrame(s.execute(q).all(), columns=["id", "eval_score", "eval_pass_rate", "eval_count"])


def load_trace(execution_id: str) -> tuple[list[tuple[int, Span]], list[Evaluation]]:
    with session_scope() as s:
        e = s.get(Execution, execution_id)
        return build_tree(list(e.spans)), list(e.evaluations)


def to_rows(frame: pd.DataFrame) -> list[Execution]:
    """DataFrame -> transient Execution objects (NaN -> None so metrics stay correct)."""
    cols = [c.name for c in Execution.__table__.columns]
    clean = frame[cols].astype(object).where(frame[cols].notna(), None)
    return [Execution(**r) for r in clean.to_dict("records")]


def filtered(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the global sidebar filters (agents, modes, time range)."""
    ss = st.session_state
    out = df
    if ss.get("f_agents"):
        out = out[out["agent_name"].isin(ss["f_agents"])]
    if ss.get("f_modes"):
        out = out[out["mode"].isin(ss["f_modes"])]
    window = RANGES.get(ss.get("f_range", "All time"))
    if window is not None:
        out = out[out["start_time"] >= utcnow() - window]
    return out.copy()


# ------------------------------------------------------------------ components
def header(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="brand">{title}</div><div class="sub">{sub}</div>', unsafe_allow_html=True)
    st.write("")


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
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def ms(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:,.1f} ms"


def empty_state() -> bool:
    """Show a friendly message and return True when there is nothing to plot."""
    if load_executions().empty:
        st.info("No executions recorded yet. Run `python examples/run_demo.py` or use **Run demo agent** "
                "in the sidebar.")
        return True
    return False
