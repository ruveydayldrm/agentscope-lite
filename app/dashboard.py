"""AgentScope Lite - multi-page Streamlit dashboard. Every number comes from SQLite records.

Run:  streamlit run app/dashboard.py
Pages live in app/views/; shared theme and helpers in app/ui.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.ui import CSS, RANGES, load_executions  # noqa: E402

st.set_page_config(page_title="AgentScope Lite", page_icon="◎", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

VIEWS = Path(__file__).parent / "views"
nav = st.navigation({
    "Monitor": [st.Page(VIEWS / "overview.py", title="Overview", icon=":material/monitoring:", default=True),
                st.Page(VIEWS / "traces.py", title="Traces", icon=":material/account_tree:")],
    "Evaluate": [st.Page(VIEWS / "experiments.py", title="Experiments", icon=":material/science:"),
                 st.Page(VIEWS / "models.py", title="Agents & models", icon=":material/leaderboard:")],
})

with st.sidebar:
    st.markdown('<div class="brand"><span>◎ AgentScope</span> Lite</div>', unsafe_allow_html=True)
    st.caption("Monitor · Trace · Evaluate")

    df_all = load_executions()
    if not df_all.empty:  # rendered on every page so the selection survives page switches
        st.markdown("**Filters**")
        agents = sorted(df_all["agent_name"].unique())
        st.multiselect("Agents", agents, key="f_agents", placeholder="all agents")
        st.multiselect("Mode", sorted(df_all["mode"].unique()), key="f_modes", placeholder="all modes")
        st.selectbox("Time range", list(RANGES), key="f_range")

    with st.expander("▶ Run demo agent"):
        from agents.demo_agent import ANSWER_PROMPTS, DemoAgent

        question = st.text_input("Question", placeholder="What is (12 + 30) * 2?")
        prompt_version = st.selectbox("Prompt version", sorted(ANSWER_PROMPTS))
        if st.button("Run", type="primary", width="stretch") and question.strip():
            result = DemoAgent(prompt_version=prompt_version).run(question.strip())
            st.cache_data.clear()
            (st.success if result.status == "success" else st.error)(
                result.answer or result.error or "", icon="✅" if result.status == "success" else "⚠️")
    if st.button("↻ Refresh data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

nav.run()
