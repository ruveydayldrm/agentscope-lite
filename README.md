# ◎ AgentScope Lite

**Lightweight monitoring, tracing and evaluation for AI agents.**

AgentScope Lite records every agent execution, including its hierarchical trace, latency, token usage and estimated cost. It stores everything in SQLite, scores outputs with deterministic and LLM-based evaluators, and shows the results in a dark, developer-focused Streamlit dashboard.

The monitoring layer is **framework-independent**: you can instrument a LangGraph graph, a raw SDK call or a plain Python function. The included example agent is built with LangGraph.

> Built as a compact portfolio project. The aim is real functionality and readable code, not enterprise scale.

---

## Features

| Area | What it does |
|---|---|
| **Execution tracking** | ID, agent, input/output, start/end, duration, status, model, input/output tokens, estimated cost, error |
| **Hierarchical traces** | Nested spans (`router → llm → tool → response`), each with its own duration, status, error and usage |
| **Evaluation engine** | Exact match, keyword match, response length, JSON validity, lexical relevance, plus an optional **LLM-as-a-Judge** |
| **Analytics dashboard** | KPIs, execution table, latency chart, token chart, success/failure donut, trace waterfall, agent comparison |
| **REST API** | Run the agent, list and inspect executions, trigger evaluations, read metrics |
| **Honest demo mode** | Runs without an API key, and never fabricates token or cost numbers |

## Architecture

```mermaid
flowchart LR
    subgraph Agents
        A1[LangGraph demo agent]
        A2["Any Python function<br/>@tracker.track"]
    end
    subgraph Monitoring["monitoring/ (framework-independent)"]
        T[tracker.py<br/>ExecutionContext]
        S[trace.py<br/>nested spans]
        M[metrics.py<br/>cost & aggregates]
    end
    E[evaluation/evaluators.py<br/>deterministic + LLM judge]
    DB[(SQLite<br/>executions · spans · evaluations)]
    API[FastAPI<br/>app/main.py]
    UI[Streamlit<br/>app/dashboard.py]
    LLM{{LLM provider<br/>Anthropic · OpenAI · Mock}}

    A1 -->|spans + usage| T
    A2 --> T
    A1 --> LLM
    T --> S
    T -->|persist on exit| DB
    E --> DB
    M --> DB
    API --> A1 & M & E
    UI --> M & DB
```

### How monitoring works

1. `tracker.execution(agent, input)` is a context manager. It creates an `ExecutionContext`, starts a monotonic timer (`time.perf_counter`) and yields to the agent.
2. Inside, `run.span(name, kind)` opens a nested span. A stack tracks the current parent, so the hierarchy simply follows your `with` blocks. An exception marks the span (and the execution) as `error`, records `Type: message` and is **re-raised**, so monitoring never swallows errors.
3. `run.record_usage(model, in, out)` adds token counts to the execution *and* to the span currently open, which gives you per-LLM-call usage.
4. When the block exits, the whole execution and its spans are written to SQLite in **one transaction**. If persistence fails, the error is logged and the agent keeps running, because monitoring must never break the monitored system.

```python
from monitoring.tracker import tracker

with tracker.execution("my-agent", question) as run:
    with run.span("llm_call", kind="llm"):
        resp = client.messages.create(...)
        run.record_usage(resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
    run.set_output(answer)

@tracker.track("summarizer")          # or decorate any function
def summarize(text: str) -> str: ...
```

The demo agent produces this trace:

```
Agent Execution  (executions row)
├── route              router
│   └── llm_call       llm      (live mode only)
├── tool:calculator    tool
└── final_response     response
    └── llm_call       llm
```

### Evaluation logic

Results are stored in `evaluations` with a `kind` column, so **deterministic scores and LLM judgments are never mixed up**:

| Evaluator | Kind | Score (0–1) |
|---|---|---|
| `exact_match` | 📐 deterministic | 1 if output equals expected (trimmed, case-insensitive by default) |
| `keyword_match` | 📐 deterministic | share of required keywords found |
| `response_length` | 📐 deterministic | 1 inside `[min, max]` chars, decays proportionally outside |
| `json_validity` | 📐 deterministic | 1 if `json.loads` succeeds |
| `relevance` | 📐 deterministic | share of the question's content words (stop words removed) that appear in the answer. Transparent, but lexical only |
| `llm_judge` | 🤖 llm_judge | model rates 1–5, normalized to `(raw-1)/4`, passes at ≥ 4. The raw score, reasoning, judge model and judge tokens are kept in `details` |

`LLMJudge` **refuses to run on the mock provider**, because a mocked judgment would be fabricated data.

### Cost calculation

`cost = input_tokens × input_price/1M + output_tokens × output_price/1M`. Prices are kept in `monitoring/metrics.py` and also match dated model variants by prefix. When the tokens or the model's price are unknown, cost is stored as `NULL`, not guessed. Add a price with `register_model_price("model", in, out)` or with the environment variable `AGENTSCOPE_PRICING='{"model": [in, out]}'`.

## Tech stack

Python 3.11 · FastAPI · Streamlit · SQLite + SQLAlchemy 2.0 · Pydantic v2 · Plotly · LangGraph · Pytest · Docker

## Project structure

```
agentscope-lite/
├── app/            main.py (FastAPI) · dashboard.py (Streamlit)
├── agents/         demo_agent.py (LangGraph) · llm.py (providers + mock)
├── monitoring/     tracker.py · trace.py · metrics.py
├── evaluation/     evaluators.py
├── database/       models.py · connection.py
├── examples/       run_demo.py
├── tests/          23 tests
├── Dockerfile · requirements.txt · pytest.ini
```

## Installation

```bash
cd agentscope-lite
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### LLM provider (optional)

| Variable | Purpose |
|---|---|
| `AGENTSCOPE_LLM_PROVIDER` | `auto` (default) · `anthropic` · `openai` · `mock` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | `auto` picks whichever key is set; with neither, it uses **mock mode** |
| `AGENTSCOPE_MODEL` | Overrides the default model |
| `OPENAI_BASE_URL` | Any OpenAI-compatible endpoint |
| `AGENTSCOPE_DB_URL` | Default `sqlite:///data/agentscope.db` |

Install the SDK you want with `pip install anthropic` or `pip install openai`.

## Running

```bash
python examples/run_demo.py          # 1. run the example agent and generate real records
streamlit run app/dashboard.py       # 2. dashboard  -> http://localhost:8501
uvicorn app.main:app --reload        # 3. REST API   -> http://localhost:8000/docs
pytest                               # 4. tests
```

**Docker:** `docker build -t agentscope-lite . && docker run -p 8501:8501 -p 8000:8000 agentscope-lite`

### API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Provider and mode |
| POST | `/agent/run` | `{"question": "..."}` runs the traced demo agent |
| GET | `/executions` | Recent executions (`limit`, `agent_name`) |
| GET | `/executions/{id}` | Execution with its span tree and evaluations |
| POST | `/executions/{id}/evaluate` | `{"expected", "keywords", "expect_json"}` |
| GET | `/metrics`, `/metrics/agents` | Aggregates overall and per agent |

## Demo mode: what is real and what is not

With no API key the agent uses `MockLLM`:

- ✅ **Real:** routing, tool execution, latency, spans, success and failure (e.g. `10 / 0` really fails inside the tool), persistence, evaluations.
- 🚫 **Not reported:** tokens and cost stay `NULL`. Answers are template text clearly prefixed with `[demo mode]`, and executions are tagged `mode = "mock"` so the dashboard can filter them.

## Screenshots

> Run the demo, open the dashboard and add your own captures:
>
> `docs/screenshots/overview.png`: KPIs, latency and success/failure
> `docs/screenshots/trace.png`: trace waterfall and evaluations
> `docs/screenshots/agents.png`: agent comparison

## Design decisions

- **Context managers instead of callbacks.** Instrumentation is a `with` block, so it works with any framework and nesting is implicit. LangGraph nodes receive the `ExecutionContext` through `config["configurable"]`, not through global state, which keeps them thread-safe.
- **Buffer, then persist once.** Spans are collected in memory and written in a single transaction at the end of the execution. This means fewer writes, and no half-written traces.
- **`None` ≠ `0`.** Unknown tokens or cost stay `NULL` all the way to the UI ("not tracked"), so averages and totals are never polluted with fake zeros.
- **Monotonic timing.** Durations use `perf_counter`; wall-clock UTC timestamps are only used for ordering and display.
- **Safe tools.** The calculator walks the Python AST with a whitelist of operators instead of calling `eval`.
- **SQLite + SQLAlchemy.** Setup is zero-ops, and the database can be swapped through `AGENTSCOPE_DB_URL`.

## Limitations and future improvements

- Aggregates are computed in Python. That is fine for thousands of rows; for larger volumes, move them to SQL.
- Spans are persisted only when the execution ends, so long-running executions are not visible live.
- The relevance score is lexical. Embedding-based similarity would capture semantics.
- The price table is static and must be kept current by hand.
- Possible next steps: async support, OpenTelemetry export, dataset-based regression evals, alert thresholds and a streaming trace view.
