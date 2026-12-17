# ◎ AgentScope Lite

[![CI](https://github.com/ruveydayldrm/agentscope-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/ruveydayldrm/agentscope-lite/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-8B5CF6)

**Lightweight monitoring, tracing and evaluation for AI agents.**

![Experiments: baseline vs agent, item-by-item](docs/screenshots/experiments.png)

AgentScope Lite records every agent execution, including its hierarchical trace, latency, token usage and estimated cost. It stores everything in SQLite, scores outputs with deterministic and LLM-based evaluators, and shows the results in a dark, developer-focused Streamlit dashboard.

The monitoring layer is **framework-independent**, with two ways to integrate:

- **Embedded:** import `monitoring.tracker` and write directly to the database (used by the LangGraph demo agent).
- **Remote:** `pip install ./sdk` and send traces over HTTP from any project, with batching, retries, sampling and client-side redaction.

> Built as a compact portfolio project. The aim is real functionality and readable code, not enterprise scale.

---

## Features

| Area | What it does |
|---|---|
| **Datasets & experiments** | Run any agent version over a JSONL dataset, score every item, get a **leaderboard** and an **item-by-item diff** (improved / regressed) between two runs |
| **Python SDK + HTTP ingestion** | `agentscope-sdk`: sync and async, `@observe` decorator, contextvar propagation, batching, retries, sampling, idempotent ingestion, optional ingest key |
| **Execution tracking** | ID, agent, **agent version, prompt version**, input/output, start/end, duration, status, model, tokens, estimated cost, error |
| **Hierarchical traces** | Nested spans (`router → llm → tool → response`), each with its own **input/output**, duration, status, error, tokens and cost |
| **Redaction** | API keys, bearer tokens, credentials and e-mails are masked, and payloads are size-limited **before** anything is stored |
| **Evaluation engine** | 10 deterministic evaluators, custom Python evaluators, and an **LLM-as-a-Judge** with 7 criteria and validated structured output |
| **Auditable pricing** | Model prices live in the DB with their **source and date**. Unknown price means cost "unavailable", never a guess |
| **Multi-page dashboard** | **Overview** (KPIs, runs and p50/p90/p95 latency over time, top errors), **Traces** (search and filters, click a row → waterfall, span inspector, evaluation form), **Experiments** (leaderboard and diff), **Agents & models** (leaderboard with eval score, cost by model and agent) |
| **REST API** | Run the agent, inspect executions, evaluate, read metrics, manage pricing |
| **Honest demo mode** | Runs without an API key, and never fabricates tokens, costs or judgments |

## Architecture

```mermaid
flowchart LR
    subgraph InProcess["Embedded (same process)"]
        A1[LangGraph demo agent]
        A2["Any function<br/>@tracker.track"]
        T[monitoring/tracker.py]
    end
    subgraph Remote["Remote (any project)"]
        A3[Custom agent]
        SDK["agentscope-sdk<br/>batch · retry · redact"]
    end
    ING["monitoring/ingest.py<br/>validate · redact · price<br/>(single persistence path)"]
    E[evaluation/evaluators.py<br/>deterministic + LLM judge]
    DB[(SQLite<br/>executions · spans ·<br/>evaluations · model_prices)]
    API[FastAPI<br/>app/main.py]
    UI[Streamlit<br/>app/dashboard.py]
    LLM{{LLM provider<br/>Anthropic · OpenAI · Mock}}

    A1 & A2 --> T --> ING
    A1 --> LLM
    A3 --> SDK -->|POST /ingest/traces| API --> ING
    ING --> DB
    E --> DB
    API --> E
    UI --> DB
```

### How monitoring works

1. `tracker.execution(agent, input)` is a context manager. It creates an `ExecutionContext`, starts a monotonic timer (`time.perf_counter`) and yields to the agent.
2. Inside, `run.span(name, kind)` opens a nested span. A stack tracks the current parent, so the hierarchy simply follows your `with` blocks. An exception marks the span (and the execution) as `error`, records `Type: message` and is **re-raised**, so monitoring never swallows errors.
3. `run.record_usage(model, in, out)` adds token counts to the execution *and* to the span currently open, which gives you per-LLM-call usage. Spans capture their payloads with `input=` and `span.set_output(...)` (dicts and lists are stored as JSON).
4. When the block exits, the whole execution and its spans are **redacted**, priced and written to SQLite in **one transaction**. If persistence fails, the error is logged and the agent keeps running, because monitoring must never break the monitored system.
5. Embedded traces and SDK traces both go through `monitoring/ingest.store_trace()`. Validation (unique span ids, no orphan parents, size limits), redaction and pricing are therefore defined exactly once.

### Remote agents (SDK)

```python
from agentscope_sdk import AgentScope, observe

client = AgentScope(endpoint="http://localhost:8000")

@observe(kind="retrieval")
def retrieve(q): ...

with client.trace("support-agent", input=question, agent_version="0.2.0") as trace:
    docs = retrieve(question)
    trace.set_output(answer)
```

`examples/sdk_quickstart.py` contains a sync agent and an async agent with concurrent spans. See [sdk/README.md](sdk/README.md) for batching, retries, sampling and failure behaviour.

```python
from monitoring.tracker import tracker

with tracker.execution("my-agent", question, agent_version="1.2.0", prompt_version="v2") as run:
    with run.span("llm_call", kind="llm", input=prompt) as span:
        resp = client.messages.create(...)
        run.record_usage(resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
        span.set_output(resp.content[0].text)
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
| `contains` | 📐 deterministic | 1 only if **all** required substrings are present |
| `keyword_match` | 📐 deterministic | keyword coverage: share found, passes at a configurable threshold |
| `regex_match` | 📐 deterministic | 1 if the pattern matches |
| `json_validity` | 📐 deterministic | 1 if `json.loads` succeeds |
| `json_schema` | 📐 deterministic | 1 if the output validates against a JSON Schema (errors listed) |
| `response_length` | 📐 deterministic | 1 inside `[min, max]` chars, decays proportionally outside |
| `relevance` | 📐 deterministic | share of the question's content words that appear in the answer. Transparent, but lexical only |
| `latency_threshold` / `cost_threshold` | 📐 deterministic | 1 if at or under the limit |
| custom (`@register_evaluator`) | 📐 deterministic | your own Python function, run on an `EvalInput` |
| `llm_judge:<criterion>` | 🤖 llm_judge | relevance, correctness, helpfulness, groundedness, instruction following, hallucination risk, tool usage. Rated 1–5, normalized to `(raw-1)/4`, passes at ≥ 4 |

**LLM judge details.** One call is made per criterion. The reply must validate against a Pydantic schema (`score` an integer 1–5, `reasoning` required); out-of-range scores are rejected, not clamped. Tool results from the trace are passed as context, so *groundedness* and *tool usage* can be judged. Reasoning and the judge model are stored with the score. Judge scores are labelled as **estimates**, not ground truth.

**Skipped, not failed.** When an evaluator has no honest basis for a score, it is reported as *skipped* with a reason. That covers unknown latency or cost, an invalid regex or schema, judge output that fails validation, and no live judge configured. `LLMJudge` **refuses to run on the mock provider**, because a mocked judgment would be fabricated data.

**Custom evaluators** are plain Python functions registered in-process by the developer. Requests can only pick evaluators by *name*; no user-supplied code is ever executed.

```python
from evaluation.evaluators import EvalConfig, evaluate_execution, get_judge

report = evaluate_execution(execution_id, EvalConfig(contains=["84"], max_latency_ms=500,
                                                     judge_criteria=["groundedness"]), judge=get_judge())
report.results   # list[EvalResult]   report.skipped  # {"llm_judge:groundedness": "no live LLM provider ..."}
```

### Datasets and experiments

"Is prompt v2 better than v1?" should be answered with numbers, not by trying three questions by hand.

1. **Dataset.** A JSONL file; each line has an `input`, its own evaluation config, and optional metadata. Datasets are immutable once loaded, so experiments on them stay comparable.
   ```json
   {"input": "What is (12 + 30) * 2?", "eval": {"contains": ["84"]}, "metadata": {"category": "math"}}
   ```
2. **Experiment.** One agent configuration run over every item. Each item is a normal traced execution, so a failing item opens straight into its trace. An item **passes** if the run succeeded and every gating evaluator passed. `relevance` is lexical, so it is recorded but advisory.
3. **Comparison.** Two experiments on the same dataset are aligned item by item: `improved` (fail → pass), `regressed` (pass → fail), deltas for pass rate, average score, p50/p95 latency, cost and tokens. Cost totals stay `null` if any item is unpriced.

```bash
python -m experiments load datasets/demo_qa.jsonl
python -m experiments run --dataset demo_qa --baseline          # rule-based baseline agent
python -m experiments run --dataset demo_qa --prompt-version v2 # LangGraph agent, prompt v2
python -m experiments list
python -m experiments compare <baseline_id> <candidate_id>
```

The demo compares the LangGraph agent with a rule-based arithmetic baseline (`agents/baseline.py`), and the result is real: 50% → 80% pass rate. The agent improves on 4 tool questions, and it **regresses** on `10 / 0`: the baseline handles division by zero, but the agent's tool raises. In mock mode, prompt v1 and v2 produce the same answers, so their comparison only differs once a live provider is set. Your own agent plugs in through `FunctionTarget(fn, name=..., version=...)`.

### Cost calculation

`cost = input_tokens × input_price/1M + output_tokens × output_price/1M`, computed for every LLM span and summed per execution. Prices are stored in the `model_prices` table **together with their source URL and date**, and dated model variants are matched by prefix (`gpt-4o-mini-2024-07-18` uses the `gpt-4o-mini` price). Cost is `NULL` (shown as "unavailable") when tokens are unknown or a model has no price. If even one call in an execution is unpriced, the execution total is `NULL`, because a partial sum would understate the real cost.

```bash
python -m monitoring.pricing load config/pricing.json     # example prices, verify them first
python -m monitoring.pricing set my-model 1.0 4.0 --source https://provider.com/pricing --as-of 2026-12-01
python -m monitoring.pricing list
```

### Redaction

Before persisting anything, `monitoring/redaction.py` masks Anthropic/OpenAI-style keys, AWS access keys, bearer tokens, `password=` / `api_key:` style credentials and e-mail addresses. It is applied to inputs, outputs, errors and span attributes. Payloads longer than `AGENTSCOPE_MAX_PAYLOAD_CHARS` (default 10 000) are truncated. Add your own patterns with `add_pattern(name, regex)`, or turn redaction off with `AGENTSCOPE_REDACT=0`.

## Tech stack

Python 3.11 · FastAPI · Streamlit · SQLite + SQLAlchemy 2.0 · Pydantic v2 · Plotly · LangGraph · Pytest · Docker

## Project structure

```
agentscope-lite/
├── app/            main.py (FastAPI) · dashboard.py (Streamlit entry + navigation) · ui.py (theme, helpers)
│   └── views/      overview.py · traces.py · experiments.py · models.py
├── agents/         demo_agent.py (LangGraph) · baseline.py (rule-based) · llm.py (providers + mock)
├── monitoring/     tracker.py · trace.py · ingest.py · metrics.py · pricing.py · redaction.py
├── evaluation/     evaluators.py
├── experiments/    datasets.py · runner.py · __main__.py (CLI)
├── datasets/       demo_qa.jsonl
├── database/       models.py · connection.py
├── sdk/            agentscope_sdk/ (client · transport · redaction) · pyproject.toml
├── config/         pricing.json (example prices with source + date)
├── examples/       run_demo.py · sdk_quickstart.py
├── tests/          68 tests (incl. a headless render of every dashboard page)
├── .github/        CI: tests on 3.11 + 3.12, demo end to end, Docker build + container smoke test
├── docs/           screenshots/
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
python examples/sdk_quickstart.py    #    (with the API running) send traces over HTTP via the SDK
streamlit run app/dashboard.py       # 2. dashboard  -> http://localhost:8501
uvicorn app.main:app --reload        # 3. REST API   -> http://localhost:8000/docs
pytest                               # 4. tests
```

**Docker:** `docker build -t agentscope-lite . && docker run -p 8501:8501 -p 8000:8000 agentscope-lite`

### API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Provider and mode |
| POST | `/ingest/traces` | Batch trace ingestion (SDK or any HTTP client). Idempotent. Bearer key if `AGENTSCOPE_INGEST_KEY` is set |
| POST | `/agent/run` | `{"question": "...", "prompt_version": "v1"}` runs the traced demo agent |
| GET | `/executions` | Recent executions (`limit`, `agent_name`) |
| GET | `/executions/{id}` | Execution with its span tree (inputs/outputs) and evaluations |
| POST | `/executions/{id}/evaluate` | `EvalConfig` body (`expected`, `contains`, `regex`, `json_schema`, `max_latency_ms`, `judge_criteria`, …), returns `{results, skipped}` |
| GET | `/metrics`, `/metrics/agents` | Aggregates overall and per agent |
| GET / PUT | `/pricing`, `/pricing/{model}` | List prices / set a price (source required) |
| GET / POST | `/datasets`, `/datasets/{name}` | List / create (`{name, items: [...]}`, 409 if the name exists) / read items |
| POST | `/experiments` | `{"dataset": "demo_qa", "agent": "demo" \| "baseline", "prompt_version": "v2"}` runs synchronously |
| GET | `/experiments`, `/experiments/{id}` | List (filter by `dataset`) / per-item results |
| GET | `/experiments/compare?baseline=&candidate=` | Item-by-item diff and metric deltas |

## Demo mode: what is real and what is not

With no API key the agent uses `MockLLM`:

- ✅ **Real:** routing, tool execution, latency, spans, success and failure (e.g. `10 / 0` really fails inside the tool), persistence, evaluations.
- 🚫 **Not reported:** tokens and cost stay `NULL`. Answers are template text clearly prefixed with `[demo mode]`, and executions are tagged `mode = "mock"` so the dashboard can filter them.

## Screenshots

Captured from the real dashboard after `python examples/run_demo.py` (mock mode, so tokens and cost show as not tracked).

| Overview | Traces |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Traces](docs/screenshots/traces.png) |
| **Experiments** | **Agents & models** |
| ![Experiments](docs/screenshots/experiments.png) | ![Agents & models](docs/screenshots/models.png) |

## Design decisions

- **Context managers instead of callbacks.** Instrumentation is a `with` block, so it works with any framework and nesting is implicit. LangGraph nodes receive the `ExecutionContext` through `config["configurable"]`, not through global state, which keeps them thread-safe.
- **Buffer, then persist once.** Spans are collected in memory and written in a single transaction at the end of the execution. This means fewer writes, and no half-written traces.
- **`None` ≠ `0`.** Unknown tokens or cost stay `NULL` all the way to the UI ("not tracked"), so averages and totals are never polluted with fake zeros.
- **Monotonic timing.** Durations use `perf_counter`; wall-clock UTC timestamps are only used for ordering and display.
- **Safe tools.** The calculator walks the Python AST with a whitelist of operators instead of calling `eval`.
- **SQLite + SQLAlchemy.** Setup is zero-ops, and the database can be swapped through `AGENTSCOPE_DB_URL`. A small additive migration adds new nullable columns to databases created by older versions; Alembic is the natural next step.
- **Versions on every execution.** `agent_version` and `prompt_version` are first-class columns, so any change can be compared on real data. This is the foundation for dataset-based experiments.
- **Redact at the boundary.** Masking happens in the tracker right before persistence, so no code path can store a raw secret by accident.

## Limitations and future improvements

- Aggregates are computed in Python. That is fine for thousands of rows; for larger volumes, move them to SQL.
- Spans are persisted only when the execution ends, so long-running executions are not visible live.
- The relevance score is lexical. Embedding-based similarity would capture semantics.
- Prices are user-maintained: the source and date are stored, but nothing fetches updates automatically.
- Redaction is pattern-based and conservative. It does not detect names, addresses or other free-form PII.
- SDK delivery is at-most-once once retries are exhausted: there is no on-disk buffer, so traces are lost if the server stays down.
- The ingest key is a single shared secret, not per-user authentication, which is intentionally out of scope.
- Experiments run sequentially and synchronously (also via the API), which is fine for hundreds of items. Large datasets would need a worker and concurrency.
- The dashboard loads executions into pandas on each refresh (cached for 5 s). That is fine for tens of thousands of rows; beyond that, aggregate in SQL and paginate.
- Possible next steps: an optional OpenTelemetry exporter, embedding-based relevance, and concurrent experiment runs.
