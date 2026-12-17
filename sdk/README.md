# agentscope-sdk

A small Python SDK that sends agent traces to an **AgentScope Lite** server over HTTP. It works with any framework, or with none. Its only dependency is `httpx`.

```bash
pip install -e ./sdk          # from the repository root
```

## Quickstart

```python
from agentscope_sdk import AgentScope, observe

client = AgentScope(endpoint="http://localhost:8000")   # env: AGENTSCOPE_ENDPOINT, AGENTSCOPE_API_KEY

@observe(kind="retrieval")                 # becomes a span when called inside a trace
def retrieve(query): ...

with client.trace("support-agent", input=question, agent_version="1.0.0", prompt_version="v2") as trace:
    docs = retrieve(question)
    with trace.span("llm_call", kind="llm", input=prompt) as span:
        resp = llm.messages.create(...)
        span.record_usage(resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
        span.set_output(resp.content[0].text)
    trace.set_output(answer)
```

Async code works the same way, with `async with client.trace(...)`, `async with trace.span(...)` and `@observe` on `async def` functions.

## Behaviour

| Concern | How it is handled |
|---|---|
| Nesting | `contextvars`: spans nest across function calls, and `asyncio.gather` children attach to the span that was open when they started |
| Errors | The exception is recorded on the span and the trace (type, message, stack trace), then **re-raised** |
| Timing | Monotonic `perf_counter` durations, ISO-8601 UTC timestamps |
| Delivery | A background thread batches traces (`batch_size`, `flush_interval`) |
| Retries | 5xx, 429 and network errors are retried with exponential backoff plus jitter (`max_retries`, `backoff`). Other 4xx errors are not retried |
| Failure isolation | The SDK never raises into your code. If the server is down, traces are counted as `failed` in `client.stats` and a warning is logged |
| Back-pressure | Bounded queue (`max_queue_size`). When it is full, new traces are dropped and counted, instead of blocking the agent |
| Idempotency | Every trace has a client-generated id and the server skips ids it already has, so retries never duplicate data |
| Sampling | `sample_rate` (0–1, env `AGENTSCOPE_SAMPLE_RATE`), decided once per trace |
| Redaction | Keys, tokens, credentials and e-mails are masked **before data leaves the process** (`redact=True`), and payloads are truncated at `max_payload_chars`. The server redacts again |
| Shutdown | `client.flush()` / `client.close()`. `close` is also registered with `atexit` |
| Disable | `AgentScope(enabled=False)`: tracing becomes a no-op |

## Wire format

`POST /ingest/traces` with `{"traces": [...]}` (1–100 traces, ≤ 500 spans each). If the server sets `AGENTSCOPE_INGEST_KEY`, requests must send `Authorization: Bearer <key>`. The response is `{"accepted", "duplicates", "rejected"}`. Any HTTP client can use the endpoint; see `monitoring/ingest.py` for the schema.
