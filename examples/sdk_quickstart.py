"""Instrument a plain-Python agent with the SDK and send traces over HTTP.

No LangGraph, no server imports: this file could live in any other project.

    uvicorn app.main:app            # terminal 1
    python examples/sdk_quickstart.py   # terminal 2

The agents here are rule-based (mode="no_llm"), so they report no tokens.
With a real LLM, call span.record_usage(model, input_tokens, output_tokens).
"""
from __future__ import annotations

import asyncio
import re

from agentscope_sdk import AgentScope, observe

DOCS = {
    "refund": "Refunds are issued within 14 days of purchase if the item is unused.",
    "shipping": "Standard shipping takes 3-5 business days; express takes 1-2.",
    "warranty": "All devices include a 2-year limited warranty covering manufacturing defects.",
}

client = AgentScope(endpoint="http://localhost:8000")  # or AGENTSCOPE_ENDPOINT / AGENTSCOPE_API_KEY


# ------------------------------------------------------------------ sync agent with @observe
@observe(kind="retrieval")
def retrieve(query: str) -> list[str]:
    return [text for topic, text in DOCS.items() if topic in query.lower()]


@observe(kind="tool")
def extract_numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:-\d+)?", text)


def support_agent(question: str) -> str:
    with client.trace("support-agent", input=question, agent_version="0.2.0", mode="no_llm") as trace:
        docs = retrieve(question)
        if not docs:
            raise LookupError(f"no document matches: {question!r}")  # recorded as a failed trace
        with trace.span("compose_answer", kind="response", input=docs) as span:
            answer = f"{docs[0]} (key figures: {', '.join(extract_numbers(docs[0])) or 'none'})"
            span.set_output(answer)
        trace.set_output(answer)
        return answer


# ------------------------------------------------------------------ async agent: concurrent spans
@observe(kind="tool")
async def analyze_section(section: str) -> dict:
    await asyncio.sleep(0.02)  # stands in for I/O
    return {"section": section[:20], "words": len(section.split())}


async def document_agent(document: str) -> dict:
    async with client.trace("document-agent", input=document, agent_version="0.1.0", mode="no_llm") as trace:
        async with trace.span("analyze_sections", kind="custom"):
            sections = [s for s in document.split("\n") if s.strip()]
            results = await asyncio.gather(*(analyze_section(s) for s in sections))  # children share the parent span
        summary = {"sections": len(results), "total_words": sum(r["words"] for r in results)}
        trace.set_output(summary)
        return summary


if __name__ == "__main__":
    for q in ["What is your refund policy?", "How long does shipping take?", "Do you sell gift cards?"]:
        try:
            print("OK :", support_agent(q))
        except LookupError as exc:
            print("ERR:", exc)
    print("OK :", asyncio.run(document_agent("Intro to the report\nResults were strong\nNext steps are clear")))

    client.flush()
    print(f"\nTransport stats: {client.stats}")
    print("Open the dashboard to see the traces: streamlit run app/dashboard.py")
