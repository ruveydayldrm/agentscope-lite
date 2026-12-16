"""Pluggable LLM providers. Without an API key the mock provider is used.

The mock provider NEVER reports token counts: usage stays None, so no fake
token/cost metrics reach the database.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: Optional[int]
    output_tokens: Optional[int]


class BaseLLM:
    provider = "base"
    is_mock = False

    def __init__(self, model: str) -> None:
        self.model = model

    def complete(self, prompt: str, system: str = "") -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


class MockLLM(BaseLLM):
    """Deterministic, offline stand-in. Clearly labeled `[demo mode]`."""

    provider = "mock"
    is_mock = True

    def __init__(self, model: str = "mock-llm") -> None:
        super().__init__(model)

    def complete(self, prompt: str, system: str = "") -> LLMResponse:
        tool = re.search(r"Tool result \((\w+)\): (.*)", prompt)
        if tool:
            text = f"[demo mode] The {tool.group(1)} tool returned: {tool.group(2).strip()}"
        else:
            text = ("[demo mode] No LLM provider is configured, so open-ended questions are not answered. "
                    "Set ANTHROPIC_API_KEY or OPENAI_API_KEY to enable live answers.")
        return LLMResponse(text=text, model=self.model, input_tokens=None, output_tokens=None)


class AnthropicLLM(BaseLLM):
    provider = "anthropic"

    def __init__(self, model: Optional[str] = None) -> None:
        import anthropic  # optional dependency

        super().__init__(model or os.getenv("AGENTSCOPE_MODEL", "claude-haiku-5-5"))
        self._client = anthropic.Anthropic()

    def complete(self, prompt: str, system: str = "") -> LLMResponse:
        msg = self._client.messages.create(
            model=self.model, max_tokens=512, system=system or None,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return LLMResponse(text, msg.model, msg.usage.input_tokens, msg.usage.output_tokens)


class OpenAILLM(BaseLLM):
    """OpenAI or any OpenAI-compatible endpoint (set OPENAI_BASE_URL)."""

    provider = "openai"

    def __init__(self, model: Optional[str] = None) -> None:
        import openai  # optional dependency

        super().__init__(model or os.getenv("AGENTSCOPE_MODEL", "gpt-4o-mini"))
        self._client = openai.OpenAI()

    def complete(self, prompt: str, system: str = "") -> LLMResponse:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        resp = self._client.chat.completions.create(model=self.model, messages=messages, max_tokens=512)
        usage = resp.usage
        return LLMResponse(
            resp.choices[0].message.content or "", resp.model,
            usage.prompt_tokens if usage else None, usage.completion_tokens if usage else None,
        )


def get_llm(provider: Optional[str] = None) -> BaseLLM:
    """AGENTSCOPE_LLM_PROVIDER = auto (default) | anthropic | openai | mock."""
    provider = (provider or os.getenv("AGENTSCOPE_LLM_PROVIDER", "auto")).lower()
    if provider == "auto":
        provider = ("anthropic" if os.getenv("ANTHROPIC_API_KEY")
                    else "openai" if os.getenv("OPENAI_API_KEY") else "mock")
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "openai":
        return OpenAILLM()
    return MockLLM()
