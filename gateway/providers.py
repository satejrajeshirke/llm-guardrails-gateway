"""LLM provider chain with automatic fallback.

Providers are tried in order. A provider that raises (timeout, 429, 5xx, missing key) is
skipped and the next one serves the request, so one vendor outage does not take the product down.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage


class EchoModel:
    """Offline stand-in model: repeats the last user message. Handy for demos and tests."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(content=f"[echo] {messages[-1].content}")


@dataclass
class Provider:
    name: str
    model: Any  # anything with .invoke(messages) -> AIMessage


@dataclass
class ChainResult:
    content: str
    provider: str
    attempts: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


class AllProvidersFailed(RuntimeError):
    def __init__(self, attempts: list[dict]) -> None:
        super().__init__("All LLM providers failed")
        self.attempts = attempts


class ProviderChain:
    def __init__(self, providers: list[Provider]) -> None:
        if not providers:
            raise ValueError("At least one provider is required")
        self.providers = providers

    def invoke(self, messages: list[BaseMessage]) -> ChainResult:
        attempts: list[dict] = []
        for p in self.providers:
            start = time.perf_counter()
            try:
                msg = p.model.invoke(messages)
            except Exception as exc:
                attempts.append({"provider": p.name, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:300],
                                 "ms": round((time.perf_counter() - start) * 1000, 1)})
                continue
            attempts.append({"provider": p.name, "ok": True, "ms": round((time.perf_counter() - start) * 1000, 1)})
            usage = dict(getattr(msg, "usage_metadata", None) or {})
            return ChainResult(str(msg.content), p.name, attempts, usage)
        raise AllProvidersFailed(attempts)


def build_chain(spec: str) -> ProviderChain:
    """spec: comma-separated LangChain model ids, e.g. "groq:llama-3.3-70b-versatile,google_genai:gemini-2.5-flash".
    Use "echo" for the offline model."""
    providers: list[Provider] = []
    for model_id in [s.strip() for s in spec.split(",") if s.strip()]:
        if model_id == "echo":
            providers.append(Provider("echo", EchoModel()))
            continue
        from langchain.chat_models import init_chat_model

        providers.append(Provider(model_id, init_chat_model(model_id, temperature=0, timeout=30, max_retries=1)))
    return ProviderChain(providers)
