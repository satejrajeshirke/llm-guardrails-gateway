"""Guardrails gateway: one endpoint in front of any LLM.

    request ─► auth ─► rate limit ─► injection check ─► PII redaction ─► semantic cache
                                                                         │ miss
                                                                         ▼
    response ◄─ restore caller's PII ◄─ redact leaked PII in output ◄─ provider chain (fallback)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from gateway.cache import SemanticCache
from gateway.injection import InjectionDetector
from gateway.pii import redact, restore
from gateway.providers import AllProvidersFailed, build_chain
from gateway.ratelimit import TokenBucketLimiter


class Settings:
    def __init__(self) -> None:
        self.api_keys = {k.strip() for k in os.getenv("GATEWAY_API_KEYS", "").split(",") if k.strip()}
        self.providers = os.getenv("LLM_PROVIDERS", "echo")
        self.injection_mode = os.getenv("INJECTION_MODE", "block")  # block | flag | off
        self.injection_threshold = float(os.getenv("INJECTION_THRESHOLD", "0.5"))
        self.cache_threshold = float(os.getenv("CACHE_SIMILARITY", "0.88"))
        self.rate_capacity = int(os.getenv("RATE_LIMIT_BURST", "20"))
        self.rate_refill = float(os.getenv("RATE_LIMIT_PER_SECOND", "0.5"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = Settings()
    app.state.settings = s
    app.state.detector = InjectionDetector(threshold=s.injection_threshold)
    app.state.cache = SemanticCache(threshold=s.cache_threshold)
    app.state.limiter = TokenBucketLimiter(s.rate_capacity, s.rate_refill)
    if not hasattr(app.state, "chain"):
        app.state.chain = build_chain(s.providers)
    app.state.metrics = Counter()
    app.state.latencies = []
    yield


app = FastAPI(title="LLM Guardrails Gateway", version="1.0.0", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=32_000)


class ChatIn(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=100)
    use_cache: bool = True


_ROLE = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}


def _client_id(app: FastAPI, api_key: str | None) -> str:
    keys = app.state.settings.api_keys
    if not keys:  # auth disabled (local development)
        return "anonymous"
    if not api_key or api_key not in keys:
        raise HTTPException(401, "Invalid or missing X-API-Key")
    return hashlib.sha256(api_key.encode()).hexdigest()[:12]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def metrics(request: Request) -> dict:
    lat = sorted(request.app.state.latencies[-1000:])
    cache: SemanticCache = request.app.state.cache
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None  # noqa: E731
    return {
        "counters": dict(request.app.state.metrics),
        "cache": {"entries": len(cache), "hits": cache.hits, "misses": cache.misses},
        "latency_ms": {"p50": pct(0.5), "p95": pct(0.95)},
    }


@app.post("/v1/chat")
def chat(body: ChatIn, request: Request, x_api_key: str | None = Header(default=None)):
    start = time.perf_counter()
    st = request.app.state
    m: Counter = st.metrics
    m["requests"] += 1
    client = _client_id(request.app, x_api_key)

    allowed, retry_after = st.limiter.acquire(client)
    if not allowed:
        m["rate_limited"] += 1
        return JSONResponse(
            {"detail": "Rate limit exceeded", "retry_after_s": retry_after},
            status_code=429,
            headers={"Retry-After": str(int(retry_after) + 1)},
        )

    # 1) Prompt-injection check on every user-authored message.
    verdicts = [st.detector.check(msg.content) for msg in body.messages if msg.role == "user"]
    worst = max(verdicts, key=lambda v: v.score) if verdicts else None
    injection = {
        "score": worst.score if worst else 0.0,
        "rules": sorted({r for v in verdicts for r in v.rules}),
        "flagged": bool(worst and worst.is_injection),
    }
    if injection["flagged"] and st.settings.injection_mode == "block":
        m["blocked_injection"] += 1
        raise HTTPException(400, {"error": "prompt_injection_detected", "injection": injection})

    # 2) Redact PII with one placeholder mapping for the whole conversation.
    mapping: dict[str, str] = {}
    redacted = [Message(role=msg.role, content=redact(msg.content, mapping=mapping).text) for msg in body.messages]
    pii_counts = dict(Counter(p.strip("<>").rsplit("_", 1)[0] for p in mapping))
    if mapping:
        m["pii_redacted"] += len(mapping)

    # 3) Semantic cache, keyed on the redacted conversation.
    history = json.dumps([r.model_dump() for r in redacted[:-1]])
    namespace = hashlib.sha256(history.encode()).hexdigest()[:16]
    last_prompt = redacted[-1].content
    cached = st.cache.get(last_prompt, namespace) if body.use_cache else None

    attempts: list[dict] = []
    usage: dict = {}
    if cached:
        entry, similarity = cached
        m["cache_hits"] += 1
        raw, provider = entry.response, f"cache ({entry.model}, sim={similarity})"
    else:
        try:
            result = st.chain.invoke([_ROLE[r.role](r.content) for r in redacted])
        except AllProvidersFailed as exc:
            m["provider_failures"] += 1
            raise HTTPException(502, {"error": "all_providers_failed", "attempts": exc.attempts}) from exc
        raw, provider, attempts, usage = result.content, result.provider, result.attempts, result.usage
        if len(attempts) > 1:
            m["fallbacks"] += 1

    # 4) Output guard: redact PII the model produced on its own, then restore the caller's values.
    out_mapping: dict[str, str] = {}
    leaked = redact(raw, mapping=out_mapping).text
    if not cached and body.use_cache:
        st.cache.put(last_prompt, leaked, provider, namespace)  # cache never stores raw PII
    final = restore(leaked, mapping)

    latency = round((time.perf_counter() - start) * 1000, 1)
    st.latencies.append(latency)
    return {
        "content": final,
        "provider": provider,
        "cached": bool(cached),
        "guardrails": {
            "injection": injection,
            "pii_redacted": pii_counts,
            "output_pii_redacted": dict(Counter(p.strip("<>").rsplit("_", 1)[0] for p in out_mapping)),
        },
        "attempts": attempts,
        "usage": usage,
        "latency_ms": latency,
    }
