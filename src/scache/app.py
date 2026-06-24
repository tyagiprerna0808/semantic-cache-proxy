"""OpenAI-compatible FastAPI proxy. Drop-in: point your client's base URL here.

Requests are bucketed by (model, temperature, max_tokens) so different decoding settings never
share cached answers; within a bucket, prompts are matched semantically.
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI
from pydantic import BaseModel

from scache.cache import SemanticCache
from scache.embedder import HashingEmbedder
from scache.upstream import openai_response, provider_upstream


class ChatRequest(BaseModel):
    model: str
    messages: list[dict]
    temperature: float | None = None
    max_tokens: int | None = None


def _prompt_text(messages: list[dict]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


def create_app(
    upstream: Callable[..., str] = provider_upstream,
    *,
    embedder: object | None = None,
    threshold: float = 0.95,
    ttl_seconds: float = 300.0,
    capacity: int = 1000,
) -> FastAPI:
    app = FastAPI(title="semantic-cache-proxy")
    embedder = embedder or HashingEmbedder()
    buckets: dict[str, SemanticCache] = {}

    def cache_for(req: ChatRequest) -> SemanticCache:
        key = f"{req.model}|{req.temperature}|{req.max_tokens}"
        if key not in buckets:
            buckets[key] = SemanticCache(embedder, threshold=threshold,
                                         ttl_seconds=ttl_seconds, capacity=capacity)
        return buckets[key]

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest) -> dict:
        cache = cache_for(req)
        prompt = _prompt_text(req.messages)
        hit = cache.get(prompt)
        if hit is not None:
            return openai_response(req.model, hit, cached=True)
        content = upstream(req.model, req.messages,
                           temperature=req.temperature, max_tokens=req.max_tokens)
        cache.put(prompt, content)
        return openai_response(req.model, content, cached=False)

    @app.get("/stats")
    def stats() -> dict:
        return {k: vars(c.stats) for k, c in buckets.items()}

    return app
