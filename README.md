# semantic-cache-proxy

A drop-in, OpenAI-compatible proxy that answers **semantically similar** requests from cache instead
of paying for the model again. "What is our refund window?" and "how long do I have to return
something?" are different strings but the same question — exact-match caching misses that; this
doesn't.

## Why it matters

At scale, a large share of LLM traffic is near-duplicate. Exact-key caches catch almost none of it
because real prompts vary by punctuation, phrasing, and whitespace. A similarity cache turns those
repeats into sub-millisecond hits — cutting both spend and tail latency — which is an infrastructure
and unit-economics win, not a model-quality one.

## Design

| Piece | Approach |
|---|---|
| Match | Cosine nearest-neighbour over prompt embeddings, gated by a threshold |
| Buckets | Separate caches per `(model, temperature, max_tokens)` so settings never cross-contaminate |
| Freshness | Per-entry TTL with an injectable clock |
| Eviction | LRU at capacity |
| Embedding | Offline hashing embedder by default; swap in any `embed_one` implementation |
| Surface | `POST /v1/chat/completions` (OpenAI shape) + `GET /stats` for hit rate |

```
request ─► bucket by model+params ─► nearest cached prompt ≥ threshold ?
                                          │ yes ─► return cached  (cached: true)
                                          │ no  ─► call upstream ─► store ─► return
```

## Quickstart

```bash
uv sync --extra dev --extra serve
export LLM_PROVIDER=anthropic        # upstream: anthropic | openai | ollama
uv run scache --port 8000 --threshold 0.95
# point any OpenAI client at http://localhost:8000/v1
```

```python
from scache import SemanticCache
cache = SemanticCache(threshold=0.95, ttl_seconds=300)
cache.put("how do I reset my password", "use the reset link")
cache.get("How do I reset my password?")   # -> "use the reset link" (cache hit)
```

## Develop

```bash
uv run pytest      # cache logic + the proxy via FastAPI TestClient (fake upstream), no network
uv run ruff check .
```

MIT licensed.
