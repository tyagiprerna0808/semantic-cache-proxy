"""Upstream calling + OpenAI-compatible response shaping.

`Upstream` is any callable ``(model, messages, **params) -> str``. The default routes through a
provider-agnostic adapter so the proxy works in front of Anthropic, OpenAI, or Ollama.
"""

from __future__ import annotations

import os
import uuid


def openai_response(model: str, content: str, *, cached: bool) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content},
             "finish_reason": "stop"}
        ],
        "cached": cached,
    }


def provider_upstream(model: str, messages: list[dict], **params) -> str:
    """Call the real backend selected by `LLM_PROVIDER` (anthropic | openai | ollama)."""
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    max_tokens = params.get("max_tokens") or 1024
    if provider == "anthropic":
        import anthropic

        resp = anthropic.Anthropic().messages.create(
            model=model, max_tokens=max_tokens, messages=messages
        )
        return "".join(b.text for b in resp.content if b.type == "text")

    import openai

    base_url = "http://localhost:11434/v1" if provider == "ollama" else None
    api_key = "ollama" if provider == "ollama" else None
    client = openai.OpenAI(base_url=base_url, api_key=api_key)
    resp = client.chat.completions.create(model=model, max_tokens=max_tokens, messages=messages)
    return resp.choices[0].message.content or ""
