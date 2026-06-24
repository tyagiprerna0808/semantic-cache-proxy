from fastapi.testclient import TestClient

from scache.app import create_app
from scache.embedder import HashingEmbedder


def _client(calls):
    def upstream(model, messages, **params):
        calls.append((model, messages))
        return "42"

    return TestClient(create_app(upstream, embedder=HashingEmbedder(), threshold=0.95))


def _post(client, content, model="m"):
    return client.post("/v1/chat/completions",
                       json={"model": model, "messages": [{"role": "user", "content": content}]})


def test_similar_request_served_from_cache():
    calls = []
    client = _client(calls)
    first = _post(client, "what is 6 times 7")
    second = _post(client, "what is 6 times 7?")  # semantically identical

    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert second.json()["choices"][0]["message"]["content"] == "42"
    assert len(calls) == 1  # upstream hit only once


def test_different_model_does_not_share_cache():
    calls = []
    client = _client(calls)
    _post(client, "hello there", model="a")
    _post(client, "hello there", model="b")  # different bucket -> upstream again
    assert len(calls) == 2
