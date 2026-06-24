from scache.cache import SemanticCache
from scache.embedder import HashingEmbedder


def _cache(**kw):
    return SemanticCache(HashingEmbedder(), **kw)


def test_exact_prompt_is_a_hit():
    cache = _cache(threshold=0.9)
    cache.put("how do I reset my password", "use the reset link")
    assert cache.get("how do I reset my password") == "use the reset link"
    assert cache.stats.hits == 1


def test_punctuation_variation_still_hits():
    cache = _cache(threshold=0.95)
    cache.put("what is 6 times 7", "42")
    assert cache.get("what is 6 times 7?") == "42"  # tokenization ignores the '?'


def test_unrelated_prompt_misses():
    cache = _cache(threshold=0.9)
    cache.put("how do I reset my password", "use the reset link")
    assert cache.get("what is the capital of France") is None


def test_ttl_expiry_with_injected_clock():
    now = [0.0]
    cache = _cache(ttl_seconds=10.0, clock=lambda: now[0])
    cache.put("hello world", "hi")
    assert cache.get("hello world") == "hi"
    now[0] = 11.0
    assert cache.get("hello world") is None


def test_lru_eviction_at_capacity():
    cache = _cache(capacity=2, threshold=0.99)
    cache.put("alpha apple", "A")
    cache.put("bravo banana", "B")
    cache.put("charlie cherry", "C")  # evicts the oldest
    assert len(cache) == 2
    assert cache.get("alpha apple") is None
    assert cache.get("charlie cherry") == "C"
