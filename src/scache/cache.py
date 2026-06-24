"""Similarity cache: nearest-neighbour lookup above a cosine threshold, with TTL and LRU eviction.

The clock is injectable so TTL behaviour is deterministic under test.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from scache.embedder import HashingEmbedder


@dataclass
class _Entry:
    vector: np.ndarray
    response: str
    expires_at: float


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class SemanticCache:
    embedder: object = field(default_factory=HashingEmbedder)
    threshold: float = 0.95
    capacity: int = 1000
    ttl_seconds: float = 300.0
    clock: Callable[[], float] = time.monotonic
    stats: CacheStats = field(default_factory=CacheStats)

    def __post_init__(self) -> None:
        self._store: OrderedDict[str, _Entry] = OrderedDict()

    def get(self, prompt: str) -> str | None:
        self._evict_expired()
        query = self.embedder.embed_one(prompt)
        best_key, best_sim = None, -1.0
        for key, entry in self._store.items():
            sim = float(query @ entry.vector)
            if sim > best_sim:
                best_key, best_sim = key, sim
        if best_key is not None and best_sim >= self.threshold:
            self._store.move_to_end(best_key)  # LRU: mark as recently used
            self.stats.hits += 1
            return self._store[best_key].response
        self.stats.misses += 1
        return None

    def put(self, prompt: str, response: str) -> None:
        entry = _Entry(self.embedder.embed_one(prompt), response, self.clock() + self.ttl_seconds)
        self._store[prompt] = entry
        self._store.move_to_end(prompt)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)  # evict least-recently-used

    def _evict_expired(self) -> None:
        now = self.clock()
        for key in [k for k, e in self._store.items() if e.expires_at <= now]:
            del self._store[key]

    def __len__(self) -> int:
        self._evict_expired()
        return len(self._store)
