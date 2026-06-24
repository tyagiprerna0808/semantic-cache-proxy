"""Semantic caching for LLM APIs: match near-duplicate prompts and skip the upstream call."""

from scache.cache import CacheStats, SemanticCache
from scache.embedder import HashingEmbedder

__all__ = ["SemanticCache", "CacheStats", "HashingEmbedder"]
