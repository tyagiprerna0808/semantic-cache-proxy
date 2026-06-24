"""Deterministic, offline embedder (hashing trick) so the cache runs with no model dependency.

Swap in any embedder exposing ``embed(texts) -> np.ndarray`` of L2-normalized rows for production.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            vec[zlib.crc32(tok.encode()) % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec
