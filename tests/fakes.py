"""Deterministic bag-of-words hashing embedder: semantically meaningless but content-sensitive,
so pipeline logic (dedup, indexing, topics, persistence, auth) is testable without a model."""
from __future__ import annotations

import hashlib
import re

import numpy as np

DIM = 384


class HashEmbedder:
    def __init__(self, dim: int = DIM):
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
            v[(h >> 20) % self.dim] += 0.5
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.vstack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_queries(self, texts):
        return self.embed_passages(texts)
