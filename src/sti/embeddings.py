"""Tab 2: dense bi-encoder embeddings + sparse (BM25-ready) term vectors.

One model embeds sentences, chunks, queries and (downstream) topic
centroids and user vectors, all unit-normalised so cosine == dot product
everywhere (shared notation, tab 0).
"""
from __future__ import annotations

import threading
from collections import Counter

import numpy as np

from .config import EmbeddingConfig
from .text_utils import tokenize

_model_lock = threading.Lock()
_model_cache: dict[str, object] = {}


def _load_model(model_name: str):
    with _model_lock:
        if model_name not in _model_cache:
            from sentence_transformers import SentenceTransformer

            _model_cache[model_name] = SentenceTransformer(model_name)
        return _model_cache[model_name]


class Embedder:
    """Wraps a sentence-transformers bi-encoder. `embed_passages` and
    `embed_queries` apply the model's expected prefixes consistently
    (tab 2: "models trained with query/passage pairs often expect prefixes")."""

    def __init__(self, cfg: EmbeddingConfig | None = None):
        self.cfg = cfg or EmbeddingConfig()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = _load_model(self.cfg.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.cfg.dimension), dtype=np.float32)
        vectors = self.model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
        )
        return vectors.astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"{self.cfg.passage_prefix}{t}" for t in texts])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"{self.cfg.query_prefix}{t}" for t in texts])


class DeterministicFakeEmbedder:
    """Dependency-free stand-in with the same interface as `Embedder`, used
    by tests and by the chunking step before a real model is required. Maps
    each distinct lowercase word to a fixed hashed dimension, so texts that
    share vocabulary land close together -- enough to exercise pipeline
    logic (boundary dips, clustering, retrieval ranking shape) without
    downloading a model."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def _encode(self, texts: list[str]) -> np.ndarray:
        import hashlib

        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            words = tokenize(text.lower())
            counts = Counter(w for w in words if w.isalpha())
            for w, c in counts.items():
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dimension] += float(c)
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


def quantize_int8(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension scalar quantisation (tab 2 math). Returns (int8_matrix,
    per-dimension scale alpha) so vectors can be dequantised: x ~= q * alpha."""
    if vectors.size == 0:
        return vectors.astype(np.int8), np.ones(vectors.shape[1] if vectors.ndim > 1 else 0)
    alpha = np.max(np.abs(vectors), axis=0) / 127.0
    alpha = np.where(alpha == 0, 1.0, alpha)
    q = np.round(vectors / alpha).clip(-127, 127).astype(np.int8)
    return q, alpha


def dequantize_int8(q: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * alpha
