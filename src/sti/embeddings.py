"""Tab 2: dense bi-encoder embeddings (ONNX runtime, no PyTorch needed).

One model embeds sentences, chunks, queries and (downstream) topic centroids and
user vectors, all unit-normalised so cosine == dot product everywhere.

Why ONNX (fastembed) rather than sentence-transformers/PyTorch: identical
vectors for these models, ~10x smaller install, no GPU stack on a small VM, and
~1,000 short texts/s on 4 CPU cores. A model registry holds the *per-model*
query/passage prefixes -- the original code applied E5-style "query: "/"passage: "
prefixes to MiniLM, which was not trained with them (docs/05_core_ai_findings.md #1).
"""
from __future__ import annotations

import threading
import time
from collections import Counter, OrderedDict

import numpy as np

from .config import EmbeddingConfig
from .text_utils import tokenize

# model -> (dimension, query_prefix, passage_prefix, max_wordpieces)
MODEL_REGISTRY: dict[str, dict] = {
    "sentence-transformers/all-MiniLM-L6-v2": dict(dim=384, qp="", pp="", max_len=256),
    "BAAI/bge-small-en-v1.5": dict(dim=384, qp="Represent this sentence for searching relevant passages: ", pp="", max_len=512),
    "thenlper/gte-base": dict(dim=768, qp="", pp="", max_len=512),
}

_model_lock = threading.Lock()
_model_cache: dict[str, object] = {}


def _load_model(model_name: str, threads: int | None = None):
    with _model_lock:
        if model_name not in _model_cache:
            from fastembed import TextEmbedding

            _model_cache[model_name] = TextEmbedding(model_name=model_name, threads=threads)
        return _model_cache[model_name]


class Embedder:
    """ONNX bi-encoder with per-model prefixes, an LRU query cache and counters
    (used by the scaling analysis to measure throughput)."""

    def __init__(self, cfg: EmbeddingConfig | None = None):
        self.cfg = cfg or EmbeddingConfig()
        spec = MODEL_REGISTRY.get(self.cfg.model_name, {})
        self.dimension = spec.get("dim", self.cfg.dimension)
        self.query_prefix = self.cfg.query_prefix if self.cfg.query_prefix is not None else spec.get("qp", "")
        self.passage_prefix = self.cfg.passage_prefix if self.cfg.passage_prefix is not None else spec.get("pp", "")
        self._model = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.texts_encoded = 0
        self.encode_seconds = 0.0
        self.cache_hits = 0

    @property
    def model(self):
        if self._model is None:
            self._model = _load_model(self.cfg.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        t0 = time.perf_counter()
        out = np.asarray(list(self.model.embed(texts, batch_size=self.cfg.batch_size)), dtype=np.float32)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = out / np.where(norms == 0, 1.0, norms)
        self.encode_seconds += time.perf_counter() - t0
        self.texts_encoded += len(texts)
        return out

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"{self.passage_prefix}{t}" for t in texts])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Queries hit an LRU cache keyed by normalised text (tab 2 operational rules)."""
        keys = [" ".join(t.lower().split()) for t in texts]
        result: list[np.ndarray | None] = [None] * len(texts)
        missing: list[int] = []
        with self._cache_lock:
            for i, k in enumerate(keys):
                hit = self._cache.get(k)
                if hit is not None:
                    self._cache.move_to_end(k)
                    result[i] = hit
                    self.cache_hits += 1
                else:
                    missing.append(i)
        if missing:
            vecs = self._encode([f"{self.query_prefix}{texts[i]}" for i in missing])
            with self._cache_lock:
                for i, v in zip(missing, vecs):
                    result[i] = v
                    self._cache[keys[i]] = v
                    if len(self._cache) > self.cfg.query_cache_size:
                        self._cache.popitem(last=False)
        return np.vstack(result) if result else np.zeros((0, self.dimension), dtype=np.float32)


class DeterministicFakeEmbedder:
    """Dependency-free stand-in with the same interface, used by fast unit tests:
    hashed bag-of-words, so texts sharing vocabulary land close together."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.texts_encoded = 0
        self.encode_seconds = 0.0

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
        self.texts_encoded += len(texts)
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
