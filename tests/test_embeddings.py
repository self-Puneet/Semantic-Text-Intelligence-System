"""Tab 2 tests using the dependency-free fake embedder (no model download
needed). Real-model integration is covered separately once sentence-
transformers is installed (test_embeddings_real.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.embeddings import DeterministicFakeEmbedder, dequantize_int8, quantize_int8

TINY = "Ok."
SHORT = "This spray is really nice and smells great."
LONG = " ".join(["The solar panel absorbs sunlight efficiently."] * 50)


def test_embeddings_are_unit_normalised():
    emb = DeterministicFakeEmbedder(dimension=64)
    vectors = emb.embed_passages([TINY, SHORT, LONG])
    norms = np.linalg.norm(vectors, axis=1)
    for n in norms:
        assert abs(n - 1.0) < 1e-5 or n == 0.0


def test_similar_texts_closer_than_dissimilar():
    emb = DeterministicFakeEmbedder(dimension=128)
    a = "The cat sat on the warm mat near the window."
    b = "The cat sat on the warm mat near the door."
    c = "Stock markets fell sharply after the interest rate announcement."
    va, vb, vc = emb.embed_passages([a, b, c])
    sim_ab = float(np.dot(va, vb))
    sim_ac = float(np.dot(va, vc))
    assert sim_ab > sim_ac


def test_empty_input_returns_empty_array():
    emb = DeterministicFakeEmbedder(dimension=32)
    vectors = emb.embed_passages([])
    assert vectors.shape == (0, 32)


def test_varying_length_inputs_all_produce_vectors():
    emb = DeterministicFakeEmbedder(dimension=64)
    texts = [TINY, SHORT, LONG, "a", "", "word " * 500]
    vectors = emb.embed_passages(texts)
    assert vectors.shape == (len(texts), 64)


def test_queries_and_passages_use_same_space():
    emb = DeterministicFakeEmbedder(dimension=64)
    q = emb.embed_queries(["cat mat window"])[0]
    p = emb.embed_passages(["The cat sat on the warm mat near the window."])[0]
    assert float(np.dot(q, p)) > 0.0


def test_int8_quantization_round_trip_small_error():
    emb = DeterministicFakeEmbedder(dimension=64)
    vectors = emb.embed_passages(["one two three", "four five six", "seven eight nine"] * 10)
    q, alpha = quantize_int8(vectors)
    assert q.dtype == np.int8
    recovered = dequantize_int8(q, alpha)
    error = np.abs(recovered - vectors).mean()
    assert error < 0.05


def test_quantization_handles_empty_array():
    q, alpha = quantize_int8(np.zeros((0, 64), dtype=np.float32))
    assert q.shape[0] == 0
