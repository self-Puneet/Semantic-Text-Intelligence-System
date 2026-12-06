"""Tab 3 tests. Runs against the cosine-threshold fallback clusterer (no
umap/hdbscan required) to keep this suite fast and dependency-free; a
separate real-library integration test (test_topics_real.py) exercises the
actual UMAP+HDBSCAN path once those are installed."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.config import TopicConfig
from sti.embeddings import DeterministicFakeEmbedder
from sti.topics import (
    effective_num_topics,
    rollup_embedding,
    rollup_weighted_average,
    topic_coverage,
    TopicModel,
)

AI_SENTENCES = [
    "Neural networks learn representations from large datasets automatically.",
    "Deep learning models require substantial compute for training at scale.",
    "Transformer architectures use self-attention to model long-range dependencies.",
    "Gradient descent optimises model weights by following the loss gradient.",
]
COOKING_SENTENCES = [
    "Searing the steak first locks in the juices before roasting.",
    "A pinch of salt early in the dish balances the sweetness later.",
    "Simmer the sauce slowly so the flavours have time to develop.",
    "Resting the meat after cooking keeps it tender and juicy.",
]
MULTI_TOPIC_SENTENCE = "The chef used a neural network to recommend wine pairings for the roast."


@pytest.fixture
def embedder():
    return DeterministicFakeEmbedder(dimension=64)


def _synthetic_separated_embeddings(group_sizes: list[int], dimension: int = 32, noise: float = 0.05) -> np.ndarray:
    """Deterministic embeddings with one well-separated cluster per group,
    for testing the clustering *algorithm* independent of embedding quality
    (which is covered separately in test_embeddings.py / the real-model
    integration test)."""
    rng = np.random.RandomState(42)
    vectors = []
    for g, size in enumerate(group_sizes):
        base = np.zeros(dimension)
        base[g * (dimension // len(group_sizes))] = 1.0
        for _ in range(size):
            v = base + rng.normal(scale=noise, size=dimension)
            v = v / np.linalg.norm(v)
            vectors.append(v)
    return np.array(vectors)


def test_fit_discovers_at_least_two_clusters():
    sentences = AI_SENTENCES + COOKING_SENTENCES
    embeddings = _synthetic_separated_embeddings([len(AI_SENTENCES), len(COOKING_SENTENCES)])
    model = TopicModel(tenant_id="t1", cfg=TopicConfig(min_cluster_size=2))
    model.fit(sentences, embeddings)
    assert len(model.topics) >= 2


def test_soft_weights_sum_to_one_or_zero(embedder):
    sentences = AI_SENTENCES + COOKING_SENTENCES
    embeddings = embedder.embed_passages(sentences)
    model = TopicModel(tenant_id="t2", cfg=TopicConfig(min_cluster_size=2, theta=0.01))
    model.fit(sentences, embeddings)
    for emb in embeddings:
        weights, kappa = model.soft_weights(emb)
        if weights:
            assert abs(sum(weights.values()) - 1.0) < 1e-5
        assert 0.0 <= kappa <= 1.0 + 1e-6


def test_tenant_isolation_separate_topic_spaces(embedder):
    sentences = AI_SENTENCES
    embeddings = embedder.embed_passages(sentences)
    model_a = TopicModel(tenant_id="tenant-a", cfg=TopicConfig(min_cluster_size=2))
    model_b = TopicModel(tenant_id="tenant-b", cfg=TopicConfig(min_cluster_size=2))
    model_a.fit(sentences, embeddings)
    assert model_b.topics == {}
    for tid in model_a.topics:
        assert tid.startswith("tenant-a-")


def test_rollup_weighted_average_normalises():
    weights = [{"t1": 1.0}, {"t2": 1.0}]
    lengths = [10, 30]
    result = rollup_weighted_average(weights, lengths)
    assert abs(sum(result.values()) - 1.0) < 1e-9
    assert result["t2"] > result["t1"]  # longer child dominates


def test_rollup_weighted_average_empty_input():
    assert rollup_weighted_average([], []) == {}


def test_rollup_embedding_is_unit_norm():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    result = rollup_embedding([a, b], [1, 1])
    assert abs(np.linalg.norm(result) - 1.0) < 1e-6


def test_topic_coverage_counts_substantial_chunks():
    chunk_weights = [{"t1": 0.9}, {"t1": 0.1}, {"t1": 0.5}]
    cov = topic_coverage(chunk_weights, threshold=0.25)
    assert abs(cov["t1"] - 2 / 3) < 1e-9


def test_effective_num_topics_single_vs_multi():
    assert abs(effective_num_topics({"t1": 1.0}) - 1.0) < 1e-6
    multi = effective_num_topics({"t1": 0.5, "t2": 0.5})
    assert multi > 1.9  # e^ln(2) = 2


def test_effective_num_topics_empty():
    assert effective_num_topics({}) == 0.0


def test_stable_ids_persist_across_refit():
    sentences = AI_SENTENCES
    embeddings = _synthetic_separated_embeddings([len(AI_SENTENCES)])
    cfg = TopicConfig(min_cluster_size=2, stable_id_match_threshold=0.5)
    model = TopicModel(tenant_id="t3", cfg=cfg)
    model.fit(sentences, embeddings)
    first_ids = set(model.topics.keys())
    assert first_ids

    # refit on the same data; centroids should match closely enough to keep ids
    model.fit(sentences, embeddings)
    second_ids = set(model.topics.keys())
    assert first_ids & second_ids, "refitting identical data should keep at least one stable id"


@pytest.mark.parametrize("n_sentences", [0, 1, 2])
def test_fit_handles_tiny_inputs_gracefully(embedder, n_sentences):
    sentences = AI_SENTENCES[:n_sentences]
    embeddings = embedder.embed_passages(sentences)
    model = TopicModel(tenant_id="t4", cfg=TopicConfig(min_cluster_size=2))
    model.fit(sentences, embeddings)  # should not raise


def test_formula_like_sentences_are_flagged():
    from sti.topics import is_formula_like

    assert is_formula_like("∇xC=(W1)T⋅(f1)′∘…∘(WL−1)T⋅(fL−1)′∘(WL)T⋅(fL)′∘∇aLC.")
    assert not is_formula_like("The model achieves 92% accuracy on the benchmark.")


def test_label_has_no_repeated_words():
    from sti.topics import _label_from_keywords

    assert _label_from_keywords(["stars star", "star mass", "galaxy", "dark matter"]) == "stars star · galaxy · dark matter"
    assert _label_from_keywords([]) == "misc"
