"""Tab 7 tests: score vector normalisation, blending, MMR diversification,
topic quota."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.config import DEFAULT_BLEND_PROFILES, ScoringConfig
from sti.scoring import (
    ScoreVector,
    apply_topic_quota,
    bayesian_smoothed_rate,
    blend_and_rank,
    build_score_vectors,
    freshness_score,
    min_max_normalize,
    mmr_diversify,
    topic_cover,
    topic_match,
)


def test_min_max_normalize_basic():
    result = min_max_normalize({"a": 0.0, "b": 5.0, "c": 10.0})
    assert result["a"] == 0.0
    assert result["c"] == 1.0
    assert abs(result["b"] - 0.5) < 1e-9


def test_min_max_normalize_constant_values():
    result = min_max_normalize({"a": 3.0, "b": 3.0})
    assert result == {"a": 0.0, "b": 0.0}


def test_min_max_normalize_empty():
    assert min_max_normalize({}) == {}


def test_bayesian_smoothing_pulls_small_counts_toward_average():
    small_sample_perfect = bayesian_smoothed_rate(likes=2, views=2, tenant_avg_rate=0.3, pseudo_count=20)
    large_sample_decent = bayesian_smoothed_rate(likes=300, views=1000, tenant_avg_rate=0.3, pseudo_count=20)
    assert small_sample_perfect < 1.0  # not inflated to 100% off two views
    assert abs(small_sample_perfect - 0.36) < 0.02
    assert abs(large_sample_decent - 0.30) < 0.02


def test_topic_match_rewards_shared_topics():
    query = {"ai": 0.6, "health": 0.4}
    focused = {"ai": 1.0}
    mixed = {"ai": 0.5, "health": 0.5}
    assert abs(topic_match(query, mixed) - 0.5) < 1e-9
    assert abs(topic_match(query, focused) - 0.6) < 1e-9


def test_topic_cover_rewards_covering_the_whole_mix():
    query = {"ai": 0.6, "health": 0.4}
    mixed = {"ai": 0.5, "health": 0.5}
    focused = {"ai": 1.0}
    assert topic_cover(query, mixed, threshold=0.2) == pytest.approx(1.0)
    assert topic_cover(query, focused, threshold=0.2) == pytest.approx(0.6)


def test_freshness_score_half_life():
    half_life = 7 * 86400.0
    assert abs(freshness_score(0, half_life) - 1.0) < 1e-9
    assert abs(freshness_score(half_life, half_life) - 0.5) < 1e-9


def test_build_score_vectors_normalizes_within_candidate_set():
    candidates = [
        {"chunk_id": "c1", "document_id": "d1", "semantic": 0.9, "lexical": 5.0, "topic_weights": {"ai": 1.0}},
        {"chunk_id": "c2", "document_id": "d2", "semantic": 0.1, "lexical": 0.0, "topic_weights": {}},
    ]
    vectors = build_score_vectors(candidates, query_weights={"ai": 1.0}, cfg=ScoringConfig(), normalization="minmax")
    by_id = {v.chunk_id: v for v in vectors}
    assert by_id["c1"].scores["semantic"] == pytest.approx(1.0)
    assert by_id["c2"].scores["semantic"] == pytest.approx(0.0)
    assert by_id["c1"].scores["topic_match"] == pytest.approx(1.0)


def test_abs_normalization_keeps_weak_candidate_sets_weak():
    """Min-max stretches a uniformly weak candidate set to [0,1]; 'abs' must not."""
    cands = [{"chunk_id": f"c{i}", "document_id": f"d{i}", "semantic": s, "lexical": 0.0, "topic_weights": {}}
             for i, s in enumerate([0.21, 0.18, 0.15])]
    by_id = {v.chunk_id: v for v in build_score_vectors(cands, {}, ScoringConfig(), normalization="abs")}
    assert by_id["c0"].scores["semantic"] == pytest.approx(0.21)
    assert by_id["c2"].scores["semantic"] == pytest.approx(0.15)


def test_doc_topic_quota_caps_dominant_topic():
    from sti.scoring import apply_doc_topic_quota

    ranked = [(f"d{i}", 1.0 - i * 0.01) for i in range(12)]
    topic = {f"d{i}": ("A" if i < 8 else "B") for i in range(12)}
    out = apply_doc_topic_quota(ranked, topic, 0.4, 10)
    assert len(out) == 10
    assert sum(1 for d, _ in out[:6] if topic[d] == "A") <= 4


def test_blend_and_rank_respects_profile_weights():
    v1 = ScoreVector("c1", "d1", {"semantic": 1.0, "lexical": 0.0})
    v2 = ScoreVector("c2", "d2", {"semantic": 0.0, "lexical": 1.0})
    profile = {"semantic": 0.9, "lexical": 0.1}
    ranked = blend_and_rank([v1, v2], profile)
    assert ranked[0][0].chunk_id == "c1"


def test_blend_uses_default_search_profile_shape():
    profile = DEFAULT_BLEND_PROFILES["search"]
    assert abs(sum(profile.values()) - 1.0) < 1e-9


def test_mmr_diversify_avoids_near_duplicate_top_results():
    v1 = ScoreVector("c1", "d1", {})
    v2 = ScoreVector("c2", "d2", {})  # near-duplicate of c1
    v3 = ScoreVector("c3", "d3", {})  # distinct topic
    scored = [(v1, 1.0), (v2, 0.95), (v3, 0.5)]
    embeddings = {
        "c1": np.array([1.0, 0.0]),
        "c2": np.array([0.99, 0.14]),  # nearly identical direction to c1
        "c3": np.array([0.0, 1.0]),
    }
    diversified = mmr_diversify(scored, embeddings, lam=0.7, top_k=2)
    ids = [sv.chunk_id for sv, _ in diversified]
    assert ids[0] == "c1"
    assert "c3" in ids  # diverse pick beats the near-duplicate for 2nd slot


def test_mmr_diversify_lambda_zero_is_pure_relevance():
    v1 = ScoreVector("c1", "d1", {})
    v2 = ScoreVector("c2", "d2", {})
    scored = [(v1, 0.9), (v2, 0.8)]
    embeddings = {"c1": np.array([1.0, 0.0]), "c2": np.array([1.0, 0.0])}
    diversified = mmr_diversify(scored, embeddings, lam=0.0, top_k=2)
    assert [sv.chunk_id for sv, _ in diversified] == ["c1", "c2"]


def test_topic_quota_caps_single_topic_share():
    # 10 topic-a candidates rank highest, but enough other-topic alternatives
    # exist further down to fill the remaining slots without breaking quota.
    item_topic = {f"a{i}": "topic-a" for i in range(10)}
    item_topic.update({f"b{i}": "topic-b" for i in range(5)})
    item_topic.update({f"c{i}": "topic-c" for i in range(5)})
    ranked = [(ScoreVector(cid, f"d-{cid}", {}), 1.0) for cid in item_topic]  # a's rank first by insertion order
    result = apply_topic_quota(ranked, item_topic, max_share=0.4, top_n=10)
    topic_a_count = sum(1 for sv, _ in result if item_topic.get(sv.chunk_id) == "topic-a")
    assert topic_a_count <= 4
    assert len(result) == 10


def test_topic_quota_fills_remaining_slots_even_if_quota_would_underfill():
    ranked = [(ScoreVector(f"c{i}", f"d{i}", {}), 1.0 - i * 0.01) for i in range(5)]
    item_topic = {f"c{i}": "topic-a" for i in range(5)}  # only one topic available
    result = apply_topic_quota(ranked, item_topic, max_share=0.4, top_n=5)
    assert len(result) == 5  # better to fill than to leave slots empty
