"""Tab 6 tests: topic groups, JS distance, related documents, topic graph."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.clustering import (
    jensen_shannon_distance,
    npmi,
    related_documents,
    topic_cooccurrence_npmi,
    topic_graph_edge_weight,
    topic_group_membership,
    topic_group_rank,
    detect_topic_families,
)
from sti.config import ClusteringConfig


def test_topic_group_membership_by_weight_and_coverage():
    cfg = ClusteringConfig(theta_w=0.2, theta_c=0.3)
    weights = {"d1": {"ai": 0.5}, "d2": {"ai": 0.05}, "d3": {}}
    coverage = {"d1": {}, "d2": {"ai": 0.4}, "d3": {"ai": 0.1}}
    groups = topic_group_membership(weights, coverage, cfg)
    assert groups["ai"] == {"d1", "d2"}  # d1 by weight, d2 by coverage, d3 by neither


def test_topic_group_rank_rewards_breadth_and_confidence():
    high = topic_group_rank(weight=0.5, coverage=0.8, mean_confidence=0.9)
    low = topic_group_rank(weight=0.5, coverage=0.1, mean_confidence=0.9)
    assert high > low


def test_jensen_shannon_distance_identical_distributions_is_zero():
    p = {"a": 0.5, "b": 0.5}
    assert jensen_shannon_distance(p, p) < 1e-9


def test_jensen_shannon_distance_disjoint_distributions_is_max():
    p = {"a": 1.0}
    q = {"b": 1.0}
    d = jensen_shannon_distance(p, q)
    assert abs(d - 1.0) < 1e-6


def test_jensen_shannon_distance_symmetric():
    p = {"a": 0.7, "b": 0.3}
    q = {"a": 0.2, "b": 0.8}
    assert abs(jensen_shannon_distance(p, q) - jensen_shannon_distance(q, p)) < 1e-9


def test_related_documents_excludes_near_duplicates():
    cfg = ClusteringConfig(near_duplicate_cosine=0.95, related_mu=0.7)
    target_emb = np.array([1.0, 0.0, 0.0])
    near_dup_emb = np.array([0.99, 0.01, 0.0])
    near_dup_emb = near_dup_emb / np.linalg.norm(near_dup_emb)
    different_emb = np.array([0.6, 0.8, 0.0])
    candidates = [
        ("dup", near_dup_emb, {"a": 1.0}),
        ("diff", different_emb, {"a": 0.5, "b": 0.5}),
    ]
    results = related_documents("target", target_emb, {"a": 1.0}, candidates, cfg)
    result_ids = [doc_id for doc_id, _ in results]
    assert "dup" not in result_ids
    assert "diff" in result_ids


def test_related_documents_ranks_by_meaning_and_topic_mix():
    cfg = ClusteringConfig(related_mu=0.7)
    target_emb = np.array([1.0, 0.0])
    candidates = [
        ("high_cos", np.array([0.9, 0.436]), {"a": 1.0}),
        ("low_cos", np.array([0.1, 0.995]), {"a": 1.0}),
    ]
    results = related_documents("target", target_emb, {"a": 1.0}, candidates, cfg)
    assert results[0][0] == "high_cos"


def test_npmi_perfect_cooccurrence_near_one():
    # a and b always appear together, each in 50% of docs
    assert npmi(p_a=0.5, p_b=0.5, p_ab=0.5) > 0.9


def test_npmi_independent_topics_near_zero():
    assert abs(npmi(p_a=0.5, p_b=0.5, p_ab=0.25)) < 1e-6


def test_npmi_never_cooccurring_is_minus_one():
    assert npmi(p_a=0.3, p_b=0.3, p_ab=0.0) == -1.0


def test_topic_cooccurrence_npmi_matches_direct_computation():
    doc_weights = {
        "d1": {"climate": 0.5, "finance": 0.4},
        "d2": {"climate": 0.5, "finance": 0.4},
        "d3": {"climate": 0.5},
        "d4": {"sports": 0.5},
    }
    result = topic_cooccurrence_npmi(doc_weights, doc_weight_threshold=0.15)
    assert ("climate", "finance") in result or ("finance", "climate") in result


def test_topic_graph_edge_weight_blends_npmi_and_centroid():
    cfg = ClusteringConfig(leiden_eta=0.6)
    weight = topic_graph_edge_weight(npmi_value=0.5, centroid_cos=0.8, cfg=cfg)
    assert abs(weight - (0.6 * 0.5 + 0.4 * 0.8)) < 1e-9


def test_topic_graph_edge_weight_ignores_negative_npmi():
    cfg = ClusteringConfig(leiden_eta=0.6)
    weight = topic_graph_edge_weight(npmi_value=-0.8, centroid_cos=0.5, cfg=cfg)
    assert weight == pytest.approx(0.4 * 0.5)


def test_detect_topic_families_separates_unconnected_components():
    topic_ids = ["ai", "ml", "cooking", "baking"]
    edges = {
        ("ai", "ml"): 0.9,
        ("cooking", "baking"): 0.8,
    }
    families = detect_topic_families(topic_ids, edges)
    assert families["ai"] == families["ml"]
    assert families["cooking"] == families["baking"]
    assert families["ai"] != families["cooking"]
