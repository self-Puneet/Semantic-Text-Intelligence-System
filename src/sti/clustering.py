"""Tab 6: topic groups, similarity clustering, topic relationship graph,
related-documents. All derived from the same topic weights and embeddings
used elsewhere, so every view stays consistent with the others.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .config import ClusteringConfig


def topic_group_membership(
    doc_weights: dict[str, dict[str, float]],
    doc_coverage: dict[str, dict[str, float]],
    cfg: ClusteringConfig,
) -> dict[str, set[str]]:
    """topic_id -> set of document_ids substantially about it (tab 6 math)."""
    groups: dict[str, set[str]] = defaultdict(set)
    for doc_id, weights in doc_weights.items():
        coverage = doc_coverage.get(doc_id, {})
        topics = set(weights) | set(coverage)
        for topic_id in topics:
            w = weights.get(topic_id, 0.0)
            c = coverage.get(topic_id, 0.0)
            if w >= cfg.theta_w or c >= cfg.theta_c:
                groups[topic_id].add(doc_id)
    return dict(groups)


def topic_group_rank(
    weight: float, coverage: float, mean_confidence: float
) -> float:
    """r_k(D) = w_k(D) * (0.5 + 0.5*cov_k(D)) * kappa_bar_k(D)."""
    return weight * (0.5 + 0.5 * coverage) * mean_confidence


def jensen_shannon_distance(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    if not keys:
        return 0.0
    p_vec = np.array([p.get(k, 0.0) for k in keys])
    q_vec = np.array([q.get(k, 0.0) for k in keys])
    m = 0.5 * (p_vec + q_vec)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.where(b[mask] > 0, b[mask], 1e-12))))

    js = 0.5 * kl(p_vec, m) + 0.5 * kl(q_vec, m)
    return math.sqrt(max(0.0, js))


def related_documents(
    target_doc_id: str,
    target_embedding: np.ndarray,
    target_weights: dict[str, float],
    candidates: list[tuple[str, np.ndarray, dict[str, float]]],
    cfg: ClusteringConfig,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """rel(D, D') = mu*cos + (1-mu)*(1 - JS distance); near-duplicates removed."""
    results = []
    for doc_id, emb, weights in candidates:
        if doc_id == target_doc_id:
            continue
        cos = float(np.dot(target_embedding, emb))
        if cos >= cfg.near_duplicate_cosine:
            continue  # near-duplicate, not "related"
        js_dist = jensen_shannon_distance(target_weights, weights)
        rel = cfg.related_mu * cos + (1 - cfg.related_mu) * (1 - js_dist)
        results.append((doc_id, rel))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def npmi(
    p_a: float, p_b: float, p_ab: float
) -> float:
    if p_ab <= 0 or p_a <= 0 or p_b <= 0:
        return -1.0
    pmi = math.log(p_ab / (p_a * p_b))
    denom = -math.log(p_ab)
    if denom == 0:
        return 0.0
    return pmi / denom


def topic_cooccurrence_npmi(
    doc_weights: dict[str, dict[str, float]], doc_weight_threshold: float = 0.15
) -> dict[tuple[str, str], float]:
    n = len(doc_weights) or 1
    topic_docs: dict[str, set[str]] = defaultdict(set)
    for doc_id, weights in doc_weights.items():
        for topic_id, w in weights.items():
            if w >= doc_weight_threshold:
                topic_docs[topic_id].add(doc_id)

    topics = list(topic_docs.keys())
    result = {}
    for i, a in enumerate(topics):
        for b in topics[i + 1 :]:
            p_a = len(topic_docs[a]) / n
            p_b = len(topic_docs[b]) / n
            p_ab = len(topic_docs[a] & topic_docs[b]) / n
            result[(a, b)] = npmi(p_a, p_b, p_ab)
    return result


def topic_graph_edge_weight(
    npmi_value: float, centroid_cos: float, cfg: ClusteringConfig
) -> float:
    return cfg.leiden_eta * max(0.0, npmi_value) + (1 - cfg.leiden_eta) * max(0.0, centroid_cos)


def detect_topic_families(
    topic_ids: list[str], edge_weights: dict[tuple[str, str], float]
) -> dict[str, int]:
    """Community detection on the topic graph. Uses networkx's greedy
    modularity communities as a practical substitute for Leiden (true
    Leiden needs `leidenalg` + `python-igraph`, which add a native-build
    dependency this project avoids); both maximise modularity, so results
    are comparable for the purpose of grouping related topics."""
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(topic_ids)
    for (a, b), w in edge_weights.items():
        if w > 0:
            g.add_edge(a, b, weight=w)

    communities = nx.algorithms.community.greedy_modularity_communities(g, weight="weight")
    family_of: dict[str, int] = {}
    for idx, community in enumerate(communities):
        for topic_id in community:
            family_of[topic_id] = idx
    return family_of


def dynamic_result_clusters(
    embeddings: np.ndarray, ids: list[str], k_range: range = range(3, 8)
) -> dict[str, int]:
    """Groups a result list into 3-7 clusters on the fly, picking k by
    silhouette score (tab 6)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = embeddings.shape[0]
    if n < 4:
        return {ids[i]: 0 for i in range(n)}

    best_k, best_score, best_labels = None, -1.0, None
    for k in k_range:
        if k >= n:
            break
        model = KMeans(n_clusters=k, random_state=42, n_init=5)
        labels = model.fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(embeddings, labels)
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels

    if best_labels is None:
        return {ids[i]: 0 for i in range(n)}
    return {ids[i]: int(lbl) for i, lbl in enumerate(best_labels)}


def similarity_cluster_documents(embeddings: np.ndarray, ids: list[str], min_cluster_size: int = 3):
    """Document-level HDBSCAN on embeddings (by-meaning view, tab 6)."""
    try:
        import hdbscan

        clusterer = hdbscan.HDBSCAN(min_cluster_size=max(2, min_cluster_size), metric="euclidean")
        labels = clusterer.fit_predict(embeddings)
    except ImportError:
        from .topics import cosine_threshold_cluster

        labels = cosine_threshold_cluster(embeddings, min_cluster_size)
    return {ids[i]: int(lbl) for i, lbl in enumerate(labels)}
