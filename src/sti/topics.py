"""Tab 3: topic discovery, soft topic weights, roll-up, hierarchy, stable ids.

UMAP -> HDBSCAN -> c-TF-IDF labelling, run per tenant (topics are never
shared across tenants, tab 8). Soft assignment (step 6) and roll-up
(step 6b) run online for every new unit against the current centroids.
"""
from __future__ import annotations

import math
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .config import TopicConfig
from .text_utils import tokenize


@dataclass
class Topic:
    id: str
    centroid: np.ndarray
    keywords: list[str] = field(default_factory=list)
    label: str = ""
    size: int = 0
    parent_id: str | None = None


@dataclass
class TopicModel:
    """Per-tenant topic model: centroids + hierarchy + id-stability state."""

    tenant_id: str
    cfg: TopicConfig
    topics: dict[str, Topic] = field(default_factory=dict)
    hierarchy_parent: dict[str, str] = field(default_factory=dict)  # fine topic -> parent topic
    _next_numeric_id: int = 0

    def _new_id(self) -> str:
        tid = f"{self.tenant_id}-topic-{self._next_numeric_id}"
        self._next_numeric_id += 1
        return tid

    # ---- fitting -----------------------------------------------------

    def fit(self, sentence_texts: list[str], sentence_embeddings: np.ndarray) -> dict[int, list[int]]:
        """Runs UMAP -> HDBSCAN -> c-TF-IDF and sets self.topics. Returns the
        raw cluster-label -> point-index assignment for inspection/tests.
        Falls back to a tiny built-in clusterer when umap/hdbscan aren't
        importable, so the rest of the pipeline stays testable without the
        heavy optional dependencies installed."""
        n = sentence_embeddings.shape[0]
        if n == 0:
            return {}

        labels = self._cluster(sentence_embeddings)

        clusters: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            if label == -1:
                continue  # HDBSCAN outlier; gets soft weights later, no topic of its own
            clusters[label].append(idx)

        new_topics: dict[str, Topic] = {}
        old_topics = dict(self.topics)

        cluster_texts = {lbl: [sentence_texts[i] for i in idxs] for lbl, idxs in clusters.items()}
        keywords_by_cluster = _c_tf_idf_keywords(cluster_texts)

        for label, idxs in clusters.items():
            if len(idxs) < 1:
                continue
            vecs = sentence_embeddings[idxs]
            centroid = vecs.sum(axis=0)
            norm = np.linalg.norm(centroid)
            centroid = centroid / norm if norm > 0 else centroid
            keywords = keywords_by_cluster.get(label, [])
            topic = Topic(
                id=self._new_id(),
                centroid=centroid,
                keywords=keywords,
                label=", ".join(keywords[:3]),
                size=len(idxs),
            )
            new_topics[topic.id] = topic

        # Stable ids across refits (step 8): match old -> new by maximising
        # total centroid similarity (Hungarian algorithm when available,
        # greedy fallback otherwise -- equivalent for the small topic
        # counts this project deals with).
        mapping = _match_topics(old_topics, new_topics, self.cfg.stable_id_match_threshold)

        remapped = {}
        for new_id, topic in new_topics.items():
            final_id = mapping.get(new_id, new_id)
            topic.id = final_id
            remapped[final_id] = topic
        self.topics = remapped

        if self.cfg.hierarchy_levels >= 2 and len(self.topics) > 1:
            self.hierarchy_parent = _build_hierarchy(self.topics)

        return clusters

    def _cluster(self, embeddings: np.ndarray) -> list[int]:
        try:
            import umap
            import hdbscan

            n = embeddings.shape[0]
            n_neighbors = min(self.cfg.umap_n_neighbors, max(2, n - 1))
            n_components = min(self.cfg.umap_n_components, max(2, n - 2))
            if n < 5:
                return cosine_threshold_cluster(embeddings, self.cfg.min_cluster_size)
            reduced = umap.UMAP(
                n_neighbors=n_neighbors, n_components=n_components, metric="cosine", random_state=42
            ).fit_transform(embeddings)
            min_cluster_size = max(2, min(self.cfg.min_cluster_size, n // 3))
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
            labels = clusterer.fit_predict(reduced)
            return list(labels)
        except ImportError:
            return cosine_threshold_cluster(embeddings, self.cfg.min_cluster_size)

    # ---- online soft assignment (step 6) ------------------------------

    def soft_weights(self, embedding: np.ndarray) -> tuple[dict[str, float], float]:
        """Returns (weights summing to 1 over topics above theta, kappa)."""
        if not self.topics:
            return {}, 0.0
        topic_ids = list(self.topics.keys())
        sims = np.array([float(np.dot(embedding, self.topics[tid].centroid)) for tid in topic_ids])
        kappa = float(sims.max())

        m = min(self.cfg.top_m_topics, len(sims))
        top_idx = np.argsort(sims)[-m:]
        top_sims = sims[top_idx]
        tau = max(self.cfg.tau, 1e-6)
        exp = np.exp(top_sims / tau)
        softmax = exp / exp.sum()

        weights = {topic_ids[top_idx[i]]: float(softmax[i]) for i in range(len(top_idx))}
        weights = {k: v for k, v in weights.items() if v >= self.cfg.theta}
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        return weights, kappa

    def parent_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """A unit's weight for a parent topic is the sum of its children's weights."""
        parent_weights: dict[str, float] = defaultdict(float)
        for topic_id, w in weights.items():
            parent = self.hierarchy_parent.get(topic_id)
            if parent:
                parent_weights[parent] += w
        return dict(parent_weights)


def rollup_weighted_average(
    child_weights: list[dict[str, float]], child_lengths: list[int]
) -> dict[str, float]:
    """Length-weighted average + renormalisation (tab 0 shared math),
    applied sentence -> chunk -> document for topic weights."""
    total_len = sum(child_lengths) or 1
    agg: dict[str, float] = defaultdict(float)
    for weights, length in zip(child_weights, child_lengths):
        for topic_id, w in weights.items():
            agg[topic_id] += w * length / total_len
    total = sum(agg.values())
    if total > 0:
        agg = {k: v / total for k, v in agg.items()}
    return dict(agg)


def rollup_embedding(child_embeddings: list[np.ndarray], child_lengths: list[int]) -> np.ndarray:
    if not child_embeddings:
        return np.zeros(0)
    total_len = sum(child_lengths) or 1
    acc = np.zeros_like(child_embeddings[0], dtype=np.float64)
    for emb, length in zip(child_embeddings, child_lengths):
        acc += emb * (length / total_len)
    norm = np.linalg.norm(acc)
    return (acc / norm if norm > 0 else acc).astype(np.float32)


def topic_coverage(chunk_weights: list[dict[str, float]], threshold: float) -> dict[str, float]:
    """Share of a document's chunks substantially about topic k (tab 3, step 6b)."""
    n = len(chunk_weights) or 1
    counts: dict[str, int] = defaultdict(int)
    for weights in chunk_weights:
        for topic_id, w in weights.items():
            if w >= threshold:
                counts[topic_id] += 1
    return {tid: c / n for tid, c in counts.items()}


def effective_num_topics(weights: dict[str, float]) -> float:
    """N_eff = e^H(D); entropy-based measure of how multi-topic a unit is."""
    if not weights:
        return 0.0
    h = -sum(w * math.log(w) for w in weights.values() if w > 0)
    return math.exp(h)


# ---- helpers --------------------------------------------------------------

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "but", "of",
    "to", "in", "on", "for", "with", "that", "this", "it", "as", "by", "be",
    "at", "from", "i", "you", "we", "they", "he", "she", "not", "have",
    "has", "had", "do", "does", "did", "will", "would", "can", "could",
    "about", "into", "if", "so", "its", "my", "your", "our",
}


def _c_tf_idf_keywords(cluster_texts: dict[int, list[str]], top_n: int = 10) -> dict[int, list[str]]:
    """c-TF-IDF labelling (tab 3, step 4)."""
    cluster_term_freq: dict[int, Counter] = {}
    for label, texts in cluster_texts.items():
        words = []
        for t in texts:
            words.extend(w.lower() for w in tokenize(t) if w.isalpha() and w.lower() not in _STOPWORDS)
        cluster_term_freq[label] = Counter(words)

    avg_words_per_cluster = (
        sum(sum(c.values()) for c in cluster_term_freq.values()) / max(1, len(cluster_term_freq))
    )
    term_cluster_doc_freq: Counter = Counter()
    for counter in cluster_term_freq.values():
        for term in counter:
            term_cluster_doc_freq[term] += 1

    results: dict[int, list[str]] = {}
    for label, counter in cluster_term_freq.items():
        total = sum(counter.values()) or 1
        scores = {}
        for term, freq in counter.items():
            tf = freq / total
            idf = math.log(1 + avg_words_per_cluster / max(1, term_cluster_doc_freq[term]))
            scores[term] = tf * idf
        top_terms = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        results[label] = [t for t, _ in top_terms]
    return results


def cosine_threshold_cluster(
    embeddings: np.ndarray, min_cluster_size: int, threshold: float | None = None, z: float = 1.4
) -> list[int]:
    """Simple cosine-threshold agglomeration used when umap/hdbscan are not
    installed. Not a drop-in replacement for HDBSCAN's density logic, but
    gives deterministic, inspectable clusters for small test corpora.

    `threshold=None` (the default) makes the cutoff adaptive: mean + z*std
    of this call's own pairwise-similarity distribution, the same
    "relative to the data's own spread" trick the chunking module's
    semantic-boundary rule already uses, clipped to [0.4, 0.9]. A fixed
    global number doesn't generalise: 0.6 fragmented a 20-document
    real-data tenant into 167 bogus single-digit "topics" (generic short
    phrases share enough register to cross a loose fixed cutoff), but a
    fixed 0.75 then zeroed out topics entirely on tenants whose sentences
    are naturally less repetitive (short reviews, diverse abstracts) --
    both observed during integration testing against the downloaded
    datasets. Still far cruder than real HDBSCAN (see NOTES.md)."""
    n = embeddings.shape[0]
    labels = [-1] * n
    next_label = 0
    assigned = [False] * n
    sims = embeddings @ embeddings.T

    if threshold is None:
        off_diag = sims[~np.eye(n, dtype=bool)] if n > 1 else np.array([0.0])
        threshold = float(np.clip(off_diag.mean() + z * off_diag.std(), 0.4, 0.9)) if off_diag.size else 0.6

    min_group_size = max(3, min_cluster_size // 2)
    for i in range(n):
        if assigned[i]:
            continue
        group = [i]
        assigned[i] = True
        for j in range(i + 1, n):
            if not assigned[j] and sims[i, j] >= threshold:
                group.append(j)
                assigned[j] = True
        if len(group) >= min_group_size:
            for idx in group:
                labels[idx] = next_label
            next_label += 1
        else:
            for idx in group:
                assigned[idx] = False  # release back to the pool; too small to be a topic
            assigned[i] = True  # but don't re-try i itself as a future anchor
    return labels


def _match_topics(
    old_topics: dict[str, Topic], new_topics: dict[str, Topic], threshold: float
) -> dict[str, str]:
    """new_topic_id -> old_topic_id for pairs with similarity >= threshold."""
    if not old_topics or not new_topics:
        return {}
    old_ids = list(old_topics.keys())
    new_ids = list(new_topics.keys())
    sim = np.zeros((len(new_ids), len(old_ids)))
    for i, nid in enumerate(new_ids):
        for j, oid in enumerate(old_ids):
            sim[i, j] = float(np.dot(new_topics[nid].centroid, old_topics[oid].centroid))

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-sim)
        pairs = list(zip(row_ind, col_ind))
    except ImportError:
        pairs = []
        used_cols = set()
        flat = sorted(
            ((sim[i, j], i, j) for i in range(len(new_ids)) for j in range(len(old_ids))),
            reverse=True,
        )
        used_rows = set()
        for s, i, j in flat:
            if i in used_rows or j in used_cols:
                continue
            pairs.append((i, j))
            used_rows.add(i)
            used_cols.add(j)

    mapping = {}
    for i, j in pairs:
        if sim[i, j] >= threshold:
            mapping[new_ids[i]] = old_ids[j]
    return mapping


def _build_hierarchy(topics: dict[str, Topic]) -> dict[str, str]:
    """Agglomerative merge of topic centroids into parents, cut at one
    extra level (tab 3, step 7). Simple average-linkage merge."""
    ids = list(topics.keys())
    if len(ids) < 2:
        return {}
    n_parents = max(1, len(ids) // 2)
    vectors = np.array([topics[tid].centroid for tid in ids])
    try:
        from sklearn.cluster import AgglomerativeClustering

        model = AgglomerativeClustering(n_clusters=n_parents, metric="cosine", linkage="average")
        labels = model.fit_predict(vectors)
    except ImportError:
        sims = vectors @ vectors.T
        labels = list(range(len(ids)))  # no merging without sklearn
        n_parents = len(ids)

    parent_map = {}
    for tid, lbl in zip(ids, labels):
        parent_map[tid] = f"parent-{lbl}"
    return parent_map
