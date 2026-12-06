"""Tab 3: topic discovery, soft topic weights, roll-up, hierarchy, stable ids, outliers.

UMAP -> HDBSCAN -> c-TF-IDF labelling, run per tenant (topics are never shared across
tenants, tab 8). Soft assignment (step 6) and roll-up (step 6b) run online for every new
unit against the current centroids.

Changes versus the first version (each found by testing; see docs/05_core_ai_findings.md):
  * real UMAP+HDBSCAN (the cosine-threshold stand-in is kept only as a fallback);
  * batch (matrix) soft assignment instead of a per-sentence Python loop;
  * OUTLIER FLOOR: the spec says a unit whose best centroid similarity is below a floor is
    "about nothing we know" and goes to an outlier pool. Never implemented -> every
    off-topic text was confidently force-fitted to its least-bad topic. The floor is now
    learned from the data (a low percentile of in-domain sentence kappas at fit time);
  * a real parent level: leaf topics are merged into ~sqrt(K) "themes" for browsing, with
    their own labels; only leaf topics receive soft weights;
  * labels from bigram-aware c-TF-IDF with a richer stop list (unigram labels read
    "model, data, learning" -- uselessly generic).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .config import TopicConfig
from .sparse import _STOP as _SPARSE_STOP
from .text_utils import tokenize


@dataclass
class Topic:
    id: str
    centroid: np.ndarray
    keywords: list[str] = field(default_factory=list)
    label: str = ""
    size: int = 0
    parent_id: str | None = None
    level: int = 1  # 1 = leaf, 2 = parent theme


@dataclass
class TopicModel:
    """Per-tenant topic model: centroids + hierarchy + id-stability state + outlier floors."""

    tenant_id: str
    cfg: TopicConfig
    topics: dict[str, Topic] = field(default_factory=dict)  # leaf topics only
    themes: dict[str, Topic] = field(default_factory=dict)  # parent level
    hierarchy_parent: dict[str, str] = field(default_factory=dict)  # leaf -> theme
    kappa_floor: float = 0.0  # sentence-level outlier floor
    doc_kappa_floor: float = 0.0  # document-level (mean chunk kappa) outlier floor
    version: int = 0
    _next_numeric_id: int = 0
    _next_theme_id: int = 0
    _centroid_matrix: np.ndarray | None = field(default=None, repr=False)
    _topic_ids: list[str] = field(default_factory=list, repr=False)

    def _new_id(self) -> str:
        tid = f"{self.tenant_id}-topic-{self._next_numeric_id}"
        self._next_numeric_id += 1
        return tid

    def _new_theme_id(self) -> str:
        tid = f"{self.tenant_id}-theme-{self._next_theme_id}"
        self._next_theme_id += 1
        return tid

    def _rebuild_matrix(self) -> None:
        self._topic_ids = list(self.topics.keys())
        self._centroid_matrix = (
            np.vstack([self.topics[t].centroid for t in self._topic_ids]) if self._topic_ids else None
        )

    def restore(self, leaf_rows: list[Topic], theme_rows: list[Topic], version: int,
                kappa_floor: float = 0.0, doc_kappa_floor: float = 0.0) -> None:
        """Rebuild from persisted rows (startup)."""
        self.topics = {t.id: t for t in leaf_rows}
        self.themes = {t.id: t for t in theme_rows}
        self.hierarchy_parent = {t.id: t.parent_id for t in leaf_rows if t.parent_id}
        self.version = version
        self.kappa_floor, self.doc_kappa_floor = kappa_floor, doc_kappa_floor
        nums = [int(m.group(1)) for t in self.topics if (m := re.search(r"-topic-(\d+)$", t))]
        self._next_numeric_id = max(nums, default=-1) + 1
        nums = [int(m.group(1)) for t in self.themes if (m := re.search(r"-theme-(\d+)$", t))]
        self._next_theme_id = max(nums, default=-1) + 1
        self._rebuild_matrix()

    # ---- fitting -----------------------------------------------------

    def fit(self, sentence_texts: list[str], sentence_embeddings: np.ndarray, max_fit_points: int = 25000) -> dict[int, list[int]]:
        """UMAP -> HDBSCAN -> c-TF-IDF over (a subsample of) the tenant's sentences, then match to the
        previous topics (stable ids), build the theme level and learn the outlier floors. Returns the
        raw cluster-label -> point-index assignment (indices into the arrays passed in)."""
        n = sentence_embeddings.shape[0]
        if n == 0:
            return {}
        rng = np.random.default_rng(42)
        fit_idx = np.arange(n) if n <= max_fit_points else np.sort(rng.choice(n, max_fit_points, replace=False))
        keep = np.array([not is_formula_like(sentence_texts[i]) for i in fit_idx])
        if keep.sum() >= 8:
            fit_idx = fit_idx[keep]
        fit_emb = sentence_embeddings[fit_idx]
        labels = self._cluster(fit_emb)

        clusters: dict[int, list[int]] = defaultdict(list)
        for pos, label in enumerate(labels):
            if label != -1:
                clusters[label].append(int(fit_idx[pos]))  # back to indices into the full arrays

        cluster_texts = {lbl: [sentence_texts[i] for i in idxs] for lbl, idxs in clusters.items()}
        keywords_by_cluster = _c_tf_idf_keywords(cluster_texts)

        new_topics: dict[str, Topic] = {}
        old_topics = dict(self.topics)
        for label, idxs in clusters.items():
            centroid = sentence_embeddings[idxs].sum(axis=0)
            norm = np.linalg.norm(centroid)
            centroid = centroid / norm if norm > 0 else centroid
            kws = keywords_by_cluster.get(label, [])
            t = Topic(id=self._new_id(), centroid=centroid, keywords=kws, label=_label_from_keywords(kws), size=len(idxs))
            new_topics[t.id] = t

        mapping = _match_topics(old_topics, new_topics, self.cfg.stable_id_match_threshold)
        remapped = {}
        for new_id, topic in new_topics.items():
            topic.id = mapping.get(new_id, new_id)
            remapped[topic.id] = topic
        self.topics = remapped
        self._rebuild_matrix()

        self.themes, self.hierarchy_parent = {}, {}
        if self.cfg.hierarchy_levels >= 2 and len(self.topics) > 2:
            self._build_themes()

        # ---- outlier floor: a low percentile of in-domain best-similarity ("kappa") ---------
        if self._centroid_matrix is not None:
            kappas = (sentence_embeddings @ self._centroid_matrix.T).max(axis=1)
            self.kappa_floor = float(np.percentile(kappas, self.cfg.outlier_percentile))
        self.version += 1
        return clusters

    def _build_themes(self) -> None:
        ids = list(self.topics.keys())
        vectors = np.vstack([self.topics[t].centroid for t in ids])
        k = int(np.clip(round(math.sqrt(len(ids)) * 1.7), 3, 24))  # ~11 themes for 42 topics: sqrt(K)*1.2 left one 3.4k-sentence mega-theme
        k = min(k, len(ids) - 1)
        try:
            from sklearn.cluster import AgglomerativeClustering

            labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(vectors)  # centroids are unit length: ward ~ balanced
        except ImportError:  # pragma: no cover
            labels = np.arange(len(ids)) % k
        members: dict[int, list[str]] = defaultdict(list)
        for tid, lbl in zip(ids, labels):
            members[int(lbl)].append(tid)
        # theme text = member topics' keywords (cheap, robust) for c-TF-IDF labelling
        theme_docs = {lbl: [" ".join(self.topics[t].keywords) for t in tids] for lbl, tids in members.items()}
        theme_kw = _c_tf_idf_keywords(theme_docs, top_n=8, min_count=1)  # keyword lists are tiny: a term seen once is still signal
        for lbl, tids in members.items():
            c = np.mean([self.topics[t].centroid for t in tids], axis=0)
            c = c / (np.linalg.norm(c) or 1.0)
            th = Topic(id=self._new_theme_id(), centroid=c, keywords=theme_kw.get(lbl, []),
                       label=_label_from_keywords(theme_kw.get(lbl, [])), size=sum(self.topics[t].size for t in tids), level=2)
            self.themes[th.id] = th
            for t in tids:
                self.topics[t].parent_id = th.id
                self.hierarchy_parent[t] = th.id

    def _cluster(self, embeddings: np.ndarray) -> list[int]:
        n = embeddings.shape[0]
        try:
            import hdbscan
            import umap
        except ImportError:
            return cosine_threshold_cluster(embeddings, self.cfg.min_cluster_size)
        if n < 8:
            return cosine_threshold_cluster(embeddings, self.cfg.min_cluster_size)
        n_neighbors = min(self.cfg.umap_n_neighbors, max(2, n - 1))
        n_components = min(self.cfg.umap_n_components, max(2, n - 2))
        reduced = umap.UMAP(n_neighbors=n_neighbors, n_components=n_components, metric="cosine",
                            random_state=42, low_memory=n > 20000).fit_transform(embeddings)
        # cluster size scales gently with corpus size so a 25k-sentence tenant doesn't shatter into hundreds of micro-topics
        mcs = int(max(2, min(max(self.cfg.min_cluster_size, n // 250), n // 3)))
        clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=max(2, mcs // 4), metric="euclidean",
                                    cluster_selection_method="leaf")  # 'eom' produced one 2.5k-sentence mega-topic (docs/05)
        return [int(x) for x in clusterer.fit_predict(reduced)]

    # ---- online soft assignment (step 6) ------------------------------

    def soft_weights(self, embedding: np.ndarray) -> tuple[dict[str, float], float]:
        """Returns (weights summing to 1 over topics above theta, kappa)."""
        out = self.soft_weights_batch(np.asarray(embedding, dtype=np.float32).reshape(1, -1))
        return out[0]

    def soft_weights_batch(self, embeddings: np.ndarray) -> list[tuple[dict[str, float], float]]:
        """Vectorised tab-3 step 6: s = E C^T; keep the top-m similarities; temperature softmax; drop
        weights below theta; renormalise. kappa = max similarity (absolute confidence)."""
        if self._centroid_matrix is None or len(embeddings) == 0:
            return [({}, 0.0) for _ in range(len(embeddings))]
        sims = embeddings @ self._centroid_matrix.T
        m = min(self.cfg.top_m_topics, sims.shape[1])
        top_idx = np.argpartition(-sims, m - 1, axis=1)[:, :m]
        top_sims = np.take_along_axis(sims, top_idx, axis=1)
        tau = max(self.cfg.tau, 1e-6)
        z = top_sims / tau
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        sm = e / e.sum(axis=1, keepdims=True)
        kappas = sims.max(axis=1)
        out = []
        for r in range(sims.shape[0]):
            w = {self._topic_ids[top_idx[r, j]]: float(sm[r, j]) for j in range(m) if sm[r, j] >= self.cfg.theta}
            tot = sum(w.values())
            if tot > 0:
                w = {k: v / tot for k, v in w.items()}
            out.append((w, float(kappas[r])))
        return out

    def is_outlier_kappa(self, kappa: float, doc_level: bool = False) -> bool:
        floor = self.doc_kappa_floor if doc_level else self.kappa_floor
        return bool(self.topics) and kappa < floor

    def parent_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """A unit's weight for a parent theme is the sum of its children's weights."""
        parent_weights: dict[str, float] = defaultdict(float)
        for topic_id, w in weights.items():
            parent = self.hierarchy_parent.get(topic_id)
            if parent:
                parent_weights[parent] += w
        return dict(parent_weights)

    def label_of(self, topic_id: str) -> str:
        t = self.topics.get(topic_id) or self.themes.get(topic_id)
        return t.label if t else topic_id


def rollup_weighted_average(child_weights: list[dict[str, float]], child_lengths: list[int]) -> dict[str, float]:
    """Length-weighted average + renormalisation (tab 0 shared math), sentence -> chunk -> document."""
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
    if not len(child_embeddings):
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

_LABEL_STOP = set(_SPARSE_STOP) | {
    "model", "models", "data", "learning", "system", "systems", "work", "using", "high", "low", "large", "different",
    "two", "one", "also", "however", "well", "many", "may", "et", "al", "et al", "number", "first", "second", "like",
    "within", "across", "provide", "provides", "present", "demonstrate", "demonstrates", "significantly", "wikipedia",
    "can", "will", "often", "typically", "known", "called", "e.g", "i.e", "form", "type", "types", "ref", "page",
}
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


def _terms(text: str) -> list[str]:
    words = [w.lower() for w in _WORD.findall(text)]
    uni = [w for w in words if w not in _LABEL_STOP]
    bi = [f"{a} {b}" for a, b in zip(words, words[1:]) if a not in _LABEL_STOP and b not in _LABEL_STOP]
    return uni + bi


def _c_tf_idf_keywords(cluster_texts: dict[int, list[str]], top_n: int = 10, min_count: int = 2) -> dict[int, list[str]]:
    """Class-based TF-IDF over unigrams+bigrams (tab 3, step 4)."""
    tf: dict[int, Counter] = {}
    for label, texts in cluster_texts.items():
        c: Counter = Counter()
        for t in texts:
            c.update(_terms(t))
        tf[label] = c
    avg_words = sum(sum(c.values()) for c in tf.values()) / max(1, len(tf))
    freq_across: Counter = Counter()
    for c in tf.values():
        freq_across.update(c.keys())
    out: dict[int, list[str]] = {}
    for label, c in tf.items():
        total = sum(c.values()) or 1
        scores = {}
        for term, f in c.items():
            if f < min_count and len(c) > 20:
                continue
            idf = math.log(1 + avg_words / max(1, freq_across[term]))
            scores[term] = (f / total) * idf * (1.25 if " " in term else 1.0)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        picked: list[str] = []
        for term, _s in ranked:
            # skip a unigram already covered by a chosen bigram (and vice versa)
            if any(term in p.split() or p in term.split() for p in picked):
                continue
            picked.append(term)
            if len(picked) >= top_n:
                break
        out[label] = picked
    return out


def _label_from_keywords(keywords: list[str]) -> str:
    """Up to three keywords that share no word with each other ("stars star · star mass" -> "stars · ...")."""
    if not keywords:
        return "misc"
    picked: list[str] = []
    seen: set[str] = set()
    for kw in keywords:
        words = {w.rstrip("s") for w in kw.split()}
        if words & seen:
            continue
        picked.append(kw)
        seen |= words
        if len(picked) == 3:
            break
    return " · ".join(picked)


_MATH_CHARS = set("∇∑∫∂∘⋅×≤≥≈≠±→←∈∀∃√∞⊗⊕ℝ")


def is_formula_like(text: str) -> bool:
    """Display equations / LaTeX fragments / symbol soup. They embed close together (a 117-sentence
    "cos · alc · sin" topic appeared in the first fit) and carry no topical meaning."""
    t = text.strip()
    if len(t) < 8:
        return True
    nonspace = [c for c in t if not c.isspace()]
    alpha = sum(c.isalpha() for c in nonspace)
    words = re.findall(r"[A-Za-z]{3,}", t)
    if sum(c in _MATH_CHARS for c in nonspace) >= 3 or t.count("$") >= 4 or t.count("\\") >= 2:
        return True
    return alpha / max(1, len(nonspace)) < 0.6 or len(words) < 3


def cosine_threshold_cluster(
    embeddings: np.ndarray, min_cluster_size: int, threshold: float | None = None, z: float = 1.4
) -> list[int]:
    """Cosine-threshold agglomeration, used only when umap/hdbscan are not installed (or n is
    tiny). Adaptive threshold = mean + z*std of the pairwise-similarity distribution, clipped to
    [0.4, 0.9]."""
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
                assigned[idx] = False
            assigned[i] = True
    return labels


def _match_topics(old_topics: dict[str, Topic], new_topics: dict[str, Topic], threshold: float) -> dict[str, str]:
    """new_topic_id -> old_topic_id for pairs with centroid cosine >= threshold (Hungarian)."""
    if not old_topics or not new_topics:
        return {}
    old_ids, new_ids = list(old_topics), list(new_topics)
    sim = np.vstack([new_topics[n].centroid for n in new_ids]) @ np.vstack([old_topics[o].centroid for o in old_ids]).T
    from scipy.optimize import linear_sum_assignment

    row_ind, col_ind = linear_sum_assignment(-sim)
    return {new_ids[i]: old_ids[j] for i, j in zip(row_ind, col_ind) if sim[i, j] >= threshold}
