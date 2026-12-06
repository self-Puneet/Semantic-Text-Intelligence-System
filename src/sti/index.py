"""Tab 4: dense index + sparse BM25 index, RRF fusion, document grouping.

One `TenantIndex` per tenant (never shared, tab 8). Three dense backends behind one
interface (`STI_DENSE_BACKEND` / IndexConfig.dense_backend):

  hnsw      hnswlib graph in RAM (default). Filters are applied INSIDE the graph
            traversal (hnswlib `filter=` callback), not after it. When a filter is so
            selective that graph traversal could dead-end, the search falls back to an
            exact scan of just the allowed rows ("adaptive probing" from the PoC).
  brute     exact cosine over a contiguous float32 matrix (ground truth + small tenants).
  pgvector  the HNSW index inside PostgreSQL (`chunks.embedding`); used for the in-DB
            benchmarks and as a zero-RAM deployment option.

Fixes versus the first version (docs/05_core_ai_findings.md): O(N^2) `np.vstack` on every
insert -> amortised doubling; O(N) `list.index` removal -> swap-remove; per-query O(N)
scan of every chunk's topics to build a filter -> inverted topic/metadata postings.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .config import IndexConfig
from .sparse import BM25Index


class ExactDense:
    """Contiguous matrix + id table. Amortised O(1) add, O(1) swap-remove."""

    def __init__(self, dimension: int, capacity: int = 1024):
        self.dimension = dimension
        self._m = np.zeros((capacity, dimension), dtype=np.float32)
        self.ids: list[str] = []
        self.row_of: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def matrix(self) -> np.ndarray:
        return self._m[: len(self.ids)]

    def add(self, chunk_id: str, vector: np.ndarray) -> None:
        if chunk_id in self.row_of:
            self.remove(chunk_id)
        n = len(self.ids)
        if n >= self._m.shape[0]:
            grown = np.zeros((self._m.shape[0] * 2, self.dimension), dtype=np.float32)
            grown[:n] = self._m[:n]
            self._m = grown
        self._m[n] = vector
        self.ids.append(chunk_id)
        self.row_of[chunk_id] = n

    def remove(self, chunk_id: str) -> None:
        row = self.row_of.pop(chunk_id, None)
        if row is None:
            return
        last = len(self.ids) - 1
        if row != last:
            self._m[row] = self._m[last]
            moved = self.ids[last]
            self.ids[row] = moved
            self.row_of[moved] = row
        self.ids.pop()

    def vector(self, chunk_id: str) -> np.ndarray | None:
        row = self.row_of.get(chunk_id)
        return None if row is None else self._m[row]

    def search(self, query: np.ndarray, top_k: int, allowed_ids: set[str] | None = None):
        n = len(self.ids)
        if n == 0:
            return []
        if allowed_ids is None:
            sims = self._m[:n] @ query
            rows = np.arange(n)
        else:
            rows = np.fromiter((self.row_of[c] for c in allowed_ids if c in self.row_of), dtype=np.int64)
            if rows.size == 0:
                return []
            sims = self._m[rows] @ query
        k = min(top_k, sims.shape[0])
        part = np.argpartition(-sims, k - 1)[:k]
        order = part[np.argsort(-sims[part])]
        return [(self.ids[int(rows[i])], float(sims[i])) for i in order]


class HNSWDense:
    """hnswlib graph + an ExactDense mirror (used for exact fallback + MMR/related)."""

    def __init__(self, dimension: int, cfg: IndexConfig):
        import hnswlib

        self.dimension = dimension
        self.cfg = cfg
        self._hnswlib = hnswlib
        self.exact = ExactDense(dimension)
        self._new_graph(1024)
        self._label_of: dict[str, int] = {}
        self._id_of: dict[int, str] = {}
        self._next = 0
        self._deleted = 0

    def _new_graph(self, capacity: int) -> None:
        self._g = self._hnswlib.Index(space="cosine", dim=self.dimension)
        self._g.init_index(max_elements=capacity, ef_construction=self.cfg.hnsw_ef_construction, M=self.cfg.hnsw_m)
        self._g.set_ef(self.cfg.hnsw_ef_search)

    def __len__(self) -> int:
        return len(self.exact)

    def add(self, chunk_id: str, vector: np.ndarray) -> None:
        if chunk_id in self._label_of:
            self.remove(chunk_id)
        if self._next >= self._g.get_max_elements():
            self._g.resize_index(self._g.get_max_elements() * 2)
        label = self._next
        self._next += 1
        self._label_of[chunk_id] = label
        self._id_of[label] = chunk_id
        self._g.add_items(vector.reshape(1, -1), np.array([label]))
        self.exact.add(chunk_id, vector)

    def add_batch(self, ids: list[str], vectors: np.ndarray) -> None:
        if not ids:
            return
        need = self._next + len(ids)
        if need > self._g.get_max_elements():
            self._g.resize_index(max(need, self._g.get_max_elements() * 2))
        labels = np.arange(self._next, self._next + len(ids))
        for cid, lab in zip(ids, labels):
            self._label_of[cid] = int(lab)
            self._id_of[int(lab)] = cid
        self._next += len(ids)
        self._g.add_items(vectors, labels)
        for cid, v in zip(ids, vectors):
            self.exact.add(cid, v)

    def remove(self, chunk_id: str) -> None:
        label = self._label_of.pop(chunk_id, None)
        if label is None:
            return
        self._id_of.pop(label, None)
        try:
            self._g.mark_deleted(label)
        except RuntimeError:
            pass
        self.exact.remove(chunk_id)
        self._deleted += 1

    def vector(self, chunk_id: str):
        return self.exact.vector(chunk_id)

    @property
    def needs_compaction(self) -> bool:
        return self._next > 0 and self._deleted / self._next > 0.2

    def compact(self) -> None:
        """Rebuild the graph without tombstones (tab 4: rebuild when deletes > 20%)."""
        ids = list(self.exact.ids)
        vecs = self.exact.matrix.copy()
        self._new_graph(max(1024, len(ids) * 2))
        self._label_of, self._id_of, self._next, self._deleted = {}, {}, 0, 0
        for i, cid in enumerate(ids):
            self._label_of[cid] = i
            self._id_of[i] = cid
        self._next = len(ids)
        if ids:
            self._g.add_items(vecs, np.arange(len(ids)))

    def search(self, query: np.ndarray, top_k: int, allowed_ids: set[str] | None = None):
        n = len(self.exact)
        if n == 0:
            return []
        # very selective filter or tiny index: exact scan of just the allowed rows is both
        # faster and perfectly recalled; graph traversal under a filter can dead-end.
        if n <= 2000 or (allowed_ids is not None and len(allowed_ids) <= max(1500, 0.05 * n)):
            return self.exact.search(query, top_k, allowed_ids)
        self._g.set_ef(max(self.cfg.hnsw_ef_search, top_k))
        k = min(top_k, n - self._deleted if self._deleted < n else 1)
        flt = None
        if allowed_ids is not None:
            id_of = self._id_of
            flt = lambda label: id_of.get(label) in allowed_ids  # noqa: E731
        try:
            labels, dists = self._g.knn_query(query.reshape(1, -1), k=k, filter=flt)
        except RuntimeError:
            return self.exact.search(query, top_k, allowed_ids)
        out = [(self._id_of[int(l)], 1.0 - float(d)) for l, d in zip(labels[0], dists[0]) if int(l) in self._id_of]
        if len(out) < min(top_k, len(allowed_ids) if allowed_ids is not None else top_k):
            return self.exact.search(query, top_k, allowed_ids)
        return out


class PgVectorDense:
    """Dense search executed inside PostgreSQL with the pgvector HNSW index."""

    def __init__(self, store, tenant_id: str, dimension: int, cfg: IndexConfig):
        self.store, self.tenant_id, self.cfg = store, tenant_id, cfg
        self.exact = ExactDense(dimension)  # RAM mirror only for MMR / related lookups

    def __len__(self) -> int:
        return len(self.exact)

    def add(self, chunk_id: str, vector: np.ndarray) -> None:
        self.exact.add(chunk_id, vector)  # the row itself is written by the ingest transaction

    def add_batch(self, ids, vectors) -> None:
        for cid, v in zip(ids, vectors):
            self.exact.add(cid, v)

    def remove(self, chunk_id: str) -> None:
        self.exact.remove(chunk_id)

    def vector(self, chunk_id: str):
        return self.exact.vector(chunk_id)

    needs_compaction = False

    def search(self, query, top_k, allowed_ids=None):
        return self.store.dense_search(self.tenant_id, query, top_k, allowed_ids, ef_search=self.cfg.hnsw_ef_search)


def make_dense(dimension: int, cfg: IndexConfig, store=None, tenant_id: str = ""):
    backend = cfg.dense_backend
    if backend == "pgvector" and store is not None:
        return PgVectorDense(store, tenant_id, dimension, cfg)
    if backend == "brute":
        return ExactDense(dimension)
    try:
        return HNSWDense(dimension, cfg)
    except ImportError:
        return ExactDense(dimension)


class TenantIndex:
    """Dense + lexical index pair for one tenant, plus tenant-local chunk metadata for
    filtering (inverted topic / metadata postings) and for grouping chunks into documents."""

    TOPIC_POSTING_MIN_WEIGHT = 0.05

    def __init__(self, tenant_id: str, dimension: int, cfg: IndexConfig | None = None, store=None):
        self.tenant_id = tenant_id
        self.cfg = cfg or IndexConfig()
        self.dense = make_dense(dimension, self.cfg, store, tenant_id)
        self.lexical = BM25Index.from_config(self.cfg)
        self.chunk_topics: dict[str, dict[str, float]] = {}
        self.chunk_document: dict[str, str] = {}
        self.chunk_metadata: dict[str, dict] = {}
        self._topic_postings: dict[str, set[str]] = defaultdict(set)
        self._meta_postings: dict[tuple, set[str]] = defaultdict(set)
        self._n_inserted = 0
        self._n_deleted = 0

    # -- postings maintenance -------------------------------------------
    def _post_topics(self, chunk_id: str, weights: dict[str, float]) -> None:
        for t, w in weights.items():
            if w >= self.TOPIC_POSTING_MIN_WEIGHT:
                self._topic_postings[t].add(chunk_id)

    def _unpost_topics(self, chunk_id: str) -> None:
        for t in self.chunk_topics.get(chunk_id, {}):
            s = self._topic_postings.get(t)
            if s:
                s.discard(chunk_id)

    def set_topics(self, chunk_id: str, weights: dict[str, float]) -> None:
        self._unpost_topics(chunk_id)
        self.chunk_topics[chunk_id] = weights
        self._post_topics(chunk_id, weights)

    def reset_topic_postings(self) -> None:
        self._topic_postings = defaultdict(set)
        for cid, w in self.chunk_topics.items():
            self._post_topics(cid, w)

    def add_chunk(self, chunk_id, document_id, text, embedding, topic_weights=None, metadata=None, defer_dense=False):
        if not defer_dense:
            self.dense.add(chunk_id, embedding)
        self.lexical.add(chunk_id, text)
        self.chunk_document[chunk_id] = document_id
        self.chunk_topics[chunk_id] = topic_weights or {}
        self._post_topics(chunk_id, self.chunk_topics[chunk_id])
        meta = metadata or {}
        self.chunk_metadata[chunk_id] = meta
        for k, v in meta.items():
            if isinstance(v, (str, int, bool)):
                self._meta_postings[(k, v)].add(chunk_id)
        self._n_inserted += 1

    def remove_chunk(self, chunk_id: str) -> None:
        self.dense.remove(chunk_id)
        self.lexical.remove(chunk_id)
        self._unpost_topics(chunk_id)
        for k, v in self.chunk_metadata.get(chunk_id, {}).items():
            if isinstance(v, (str, int, bool)):
                s = self._meta_postings.get((k, v))
                if s:
                    s.discard(chunk_id)
        self.chunk_document.pop(chunk_id, None)
        self.chunk_topics.pop(chunk_id, None)
        self.chunk_metadata.pop(chunk_id, None)
        self._n_deleted += 1
        if getattr(self.dense, "needs_compaction", False):
            self.dense.compact()
            self._n_deleted = 0
            self._n_inserted = len(self.chunk_document)

    @property
    def needs_compaction(self) -> bool:
        return self._n_inserted > 0 and (self._n_deleted / self._n_inserted) > 0.2

    def allowed_ids(self, topic_filter: set[str] | None, metadata_filter: dict | None) -> set[str] | None:
        if not topic_filter and not metadata_filter:
            return None
        allowed: set[str] | None = None
        if topic_filter:
            union: set[str] = set()
            for t in topic_filter:
                union |= self._topic_postings.get(t, set())
            allowed = union
        for k, v in (metadata_filter or {}).items():
            vals = v if isinstance(v, (list, tuple, set)) else [v]
            ids: set[str] = set()
            for one in vals:
                ids |= self._meta_postings.get((k, one), set())
            allowed = ids if allowed is None else allowed & ids
        return allowed if allowed is not None else None

    def search(self, query_text, query_embedding, topic_filter=None, metadata_filter=None):
        allowed = self.allowed_ids(topic_filter, metadata_filter)
        if allowed is not None and not allowed:
            return {"dense": [], "lexical": []}
        dense_hits = self.dense.search(query_embedding, self.cfg.dense_top_k, allowed)
        lexical_hits = self.lexical.search(query_text, self.cfg.lexical_top_k, allowed)
        return {"dense": dense_hits, "lexical": lexical_hits}


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """RRF over any number of ranked lists (tab 4 math): score(d) = sum_r w_r / (k + rank_r(d))."""
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, (cid, _score) in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def group_chunks_to_documents(
    ranked_chunks: list[tuple[str, float]], chunk_document: dict[str, str], beta: float = 0.1
) -> list[tuple[str, float, str]]:
    """S(D) = s(c_1) + beta * s(c_2); returns (document_id, score, best_chunk_id)."""
    best_by_doc: dict[str, list[tuple[str, float]]] = {}
    for cid, score in ranked_chunks:
        doc_id = chunk_document.get(cid)
        if doc_id is None:
            continue
        best_by_doc.setdefault(doc_id, []).append((cid, score))

    results = []
    for doc_id, chunks in best_by_doc.items():
        chunks.sort(key=lambda x: x[1], reverse=True)
        top_score = chunks[0][1]
        bonus = beta * chunks[1][1] if len(chunks) > 1 else 0.0
        results.append((doc_id, top_score + bonus, chunks[0][0]))
    results.sort(key=lambda x: x[1], reverse=True)
    return results
