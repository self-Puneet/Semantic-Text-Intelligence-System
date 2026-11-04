"""Tab 4: dense HNSW index + sparse BM25 index, RRF fusion, reranking.

One `TenantIndex` per tenant (never shared, tab 8). Dense search prefers
`hnswlib` when available; falls back to brute-force cosine, which is exact
and fine at the small scale this project tests against -- the spec's HNSW
choice is about scaling past ~10^4 vectors, not correctness.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import IndexConfig
from .sparse import BM25Index


@dataclass
class _BruteForceDense:
    dimension: int
    ids: list[str] = field(default_factory=list)
    vectors: np.ndarray | None = None

    def add(self, chunk_id: str, vector: np.ndarray) -> None:
        self.ids.append(chunk_id)
        row = vector.reshape(1, -1)
        self.vectors = row if self.vectors is None else np.vstack([self.vectors, row])

    def remove(self, chunk_id: str) -> None:
        if chunk_id not in self.ids:
            return
        idx = self.ids.index(chunk_id)
        self.ids.pop(idx)
        self.vectors = np.delete(self.vectors, idx, axis=0) if self.vectors is not None else None

    def search(self, query: np.ndarray, top_k: int, allowed_ids: set[str] | None = None):
        if self.vectors is None or len(self.ids) == 0:
            return []
        sims = self.vectors @ query
        order = np.argsort(-sims)
        results = []
        for idx in order:
            cid = self.ids[idx]
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            results.append((cid, float(sims[idx])))
            if len(results) >= top_k:
                break
        return results


class _HNSWDense:
    """Thin wrapper around hnswlib with the same interface as `_BruteForceDense`,
    including the "widen search until it has k matches" in-search filtering
    the spec prefers over post-filtering (tab 4)."""

    def __init__(self, dimension: int, cfg: IndexConfig):
        import hnswlib

        self.dimension = dimension
        self.cfg = cfg
        self._index = hnswlib.Index(space="cosine", dim=dimension)
        self._index.init_index(max_elements=1000, ef_construction=cfg.hnsw_ef_construction, M=cfg.hnsw_m)
        self._index.set_ef(cfg.hnsw_ef_search)
        self._label_to_id: dict[int, str] = {}
        self._id_to_label: dict[str, int] = {}
        self._deleted: set[str] = set()
        self._next_label = 0

    def _ensure_capacity(self):
        if self._next_label >= self._index.get_max_elements():
            self._index.resize_index(self._index.get_max_elements() * 2)

    def add(self, chunk_id: str, vector: np.ndarray) -> None:
        self._ensure_capacity()
        label = self._next_label
        self._next_label += 1
        self._label_to_id[label] = chunk_id
        self._id_to_label[chunk_id] = label
        self._index.add_items(vector.reshape(1, -1), np.array([label]))

    def remove(self, chunk_id: str) -> None:
        label = self._id_to_label.get(chunk_id)
        if label is not None:
            self._deleted.add(chunk_id)
            try:
                self._index.mark_deleted(label)
            except RuntimeError:
                pass

    def search(self, query: np.ndarray, top_k: int, allowed_ids: set[str] | None = None):
        if self._next_label == 0:
            return []
        ef = self.cfg.hnsw_ef_search
        attempts = 0
        results: list[tuple[str, float]] = []
        while attempts < 5:
            k = min(ef, self._next_label)
            try:
                labels, distances = self._index.knn_query(query.reshape(1, -1), k=k)
            except RuntimeError:
                k = min(k, self._next_label - len(self._deleted)) or 1
                labels, distances = self._index.knn_query(query.reshape(1, -1), k=k)
            results = []
            for label, dist in zip(labels[0], distances[0]):
                cid = self._label_to_id.get(int(label))
                if cid is None or cid in self._deleted:
                    continue
                if allowed_ids is not None and cid not in allowed_ids:
                    continue
                results.append((cid, 1.0 - float(dist)))  # cosine distance -> similarity
            if len(results) >= top_k or ef >= self._next_label:
                break
            ef = min(ef * 2, self._next_label)
            attempts += 1
        return results[:top_k]


class TenantIndex:
    """Dense + lexical index pair for one tenant, plus tenant-local chunk
    metadata needed for filtering and for grouping chunks back into documents."""

    def __init__(self, tenant_id: str, dimension: int, cfg: IndexConfig | None = None):
        self.tenant_id = tenant_id
        self.cfg = cfg or IndexConfig()
        try:
            self.dense = _HNSWDense(dimension, self.cfg)
        except ImportError:
            self.dense = _BruteForceDense(dimension=dimension)
        self.lexical = BM25Index.from_config(self.cfg)
        self.chunk_topics: dict[str, dict[str, float]] = {}
        self.chunk_document: dict[str, str] = {}
        self.chunk_metadata: dict[str, dict] = {}
        self._n_inserted = 0
        self._n_deleted = 0

    def add_chunk(
        self,
        chunk_id: str,
        document_id: str,
        text: str,
        embedding: np.ndarray,
        topic_weights: dict[str, float] | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.dense.add(chunk_id, embedding)
        self.lexical.add(chunk_id, text)
        self.chunk_document[chunk_id] = document_id
        self.chunk_topics[chunk_id] = topic_weights or {}
        self.chunk_metadata[chunk_id] = metadata or {}
        self._n_inserted += 1

    def remove_chunk(self, chunk_id: str) -> None:
        self.dense.remove(chunk_id)
        self.lexical.remove(chunk_id)
        self.chunk_document.pop(chunk_id, None)
        self.chunk_topics.pop(chunk_id, None)
        self.chunk_metadata.pop(chunk_id, None)
        self._n_deleted += 1

    @property
    def needs_compaction(self) -> bool:
        return self._n_inserted > 0 and (self._n_deleted / self._n_inserted) > 0.2

    def _filter_ids(self, topic_filter: set[str] | None, metadata_filter: dict | None) -> set[str] | None:
        if topic_filter is None and metadata_filter is None:
            return None
        allowed = set(self.chunk_document.keys())
        if topic_filter:
            allowed &= {
                cid for cid, weights in self.chunk_topics.items() if topic_filter & set(weights.keys())
            }
        if metadata_filter:
            def matches(cid):
                meta = self.chunk_metadata.get(cid, {})
                return all(meta.get(k) == v for k, v in metadata_filter.items())

            allowed &= {cid for cid in allowed if matches(cid)}
        return allowed

    def search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        topic_filter: set[str] | None = None,
        metadata_filter: dict | None = None,
    ) -> dict[str, list[tuple[str, float]]]:
        allowed = self._filter_ids(topic_filter, metadata_filter)
        dense_hits = self.dense.search(query_embedding, self.cfg.dense_top_k, allowed)
        lexical_hits = self.lexical.search(query_text, self.cfg.lexical_top_k, allowed)
        return {"dense": dense_hits, "lexical": lexical_hits}


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """RRF over any number of ranked lists (tab 4 math)."""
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
