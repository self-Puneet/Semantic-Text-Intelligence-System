"""Tab 2/4: sparse lexical representation and BM25 scoring.

A plain inverted index + BM25 formula (tab 4), computed per tenant since
term statistics (IDF, avgdl) must never mix across tenants.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .config import IndexConfig
from .text_utils import tokenize


def term_frequencies(text: str) -> dict[str, int]:
    tokens = [t.lower() for t in tokenize(text) if t.isalnum()]
    return dict(Counter(tokens))


@dataclass
class BM25Index:
    """Per-tenant inverted index over chunks."""

    k1: float = 1.2
    b: float = 0.75
    _doc_freqs: dict[str, dict[str, int]] = field(default_factory=dict)  # chunk_id -> term freq
    _doc_lengths: dict[str, int] = field(default_factory=dict)
    _postings: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))  # term -> chunk_ids
    _n_docs: int = 0

    def add(self, chunk_id: str, text: str) -> None:
        freqs = term_frequencies(text)
        self._doc_freqs[chunk_id] = freqs
        self._doc_lengths[chunk_id] = sum(freqs.values())
        for term in freqs:
            self._postings[term].add(chunk_id)
        self._n_docs += 1

    def remove(self, chunk_id: str) -> None:
        freqs = self._doc_freqs.pop(chunk_id, None)
        if freqs is None:
            return
        self._doc_lengths.pop(chunk_id, None)
        for term in freqs:
            self._postings[term].discard(chunk_id)
        self._n_docs -= 1

    @property
    def avg_doc_length(self) -> float:
        if not self._doc_lengths:
            return 0.0
        return sum(self._doc_lengths.values()) / len(self._doc_lengths)

    def idf(self, term: str) -> float:
        n_t = len(self._postings.get(term, ()))
        if n_t == 0:
            return 0.0
        return math.log(1 + (self._n_docs - n_t + 0.5) / (n_t + 0.5))

    def score(self, query_terms: list[str], chunk_id: str) -> float:
        freqs = self._doc_freqs.get(chunk_id)
        if freqs is None:
            return 0.0
        doc_len = self._doc_lengths[chunk_id]
        avgdl = self.avg_doc_length or 1.0
        total = 0.0
        for term in query_terms:
            f = freqs.get(term, 0)
            if f == 0:
                continue
            idf = self.idf(term)
            denom = f + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
            total += idf * (f * (self.k1 + 1)) / denom
        return total

    def search(self, query_text: str, top_k: int, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        query_terms = [t.lower() for t in tokenize(query_text) if t.isalnum()]
        candidate_ids: set[str] = set()
        for term in query_terms:
            candidate_ids |= self._postings.get(term, set())
        if allowed_ids is not None:
            candidate_ids &= allowed_ids
        scored = [(cid, self.score(query_terms, cid)) for cid in candidate_ids]
        scored = [(cid, s) for cid, s in scored if s > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    @classmethod
    def from_config(cls, cfg: IndexConfig) -> "BM25Index":
        return cls(k1=cfg.bm25_k1, b=cfg.bm25_b)
