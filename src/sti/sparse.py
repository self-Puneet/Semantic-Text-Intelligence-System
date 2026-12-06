"""Tab 2/4: sparse lexical representation and BM25 scoring.

A per-tenant inverted index (term statistics must never mix across tenants).
Improvements over the first version, each found by testing (docs/05_core_ai_findings.md):
  * one analyzer (lowercase -> alphanumerics -> stopword removal -> Porter2 stem)
    shared by indexing AND querying -- the old query path used `str.split()`,
    which left punctuation attached ("learning," never matched "learning");
  * running length total (average length was recomputed in O(N) per scored chunk);
  * term-at-a-time scoring over posting lists instead of per-candidate dict lookups.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

from .config import IndexConfig

_STOP = frozenset("""a about above after again against all also am an and any are as at be because been before being below
between both but by can cannot could did do does doing down during each few for from further had has have having he her here
hers him his how i if in into is it its itself just me more most my no nor not of off on once only or other our out over own
same she should so some such than that the their theirs them then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your yours via using use used based paper
propose proposed show shown study results result approach method methods new""".split())

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


@lru_cache(maxsize=1)
def _stemmer():
    try:
        import snowballstemmer

        return snowballstemmer.stemmer("english")
    except ImportError:  # minimal fallback: plural stripping only
        class _S:
            def stemWord(self, w):  # noqa: N802
                return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w

        return _S()


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    return _stemmer().stemWord(word)


def analyze(text: str) -> list[str]:
    """Canonical lexical analysis used for both documents and queries."""
    out = []
    for w in _WORD_RE.findall(text.lower()):
        w = w.replace("'", "")
        if w in _STOP or (len(w) == 1 and not w.isdigit()):
            continue
        out.append(_stem(w))
    return out


def term_frequencies(text: str) -> dict[str, int]:
    return dict(Counter(analyze(text)))


@dataclass
class BM25Index:
    k1: float = 1.2
    b: float = 0.75
    _tf: dict[str, dict[str, int]] = field(default_factory=dict)  # chunk_id -> term -> tf
    _len: dict[str, int] = field(default_factory=dict)
    _postings: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(dict))  # term -> chunk -> tf
    _total_len: int = 0

    @property
    def n_docs(self) -> int:
        return len(self._len)

    def add(self, chunk_id: str, text: str) -> None:
        if chunk_id in self._tf:
            self.remove(chunk_id)
        freqs = term_frequencies(text)
        self._tf[chunk_id] = freqs
        n = sum(freqs.values())
        self._len[chunk_id] = n
        self._total_len += n
        for term, f in freqs.items():
            self._postings[term][chunk_id] = f

    def remove(self, chunk_id: str) -> None:
        freqs = self._tf.pop(chunk_id, None)
        if freqs is None:
            return
        self._total_len -= self._len.pop(chunk_id, 0)
        for term in freqs:
            plist = self._postings.get(term)
            if plist is not None:
                plist.pop(chunk_id, None)
                if not plist:
                    del self._postings[term]

    @property
    def avg_doc_length(self) -> float:
        return self._total_len / self.n_docs if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        n_t = len(self._postings.get(term, ()))
        if n_t == 0:
            return 0.0
        return math.log(1 + (self.n_docs - n_t + 0.5) / (n_t + 0.5))

    def score_terms(self, query_terms: list[str], chunk_id: str) -> float:
        freqs = self._tf.get(chunk_id)
        if freqs is None:
            return 0.0
        avgdl = self.avg_doc_length or 1.0
        dl = self._len[chunk_id]
        total = 0.0
        for term in set(query_terms):
            f = freqs.get(term, 0)
            if f:
                total += self.idf(term) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
        return total

    def score(self, query_text: str, chunk_id: str) -> float:
        return self.score_terms(analyze(query_text), chunk_id)

    def search(self, query_text: str, top_k: int, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        terms = set(analyze(query_text))
        if not terms or not self.n_docs:
            return []
        avgdl = self.avg_doc_length or 1.0
        scores: dict[str, float] = defaultdict(float)
        for term in terms:
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for cid, f in plist.items():
                if allowed_ids is not None and cid not in allowed_ids:
                    continue
                dl = self._len[cid]
                scores[cid] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    @classmethod
    def from_config(cls, cfg: IndexConfig) -> "BM25Index":
        return cls(k1=cfg.bm25_k1, b=cfg.bm25_b)
