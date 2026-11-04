"""Step 1 of tab 1: exact + near-duplicate detection.

Exact: SHA-256 of normalised text.
Near: MinHash over word 5-grams, approximating Jaccard similarity; a linked
document is not re-embedded (tab 8 says this saves compute on reposts/edits).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .text_utils import tokenize

_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def content_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def shingles(normalized_text: str, k: int = 5) -> set[str]:
    tokens = [t.lower() for t in tokenize(normalized_text)]
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _hash_functions(num_hashes: int, seed: int = 1337) -> list[tuple[int, int]]:
    """Deterministic (a, b) pairs for h(x) = (a*x + b) mod prime, mod 2^32."""
    import random

    rng = random.Random(seed)
    return [
        (rng.randint(1, _MERSENNE_PRIME - 1), rng.randint(0, _MERSENNE_PRIME - 1))
        for _ in range(num_hashes)
    ]


class MinHasher:
    def __init__(self, num_hashes: int = 128, shingle_size: int = 5, seed: int = 1337):
        self.num_hashes = num_hashes
        self.shingle_size = shingle_size
        self._coeffs = _hash_functions(num_hashes, seed)

    def signature(self, normalized_text: str) -> tuple[int, ...]:
        shing = shingles(normalized_text, self.shingle_size)
        if not shing:
            return tuple([_MAX_HASH] * self.num_hashes)
        shingle_hashes = [
            int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16) % _MERSENNE_PRIME
            for s in shing
        ]
        sig = []
        for a, b in self._coeffs:
            m = min((a * h + b) % _MERSENNE_PRIME for h in shingle_hashes)
            sig.append(m)
        return tuple(sig)

    @staticmethod
    def estimate_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
        agree = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
        return agree / len(sig_a)


@dataclass
class DedupIndex:
    """Per-tenant exact + near-duplicate index. Online version of the LSH
    banding step: with a corpus small enough for this project we compare
    against existing signatures directly rather than bucketing by bands,
    which is exact-equivalent but slower only at much larger scale."""

    minhasher: MinHasher = field(default_factory=MinHasher)
    threshold: float = 0.9
    _hashes: dict[str, str] = field(default_factory=dict)  # content_hash -> doc_id
    _signatures: dict[str, tuple[int, ...]] = field(default_factory=dict)  # doc_id -> sig

    def check(self, doc_id: str, normalized_text: str) -> tuple[str | None, float]:
        """Returns (duplicate_of_doc_id_or_None, estimated_jaccard)."""
        h = content_hash(normalized_text)
        if h in self._hashes:
            return self._hashes[h], 1.0

        sig = self.minhasher.signature(normalized_text)
        best_id, best_j = None, 0.0
        for other_id, other_sig in self._signatures.items():
            j = MinHasher.estimate_jaccard(sig, other_sig)
            if j > best_j:
                best_id, best_j = other_id, j

        self._hashes[h] = doc_id
        self._signatures[doc_id] = sig
        if best_id is not None and best_j >= self.threshold:
            return best_id, best_j
        return None, best_j
