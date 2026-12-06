"""Step 1 of tab 1: exact + near-duplicate detection, now with LSH banding.

Exact: SHA-256 of the *normalised* text.
Near: MinHash over word 5-grams of a canonical form (lowercase, alphanumerics) so
cosmetic edits don't defeat it, estimated Jaccard >= 0.9 => linked, not re-embedded.

Scalability fix: the first version compared a new signature against every stored
signature in pure Python (O(N) per document, ~quadratic ingest). Signatures are now
computed with numpy and bucketed by LSH bands (16 bands x 8 rows), so candidate
lookup is O(1) in corpus size; candidates are then verified on the full signature.
"""
from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, field

import numpy as np

from .text_utils import analysis_text

_P = (1 << 31) - 1  # Mersenne prime 2^31-1: a*h < 2^62 fits in uint64, no overflow
_BANDS, _ROWS = 16, 8  # 128 hashes; LSH S-curve midpoint ~ (1/16)^(1/8) = 0.71


def content_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def shingles(canonical_text: str, k: int = 5) -> set[str]:
    tokens = canonical_text.split()
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


class MinHasher:
    def __init__(self, num_hashes: int = 128, shingle_size: int = 5, seed: int = 1337):
        assert num_hashes == _BANDS * _ROWS, "LSH banding is fixed at 16 x 8"
        self.num_hashes = num_hashes
        self.shingle_size = shingle_size
        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, _P, size=(num_hashes, 1), dtype=np.uint64)
        self._b = rng.integers(0, _P, size=(num_hashes, 1), dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        shing = shingles(analysis_text(text), self.shingle_size)
        if not shing:
            return np.full(self.num_hashes, _P, dtype=np.uint32)
        h = np.fromiter((zlib.crc32(s.encode()) % _P for s in shing), dtype=np.uint64, count=len(shing))
        sig = ((self._a * h[None, :] + self._b) % _P).min(axis=1)
        return sig.astype(np.uint32)

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(np.asarray(sig_a) == np.asarray(sig_b)))


def sig_to_bytes(sig) -> bytes:
    return np.asarray(sig, dtype=np.uint32).tobytes()


def sig_from_bytes(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.uint32)


@dataclass
class DedupIndex:
    """Per-tenant exact + near-duplicate index (tenant-scoped, like everything else)."""

    minhasher: MinHasher = field(default_factory=MinHasher)
    threshold: float = 0.9
    _hashes: dict[str, str] = field(default_factory=dict)  # content_hash -> canonical doc_id
    _signatures: dict[str, np.ndarray] = field(default_factory=dict)  # doc_id -> signature
    _buckets: dict[tuple, set[str]] = field(default_factory=dict)  # (band, band_hash) -> doc_ids

    def _band_keys(self, sig: np.ndarray):
        for b in range(_BANDS):
            yield (b, hash(sig[b * _ROWS : (b + 1) * _ROWS].tobytes()))

    def register(self, doc_id: str, chash: str, sig: np.ndarray) -> None:
        self._hashes[chash] = doc_id
        self._signatures[doc_id] = sig
        for key in self._band_keys(sig):
            self._buckets.setdefault(key, set()).add(doc_id)

    def unregister(self, doc_id: str, chash: str | None = None) -> None:
        sig = self._signatures.pop(doc_id, None)
        if chash and self._hashes.get(chash) == doc_id:
            del self._hashes[chash]
        else:
            for h, d in list(self._hashes.items()):
                if d == doc_id:
                    del self._hashes[h]
        if sig is not None:
            for key in self._band_keys(sig):
                bucket = self._buckets.get(key)
                if bucket:
                    bucket.discard(doc_id)

    def check(self, doc_id: str, normalized_text: str) -> tuple[str | None, float, np.ndarray, str]:
        """Returns (duplicate_of | None, estimated_jaccard, signature, content_hash).
        Registers the document only when it is NOT a duplicate (so duplicate links
        always point at a canonical, indexed document)."""
        h = content_hash(normalized_text)
        sig = self.minhasher.signature(normalized_text)
        if h in self._hashes:
            return self._hashes[h], 1.0, sig, h
        candidates: set[str] = set()
        for key in self._band_keys(sig):
            candidates |= self._buckets.get(key, set())
        best_id, best_j = None, 0.0
        for other in candidates:
            j = MinHasher.estimate_jaccard(sig, self._signatures[other])
            if j > best_j:
                best_id, best_j = other, j
        if best_id is not None and best_j >= self.threshold:
            return best_id, best_j, sig, h
        self.register(doc_id, h, sig)
        return None, best_j, sig, h
