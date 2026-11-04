"""Tab 2/4: BM25 lexical index tests, including the exact-term-match case
the spec calls out as dense embeddings' weak spot (product codes, rare
jargon) across short and long chunk lengths."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.sparse import BM25Index


def build_index():
    idx = BM25Index(k1=1.2, b=0.75)
    idx.add("c1", "The new laptop features a fast processor and long battery life.")
    idx.add("c2", "Error code XJ-4471Z was reported by the device during startup.")
    idx.add("c3", "Our return policy allows refunds within thirty days of purchase.")
    idx.add("c4", "The processor in this laptop runs cool even under heavy load for hours.")
    return idx


def test_exact_rare_term_match_wins():
    idx = build_index()
    results = idx.search("XJ-4471Z error code", top_k=5)
    assert results
    assert results[0][0] == "c2"


def test_term_frequency_and_length_normalisation():
    idx = build_index()
    results = idx.search("laptop processor", top_k=5)
    ids = [r[0] for r in results]
    assert "c1" in ids and "c4" in ids


def test_no_match_returns_empty():
    idx = build_index()
    results = idx.search("zzz nonexistent term qqq", top_k=5)
    assert results == []


def test_removed_chunk_not_returned():
    idx = build_index()
    idx.remove("c2")
    results = idx.search("XJ-4471Z", top_k=5)
    assert results == []


def test_allowed_ids_filter_restricts_results():
    idx = build_index()
    results = idx.search("laptop processor", top_k=5, allowed_ids={"c1"})
    assert all(cid == "c1" for cid, _ in results)


def test_short_and_long_documents_both_scored():
    idx = BM25Index()
    idx.add("short", "cats")
    idx.add("long", " ".join(["dogs and cats play together in the park"] * 60))
    results = idx.search("cats", top_k=5)
    ids = {cid for cid, _ in results}
    assert "short" in ids and "long" in ids


def test_idf_zero_for_unseen_term():
    idx = build_index()
    assert idx.idf("nonexistentterm12345") == 0.0
