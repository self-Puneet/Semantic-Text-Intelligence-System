"""Tab 4: dense+lexical index, RRF fusion, chunk->document grouping.
Runs against the brute-force dense fallback (hnswlib isn't buildable in
this environment, see NOTES.md) -- exact cosine search, so results are
deterministic and easy to assert on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.config import IndexConfig
from sti.embeddings import DeterministicFakeEmbedder
from sti.index import TenantIndex, group_chunks_to_documents, reciprocal_rank_fusion


@pytest.fixture
def embedder():
    return DeterministicFakeEmbedder(dimension=32)


def test_dense_search_finds_similar_chunk(embedder):
    idx = TenantIndex("tenant-a", dimension=32, cfg=IndexConfig())
    texts = {
        "c1": "The new electric vehicle has a long battery range for daily commuting.",
        "c2": "Fresh basil and tomato make a classic simple summer salad.",
        "c3": "Electric cars are becoming more affordable with longer battery life.",
    }
    embs = embedder.embed_passages(list(texts.values()))
    for (cid, text), emb in zip(texts.items(), embs):
        idx.add_chunk(cid, document_id=f"doc-{cid}", text=text, embedding=emb)

    query = "battery range on electric vehicles"
    q_emb = embedder.embed_queries([query])[0]
    results = idx.search(query, q_emb)
    dense_ids = [cid for cid, _ in results["dense"]]
    assert dense_ids[0] in ("c1", "c3")


def test_lexical_catches_exact_code_dense_might_miss(embedder):
    idx = TenantIndex("tenant-a", dimension=32, cfg=IndexConfig())
    idx.add_chunk(
        "c1", "doc1", "The device failed with error code QZ-991X during boot.",
        embedder.embed_passages(["The device failed with error code QZ-991X during boot."])[0],
    )
    idx.add_chunk(
        "c2", "doc2", "Routine maintenance improves long term device reliability.",
        embedder.embed_passages(["Routine maintenance improves long term device reliability."])[0],
    )
    results = idx.search("QZ-991X", embedder.embed_queries(["QZ-991X"])[0])
    lexical_ids = [cid for cid, _ in results["lexical"]]
    assert lexical_ids and lexical_ids[0] == "c1"


def test_topic_filter_restricts_dense_and_lexical(embedder):
    idx = TenantIndex("tenant-a", dimension=32, cfg=IndexConfig())
    idx.add_chunk("c1", "doc1", "renewable energy policy", embedder.embed_passages(["renewable energy policy"])[0],
                  topic_weights={"topic-energy": 0.9})
    idx.add_chunk("c2", "doc2", "renewable energy grants", embedder.embed_passages(["renewable energy grants"])[0],
                  topic_weights={"topic-finance": 0.9})
    results = idx.search(
        "renewable energy", embedder.embed_queries(["renewable energy"])[0], topic_filter={"topic-energy"}
    )
    dense_ids = {cid for cid, _ in results["dense"]}
    lexical_ids = {cid for cid, _ in results["lexical"]}
    assert dense_ids <= {"c1"}
    assert lexical_ids <= {"c1"}


def test_remove_chunk_excludes_from_future_searches(embedder):
    idx = TenantIndex("tenant-a", dimension=32, cfg=IndexConfig())
    emb = embedder.embed_passages(["temporary content to be deleted"])[0]
    idx.add_chunk("c1", "doc1", "temporary content to be deleted", emb)
    idx.remove_chunk("c1")
    results = idx.search("temporary content", embedder.embed_queries(["temporary content"])[0])
    assert all(cid != "c1" for cid, _ in results["dense"])
    assert all(cid != "c1" for cid, _ in results["lexical"])


def test_needs_compaction_flag():
    idx = TenantIndex("tenant-a", dimension=8, cfg=IndexConfig())
    for i in range(10):
        idx.add_chunk(f"c{i}", f"doc{i}", "text", np.ones(8) / np.sqrt(8))
    assert not idx.needs_compaction
    for i in range(3):  # 3/10 = 30% > 20% threshold -> the index compacts itself
        idx.remove_chunk(f"c{i}")
    assert not idx.needs_compaction          # tombstones were purged automatically
    assert len(idx.dense) == 7
    assert {cid for cid, _ in idx.dense.search(np.ones(8) / np.sqrt(8), 20)} == {f"c{i}" for i in range(3, 10)}


def test_rrf_rewards_agreement_over_single_strong_vote():
    dense = [("a", 0.9), ("b", 0.5)]
    lexical = [("b", 10.0), ("c", 5.0)]
    fused = reciprocal_rank_fusion([dense, lexical], k=60)
    fused_ids = [cid for cid, _ in fused]
    # "b" appears in both lists (rank 2 dense, rank 1 lexical) and should
    # outrank "a" which only appears once at rank 1.
    assert fused_ids.index("b") < fused_ids.index("a")


def test_rrf_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []


def test_group_chunks_to_documents_best_plus_bonus():
    ranked = [("c1", 0.9), ("c2", 0.8), ("c3", 0.3)]
    chunk_document = {"c1": "docA", "c2": "docA", "c3": "docB"}
    grouped = group_chunks_to_documents(ranked, chunk_document, beta=0.1)
    doc_scores = {doc: score for doc, score, _ in grouped}
    assert abs(doc_scores["docA"] - (0.9 + 0.1 * 0.8)) < 1e-9
    assert abs(doc_scores["docB"] - 0.3) < 1e-9
    assert grouped[0][0] == "docA"  # best document ranked first


def test_short_and_long_chunk_both_indexable(embedder):
    idx = TenantIndex("tenant-a", dimension=32, cfg=IndexConfig())
    short_text = "Great product!"
    long_text = " ".join(["This is a much longer chunk of text about product quality."] * 20)
    embs = embedder.embed_passages([short_text, long_text])
    idx.add_chunk("short", "doc1", short_text, embs[0])
    idx.add_chunk("long", "doc2", long_text, embs[1])
    results = idx.search("product quality", embedder.embed_queries(["product quality"])[0])
    found_ids = {cid for cid, _ in results["dense"]} | {cid for cid, _ in results["lexical"]}
    assert "short" in found_ids or "long" in found_ids
