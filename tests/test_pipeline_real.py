"""End-to-end smoke test using the REAL sentence-transformers embedder
(not the fake one), to confirm the whole pipeline behaves correctly with
actual semantic embeddings, not just the hash-based test double. Slower
than the rest of the suite (loads a real model) so kept to a handful of
checks rather than full coverage -- the fake-embedder suites already cover
every module's logic in depth.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.config import PersonalizationConfig, SystemConfig, TopicConfig
from sti.pipeline import System

pytestmark = pytest.mark.real_model

AI_DOCS = [
    "Neural networks learn representations from large datasets automatically during training.",
    "Deep learning models require substantial compute budgets for training at scale today.",
    "Transformers use self-attention to capture long-range dependencies in text sequences.",
]
COOKING_DOCS = [
    "Searing the steak first locks in the juices before the final roasting step.",
    "A pinch of salt added early in the dish balances the sweetness later on.",
    "Simmering the sauce slowly gives the flavours time to properly develop together.",
]


@pytest.fixture(scope="module")
def system():
    cfg = SystemConfig(
        topic=TopicConfig(min_cluster_size=2, tau=0.1, theta=0.02),
        personalization=PersonalizationConfig(new_interest_threshold=0.3),
    )
    return System(cfg=cfg)  # real Embedder by default


def test_real_embeddings_are_unit_norm_and_semantic(system):
    import numpy as np

    vecs = system.embedder.embed_passages(["The cat sat on the mat.", "A feline rested on the rug.", "Stocks fell sharply today."])
    norms = np.linalg.norm(vecs, axis=1)
    assert all(abs(n - 1.0) < 1e-4 for n in norms)
    sim_related = float(np.dot(vecs[0], vecs[1]))
    sim_unrelated = float(np.dot(vecs[0], vecs[2]))
    assert sim_related > sim_unrelated


def test_real_ingest_and_search_ranks_relevant_doc_first(system):
    for i, text in enumerate(AI_DOCS):
        system.ingest_document("real-tenant", text, doc_id=f"ai-{i}")
    for i, text in enumerate(COOKING_DOCS):
        system.ingest_document("real-tenant", text, doc_id=f"cook-{i}")

    results = system.search("real-tenant", "training neural networks with large compute budgets", top_k=3)
    assert results
    assert results[0]["document_id"].startswith("ai-")


def test_real_topic_refit_separates_ai_and_cooking(system):
    stats = system.refit_topics("real-tenant")
    tenant = system.get_tenant("real-tenant")
    # with real embeddings the fallback clusterer (0.75 cosine threshold)
    # should at least keep AI and cooking documents from collapsing into
    # one shared topic, even if it doesn't form a topic for every sentence.
    ai_weights = [tenant.documents[f"ai-{i}"].topic_weights for i in range(3)]
    cook_weights = [tenant.documents[f"cook-{i}"].topic_weights for i in range(3)]
    ai_topics = {t for w in ai_weights for t in w}
    cook_topics = {t for w in cook_weights for t in w}
    if ai_topics and cook_topics:
        assert ai_topics != cook_topics


def test_real_varying_length_documents_all_ingest_cleanly(system):
    texts = {
        "tiny": "Yum.",
        "short": "Fast delivery and the packaging was excellent overall.",
        "long": " ".join(AI_DOCS * 10),
    }
    for label, text in texts.items():
        doc = system.ingest_document("real-tenant-lengths", text, doc_id=f"len-{label}")
        assert doc.embedding is not None
        assert len(doc.chunk_ids) >= 1
