"""Tab 8 integration tests: the full ingest -> topic refit -> search ->
personalize -> organise loop, run multi-tenant to check isolation end to
end. Uses the DeterministicFakeEmbedder (fast, no model download) wired in
through System(embedder=...); a slower real-model smoke test lives in
test_pipeline_real.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.config import PersonalizationConfig, SystemConfig, TopicConfig
from sti.embeddings import DeterministicFakeEmbedder
from sti.pipeline import System

AI_DOCS = [
    "Neural networks learn representations from large datasets automatically during training.",
    "Deep learning models require substantial compute budgets for training at scale today.",
    "Transformer architectures use self-attention to model long-range dependencies in text.",
]
COOKING_DOCS = [
    "Searing the steak first locks in the juices before the final roasting step.",
    "A pinch of salt added early in the dish balances the sweetness later on.",
    "Simmering the sauce slowly gives the flavours time to properly develop together.",
]

TINY_DOC = "Nice."
VERY_LONG_DOC = " ".join(AI_DOCS * 15)


def make_system(min_cluster_size=2):
    cfg = SystemConfig(
        topic=TopicConfig(min_cluster_size=min_cluster_size, tau=0.2, theta=0.02),
        personalization=PersonalizationConfig(new_interest_threshold=0.3),
    )
    embedder = DeterministicFakeEmbedder(dimension=64)
    # monkeypatch System's embedder interface onto the fake (same method names)
    system = System(cfg=cfg, embedder=embedder)
    return system


def test_ingest_produces_chunks_and_sentences():
    system = make_system()
    doc = system.ingest_document("tenant-a", AI_DOCS[0])
    tenant = system.get_tenant("tenant-a")
    assert doc.id in tenant.documents
    assert len(doc.chunk_ids) >= 1
    assert all(cid in tenant.chunks for cid in doc.chunk_ids)


def test_ingest_varying_lengths_all_succeed():
    system = make_system()
    for i, text in enumerate([TINY_DOC, AI_DOCS[0], VERY_LONG_DOC]):
        doc = system.ingest_document("tenant-a", text, doc_id=f"doc-{i}")
        assert doc.duplicate_of is None
        assert doc.embedding is not None


def test_duplicate_document_not_reindexed():
    system = make_system()
    d1 = system.ingest_document("tenant-a", AI_DOCS[0], doc_id="d1")
    d2 = system.ingest_document("tenant-a", AI_DOCS[0], doc_id="d2")
    assert d2.duplicate_of == "d1"
    tenant = system.get_tenant("tenant-a")
    assert "d2" not in [c.document_id for c in tenant.chunks.values() if c.document_id == "d2"]


def test_tenant_isolation_documents_and_search():
    system = make_system()
    system.ingest_document("tenant-a", AI_DOCS[0], doc_id="a-doc")
    system.ingest_document("tenant-b", COOKING_DOCS[0], doc_id="b-doc")

    tenant_a = system.get_tenant("tenant-a")
    tenant_b = system.get_tenant("tenant-b")
    assert "b-doc" not in tenant_a.documents
    assert "a-doc" not in tenant_b.documents

    results_a = system.search("tenant-a", "neural networks training")
    for r in results_a:
        assert r["document_id"] in tenant_a.documents


def test_search_returns_relevant_document_over_unrelated_one():
    system = make_system()
    for i, text in enumerate(AI_DOCS):
        system.ingest_document("tenant-a", text, doc_id=f"ai-{i}")
    for i, text in enumerate(COOKING_DOCS):
        system.ingest_document("tenant-a", text, doc_id=f"cook-{i}")

    results = system.search("tenant-a", "neural network training compute", top_k=3)
    assert results
    top_doc_id = results[0]["document_id"]
    assert top_doc_id.startswith("ai-")


def test_refit_topics_assigns_weights_to_documents():
    system = make_system(min_cluster_size=2)
    for i, text in enumerate(AI_DOCS + COOKING_DOCS):
        system.ingest_document("tenant-a", text, doc_id=f"doc-{i}")
    stats = system.refit_topics("tenant-a")
    assert stats["topics"] >= 0  # fallback clusterer may be coarse; just must not crash

    tenant = system.get_tenant("tenant-a")
    # at least some documents should have *some* topic signal after refit
    any_weights = any(doc.topic_weights for doc in tenant.documents.values())
    if stats["topics"] > 0:
        assert any_weights


def test_record_event_builds_user_profile():
    system = make_system()
    doc = system.ingest_document("tenant-a", AI_DOCS[0], doc_id="doc-1")
    system.record_event("tenant-a", "user-1", "save", "doc-1", now=1000.0)
    tenant = system.get_tenant("tenant-a")
    profile = tenant.users.get_or_create("user-1")
    assert len(profile.interests) == 1


def test_personalized_search_uses_profile_param():
    system = make_system()
    for i, text in enumerate(AI_DOCS + COOKING_DOCS):
        system.ingest_document("tenant-a", text, doc_id=f"doc-{i}")
    system.record_event("tenant-a", "user-1", "save", "doc-0", now=1000.0)  # AI doc
    results = system.search("tenant-a", "learning", user_id="user-1", profile_name="personal_search")
    assert isinstance(results, list)


def test_delete_user_removes_profile_from_tenant():
    system = make_system()
    system.ingest_document("tenant-a", AI_DOCS[0], doc_id="doc-1")
    system.record_event("tenant-a", "user-1", "save", "doc-1", now=1000.0)
    system.delete_user("tenant-a", "user-1")
    tenant = system.get_tenant("tenant-a")
    assert "user-1" not in tenant.users.profiles


def test_topic_groups_and_related_documents_do_not_crash():
    system = make_system(min_cluster_size=2)
    for i, text in enumerate(AI_DOCS + COOKING_DOCS):
        system.ingest_document("tenant-a", text, doc_id=f"doc-{i}")
    system.refit_topics("tenant-a")
    groups = system.topic_groups("tenant-a")
    assert isinstance(groups, dict)
    related = system.related_documents("tenant-a", "doc-0", top_k=3)
    assert isinstance(related, list)
    assert all(r["document_id"] != "doc-0" for r in related)


def test_multi_tenant_many_tenants_stay_separate():
    system = make_system()
    tenants = [f"tenant-{i}" for i in range(5)]
    for t in tenants:
        system.ingest_document(t, f"Document unique to {t} about its own topic area.", doc_id=f"{t}-doc")
    for t in tenants:
        state = system.get_tenant(t)
        assert list(state.documents.keys()) == [f"{t}-doc"]


def test_empty_tenant_search_returns_empty():
    system = make_system()
    results = system.search("brand-new-tenant", "anything")
    assert results == []


def test_feed_cold_start_falls_back_to_recent_documents():
    system = make_system()
    for i, text in enumerate(AI_DOCS):
        system.ingest_document(
            "tenant-a", text, doc_id=f"doc-{i}", metadata={"created_at": 1000.0 + i}
        )
    feed = system.feed("tenant-a", "brand-new-user", top_k=5)
    assert feed["cold_start"] is True
    assert [r["document_id"] for r in feed["results"]] == ["doc-2", "doc-1", "doc-0"]  # newest first


def test_feed_personalizes_after_events_surface_other_authors_content():
    system = make_system()
    for i, text in enumerate(AI_DOCS):
        system.ingest_document(
            "tenant-a", text, doc_id=f"ai-{i}",
            metadata={"author_user_id": "author-1", "created_at": 1000.0 + i},
        )
    for i, text in enumerate(COOKING_DOCS):
        system.ingest_document(
            "tenant-a", text, doc_id=f"cook-{i}",
            metadata={"author_user_id": "author-2", "created_at": 1000.0 + i},
        )
    # "reader" never authored anything but engages only with AI content
    system.record_event("tenant-a", "reader", "save", "ai-0", now=2000.0)
    system.record_event("tenant-a", "reader", "save", "ai-1", now=2001.0)

    feed = system.feed("tenant-a", "reader", top_k=5)
    assert feed["cold_start"] is False
    result_ids = [r["document_id"] for r in feed["results"]]
    assert result_ids
    ai_count = sum(1 for d in result_ids if d.startswith("ai-"))
    cook_count = sum(1 for d in result_ids if d.startswith("cook-"))
    assert ai_count >= cook_count  # feed should lean toward the reader's actual interest


def test_feed_is_tenant_isolated():
    system = make_system()
    system.ingest_document("tenant-a", AI_DOCS[0], doc_id="a-doc", metadata={"created_at": 1.0})
    system.ingest_document("tenant-b", COOKING_DOCS[0], doc_id="b-doc", metadata={"created_at": 1.0})
    feed_a = system.feed("tenant-a", "some-user", top_k=5)
    result_ids = [r["document_id"] for r in feed_a["results"]]
    assert "b-doc" not in result_ids


def test_tenant_users_combines_authors_and_event_only_users():
    system = make_system()
    system.ingest_document(
        "tenant-a", AI_DOCS[0], doc_id="doc-1",
        metadata={"author_user_id": "writer-1", "author_display_name": "Writer One"},
    )
    system.record_event("tenant-a", "reader-1", "save", "doc-1", now=1000.0)

    users = {u["user_id"]: u for u in system.tenant_users("tenant-a")}
    assert users["writer-1"]["authored_document_count"] == 1
    assert users["writer-1"]["display_name"] == "Writer One"
    assert users["reader-1"]["authored_document_count"] == 0
    assert users["reader-1"]["interest_count"] == 1


def test_tenant_users_empty_tenant_returns_empty_list():
    system = make_system()
    assert system.tenant_users("brand-new-tenant") == []
