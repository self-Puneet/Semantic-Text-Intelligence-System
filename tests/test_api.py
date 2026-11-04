"""API tests, run with demo-data loading skipped (STI_SKIP_DEMO_DATA=1) so
they're fast and don't need the real embedding model -- they exercise the
HTTP layer and multi-tenant isolation at that layer, not model quality
(which the sti/* unit tests already cover with the fake embedder, and
test_pipeline_real.py covers with the real model)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["STI_SKIP_DEMO_DATA"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_system


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_short_and_long_text(client):
    short_resp = client.post("/ingest", json={"tenant_id": "api-t1", "text": "Great product, fast shipping!"})
    assert short_resp.status_code == 200
    assert short_resp.json()["chunk_count"] == 1

    long_text = " ".join(["This is a long document about renewable energy policy."] * 60)
    long_resp = client.post("/ingest", json={"tenant_id": "api-t1", "text": long_text})
    assert long_resp.status_code == 200
    assert long_resp.json()["chunk_count"] >= 1


def test_duplicate_ingest_flagged(client):
    text = "A unique document used only for duplicate detection in this test."
    r1 = client.post("/ingest", json={"tenant_id": "api-t1", "text": text, "doc_id": "dup-1"})
    r2 = client.post("/ingest", json={"tenant_id": "api-t1", "text": text, "doc_id": "dup-2"})
    assert r1.json()["is_duplicate"] is False
    assert r2.json()["is_duplicate"] is True
    assert r2.json()["duplicate_of"] == "dup-1"


def test_tenant_isolation_via_api(client):
    client.post("/ingest", json={"tenant_id": "api-tenant-x", "text": "Tenant X exclusive content about widgets."})
    client.post("/ingest", json={"tenant_id": "api-tenant-y", "text": "Tenant Y exclusive content about gadgets."})

    docs_x = client.get("/tenants/api-tenant-x/documents").json()
    docs_y = client.get("/tenants/api-tenant-y/documents").json()
    assert all("widgets" in d["preview"] or "Tenant X" in d["preview"] for d in docs_x)
    assert all("gadgets" in d["preview"] or "Tenant Y" in d["preview"] for d in docs_y)

    search_x = client.post("/search", json={"tenant_id": "api-tenant-x", "query": "widgets"}).json()
    for r in search_x["results"]:
        assert r["document_id"] in [d["document_id"] for d in docs_x]


def test_list_tenants_reflects_ingested_docs(client):
    client.post("/ingest", json={"tenant_id": "api-tenant-z", "text": "Something about tenant z."})
    tenants = {t["tenant_id"]: t for t in client.get("/tenants").json()}
    assert "api-tenant-z" in tenants
    assert tenants["api-tenant-z"]["document_count"] >= 1


def test_search_unknown_tenant_returns_empty(client):
    r = client.post("/search", json={"tenant_id": "never-seen-tenant", "query": "anything"})
    assert r.status_code == 200
    assert r.json()["results"] == []


def test_event_and_profile_roundtrip(client):
    ingest_resp = client.post("/ingest", json={"tenant_id": "api-events", "text": "An article about hiking trails."})
    doc_id = ingest_resp.json()["document_id"]
    event_resp = client.post(
        "/events", json={"tenant_id": "api-events", "user_id": "user-1", "event_type": "save", "document_id": doc_id}
    )
    assert event_resp.status_code == 200

    profile = client.get("/tenants/api-events/users/user-1/profile").json()
    assert len(profile["interests"]) == 1


def test_delete_user_via_api(client):
    client.post("/ingest", json={"tenant_id": "api-del", "text": "doc for delete test"})
    client.post("/events", json={"tenant_id": "api-del", "user_id": "u1", "event_type": "click", "document_id": "none"})
    r = client.delete("/tenants/api-del/users/u1")
    assert r.status_code == 200


def test_refit_and_topic_groups_endpoints(client):
    for i in range(4):
        client.post("/ingest", json={"tenant_id": "api-refit", "text": f"Document number {i} about machine learning models."})
    refit_resp = client.post("/tenants/api-refit/refit")
    assert refit_resp.status_code == 200
    groups_resp = client.get("/tenants/api-refit/topic-groups")
    assert groups_resp.status_code == 200
    assert "groups" in groups_resp.json()


def test_varying_length_ingest_via_api(client):
    texts = {
        "tiny": "Hi.",
        "short": "This works great, highly recommend it to everyone.",
        "long": " ".join(["Detailed analysis of quarterly engineering metrics follows below."] * 80),
    }
    for label, text in texts.items():
        r = client.post("/ingest", json={"tenant_id": "api-lengths", "text": text, "doc_id": f"len-{label}"})
        assert r.status_code == 200
        assert r.json()["chunk_count"] >= 1


def test_tenant_users_endpoint_lists_authors_and_event_users(client):
    client.post(
        "/ingest",
        json={
            "tenant_id": "api-users",
            "text": "A document authored by a demo user.",
            "doc_id": "u-doc-1",
            "metadata": {"author_user_id": "writer-1", "author_display_name": "Writer One"},
        },
    )
    ingest_resp = client.post(
        "/ingest", json={"tenant_id": "api-users", "text": "Another unrelated document.", "doc_id": "u-doc-2"}
    )
    client.post(
        "/events",
        json={"tenant_id": "api-users", "user_id": "reader-1", "event_type": "save", "document_id": "u-doc-1"},
    )

    users = {u["user_id"]: u for u in client.get("/tenants/api-users/users").json()}
    assert users["writer-1"]["authored_document_count"] == 1
    assert users["writer-1"]["display_name"] == "Writer One"
    assert users["reader-1"]["interest_count"] == 1


def test_feed_endpoint_cold_start_then_personalized(client):
    client.post("/ingest", json={"tenant_id": "api-feed", "text": "Content about gardening tips.", "doc_id": "f-doc-1"})
    client.post("/ingest", json={"tenant_id": "api-feed", "text": "Content about car repair basics.", "doc_id": "f-doc-2"})

    cold = client.get("/tenants/api-feed/feed", params={"user_id": "fresh-user"}).json()
    assert cold["cold_start"] is True
    assert len(cold["results"]) >= 1

    client.post(
        "/events",
        json={"tenant_id": "api-feed", "user_id": "fresh-user", "event_type": "save", "document_id": "f-doc-1"},
    )
    warm = client.get("/tenants/api-feed/feed", params={"user_id": "fresh-user"}).json()
    assert warm["cold_start"] is False


def test_documents_endpoint_filters_by_author(client):
    client.post(
        "/ingest",
        json={
            "tenant_id": "api-author-filter",
            "text": "Doc by alice.",
            "doc_id": "af-1",
            "metadata": {"author_user_id": "alice"},
        },
    )
    client.post(
        "/ingest",
        json={
            "tenant_id": "api-author-filter",
            "text": "Doc by bob.",
            "doc_id": "af-2",
            "metadata": {"author_user_id": "bob"},
        },
    )
    docs = client.get("/tenants/api-author-filter/documents", params={"author_user_id": "alice"}).json()
    assert len(docs) == 1
    assert docs[0]["document_id"] == "af-1"


def test_feed_is_tenant_isolated_via_api(client):
    client.post("/ingest", json={"tenant_id": "api-feed-x", "text": "Tenant X content only.", "doc_id": "fx-1"})
    client.post("/ingest", json={"tenant_id": "api-feed-y", "text": "Tenant Y content only.", "doc_id": "fy-1"})
    feed_x = client.get("/tenants/api-feed-x/feed", params={"user_id": "someone"}).json()
    result_ids = [r["document_id"] for r in feed_x["results"]]
    assert "fy-1" not in result_ids
