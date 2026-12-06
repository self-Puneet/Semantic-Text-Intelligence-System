"""API tests against a real Postgres (skipped when none is reachable). Uses its own tenant, so the demo tenant is untouched."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

DSN = os.environ.get("STI_DATABASE_URL", "postgresql://sti:sti_dev_pw@localhost/sti")
try:
    import psycopg

    psycopg.connect(DSN, connect_timeout=2).close()
except Exception:  # noqa: BLE001
    pytest.skip("PostgreSQL not reachable", allow_module_level=True)

os.environ["STI_DEFAULT_TENANT"] = "apitest"
os.environ["STI_DATABASE_URL"] = DSN

from fastapi.testclient import TestClient  # noqa: E402

from sti import auth  # noqa: E402
from sti.store import PgStore  # noqa: E402

DOC_A = ("Quantum error correction protects fragile qubits from decoherence. Surface codes arrange physical qubits on a "
         "lattice and measure stabilizer operators repeatedly to detect errors without disturbing the encoded information.")
DOC_B = ("Reinforcement learning policies for legged robots are trained in simulation with domain randomisation and then "
         "transferred to real hardware so that quadrupeds can walk over slippery, uneven terrain.")


@pytest.fixture(scope="module")
def client():
    store = PgStore(DSN)
    store.init_schema()
    store.ensure_tenant("apitest", "API test")
    store.reset_tenant_data("apitest")
    store.ensure_tenant("othertenant", "Other")
    pw = auth.hash_password("pw12345")
    store.create_user("u-admin-t", "apitest", "boss", "Boss", pw, role="admin")
    store.create_user("u-member-t", "apitest", "mem", "Member", pw, role="member")
    store.create_user("u-other-t", "othertenant", "outsider", "Outsider", pw, role="admin")
    store.pool.close()
    import api.main as m

    with TestClient(m.app) as c:
        yield c


def H(c, user, tenant=None):
    body = {"username": user, "password": "pw12345"}
    if tenant:
        body["tenant"] = tenant
    r = c.post("/api/auth/login", json=body)
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def test_protected_routes_need_a_token(client):
    for path in ("/api/search?q=x", "/api/feed", "/api/documents", "/api/topics", "/api/auth/me"):
        assert client.get(path).status_code == 401
    assert client.get("/api/search?q=x", headers={"Authorization": "Bearer nonsense"}).status_code == 401


def test_login_errors_are_uniform(client):
    r1 = client.post("/api/auth/login", json={"username": "mem", "password": "bad"})
    r2 = client.post("/api/auth/login", json={"username": "ghost", "password": "bad"})
    assert r1.status_code == r2.status_code == 401 and r1.json() == r2.json()


def test_tenant_comes_from_the_token_not_the_request(client):
    h = H(client, "outsider", tenant="othertenant")
    assert client.get("/api/auth/me", headers=h).json()["tenant_id"] == "othertenant"
    # that user sees none of apitest's documents even though it shares the server
    hm = H(client, "mem")
    client.post("/api/documents", json={"title": "Surface codes", "text": DOC_A}, headers=hm)
    assert client.get("/api/documents", headers=H(client, "outsider", tenant="othertenant")).json()["total"] == 0
    assert client.get("/api/documents", headers=hm).json()["total"] >= 1


def test_ingest_search_event_flow(client):
    h = H(client, "mem")
    r = client.post("/api/documents", json={"title": "Legged robots", "text": DOC_B}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "accepted"
    s = client.get("/api/search", params={"q": "qubits surface code stabilizers"}, headers=h).json()
    assert s["results"] and s["results"][0]["title"] == "Surface codes"
    doc_id = s["results"][0]["document_id"]
    assert client.post("/api/events", json={"document_id": doc_id, "event_type": "save"}, headers=h).status_code == 200
    assert client.post("/api/events", json={"document_id": doc_id, "event_type": "bogus"}, headers=h).status_code == 422
    assert client.get("/api/feed", headers=h).status_code == 200


def test_blank_query_is_422_and_search_reports_confidence(client):
    h = H(client, "mem")
    assert client.get("/api/search", params={"q": "   "}, headers=h).status_code == 422
    ok = client.get("/api/search", params={"q": "qubits surface code stabilizers"}, headers=h).json()
    assert ok["confidence"]["level"] in ("ok", "low") and "top_cosine" in ok["confidence"]
    foreign = client.get("/api/search", params={"q": "aprendizaje automático para imágenes médicas"}, headers=h).json()
    assert foreign["confidence"]["level"] == "low"


def test_duplicate_and_bad_input(client):
    h = H(client, "mem")
    d = client.post("/api/documents", json={"title": "copy", "text": DOC_A}, headers=h).json()
    assert d["status"] == "duplicate"
    r = client.post("/api/documents", json={"title": "x", "text": "   "}, headers=h)
    assert r.status_code == 422 and r.json()["code"] == "empty"


def test_admin_only_routes(client):
    hm, ha = H(client, "mem"), H(client, "boss")
    doc_id = client.get("/api/documents", headers=hm).json()["items"][0]["document_id"]
    assert client.delete(f"/api/documents/{doc_id}", headers=hm).status_code == 403
    assert client.post("/api/admin/refit", headers=hm).status_code == 403
    assert client.delete(f"/api/documents/{doc_id}", headers=ha).json()["deleted"] is True


def test_refresh_rotation_and_logout(client):
    r = client.post("/api/auth/login", json={"username": "mem", "password": "pw12345"}).json()
    r2 = client.post("/api/auth/refresh", json={"refresh_token": r["refresh_token"]})
    assert r2.status_code == 200
    assert client.post("/api/auth/refresh", json={"refresh_token": r["refresh_token"]}).status_code == 401
    assert client.post("/api/auth/logout", json={"refresh_token": r2.json()["refresh_token"]}).status_code == 200
    assert client.post("/api/auth/refresh", json={"refresh_token": r2.json()["refresh_token"]}).status_code == 401
