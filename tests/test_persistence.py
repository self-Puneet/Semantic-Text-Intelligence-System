"""Round-trip test for the pickle-based tenant persistence used so the demo
dataset doesn't need re-ingesting (and re-embedding through the real model)
on every API restart."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti.config import SystemConfig
from sti.embeddings import DeterministicFakeEmbedder
from sti.persistence import load_tenants, save_tenants
from sti.pipeline import System


def test_save_and_load_round_trip(tmp_path):
    system = System(cfg=SystemConfig(), embedder=DeterministicFakeEmbedder(dimension=32))
    system.ingest_document(
        "tenant-a", "A document about hiking trails in the mountains.",
        doc_id="doc-1", metadata={"author_user_id": "u1", "created_at": 100.0},
    )
    system.record_event("tenant-a", "u2", "save", "doc-1", now=200.0)
    system.refit_topics("tenant-a")

    path = tmp_path / "demo.pkl"
    save_tenants(system.tenants, path)
    assert path.exists()

    restored = load_tenants(path)
    assert set(restored.keys()) == {"tenant-a"}

    tenant = restored["tenant-a"]
    assert "doc-1" in tenant.documents
    assert tenant.documents["doc-1"].metadata["author_user_id"] == "u1"
    assert "u2" in tenant.users.profiles
    assert len(tenant.users.profiles["u2"].interests) == 1

    # the restored index is still searchable (dense vectors survived pickling)
    new_system = System(cfg=SystemConfig(), embedder=DeterministicFakeEmbedder(dimension=32))
    new_system.tenants = restored
    results = new_system.search("tenant-a", "hiking mountains")
    assert results
    assert results[0]["document_id"] == "doc-1"


def test_load_missing_path_returns_none(tmp_path):
    assert load_tenants(tmp_path / "does-not-exist.pkl") is None
