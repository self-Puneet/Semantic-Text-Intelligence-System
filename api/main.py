"""FastAPI service exposing the pipeline for multi-tenant testing.

On startup it loads the 2-tenant demo (see scripts/build_demo.py):
"newsdesk" (long-form documents, ~1000 docs, 10 users) and "reviewstream"
(short-form documents, ~1000 docs, 10 users). The built dataset is cached
to data/demo_system.pkl (see sti.persistence) so a restart loads it in
seconds instead of re-running real embedding-model inference over ~2000
documents. Env vars:
  STI_SKIP_DEMO_DATA=1   boot empty (fast, for API-only tests)
  STI_REBUILD_DEMO=1     ignore any cached pickle and rebuild from scratch
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sti.config import SystemConfig, TopicConfig  # noqa: E402
from sti.persistence import load_tenants, save_tenants  # noqa: E402
from sti.pipeline import System  # noqa: E402

from .schemas import (  # noqa: E402
    DocumentSummary,
    EventRequest,
    FeedResponse,
    FeedResultItem,
    IngestRequest,
    IngestResponse,
    RefitResponse,
    RelatedDocumentsResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    TenantSummary,
    TenantUserSummary,
    TopicGroupsResponse,
)

DEMO_PICKLE_PATH = ROOT / "data" / "demo_system.pkl"

_system: System | None = None
_startup_stats: dict = {}


def get_system() -> System:
    if _system is None:
        raise HTTPException(status_code=503, detail="System not initialised yet")
    return _system


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _system, _startup_stats
    cfg = SystemConfig(topic=TopicConfig(min_cluster_size=3, tau=0.15, theta=0.03))
    _system = System(cfg=cfg)

    if os.environ.get("STI_SKIP_DEMO_DATA") == "1":
        _startup_stats = {"skipped": True}
        yield
        return

    t0 = time.time()
    cached = None if os.environ.get("STI_REBUILD_DEMO") == "1" else load_tenants(DEMO_PICKLE_PATH)

    if cached is not None:
        _system.tenants = cached
        _startup_stats = {
            "skipped": False,
            "source": "cached",
            "tenants": {tid: len(t.documents) for tid, t in cached.items()},
            "seconds": round(time.time() - t0, 1),
        }
    else:
        from build_demo import build_two_tenant_demo

        stats = build_two_tenant_demo(_system, verbose=True)
        save_tenants(_system.tenants, DEMO_PICKLE_PATH)
        _startup_stats = {
            "skipped": False,
            "source": "built",
            "tenants": stats["tenants"],
            "seconds": round(time.time() - t0, 1),
        }
    print(f"[startup] demo data loaded: {_startup_stats}")
    yield


app = FastAPI(title="Semantic Text Intelligence System", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health")
def health():
    return {"status": "ok", "startup": _startup_stats}


@app.get("/tenants", response_model=list[TenantSummary])
def list_tenants():
    system = get_system()
    out = []
    for tenant_id, tenant in system.tenants.items():
        out.append(
            TenantSummary(
                tenant_id=tenant_id,
                document_count=len(tenant.documents),
                chunk_count=len(tenant.chunks),
                topic_count=len(tenant.topic_model.topics),
                user_count=len(tenant.users.profiles),
            )
        )
    return sorted(out, key=lambda t: t.tenant_id)


@app.get("/tenants/{tenant_id}/users", response_model=list[TenantUserSummary])
def list_tenant_users(tenant_id: str):
    system = get_system()
    return [TenantUserSummary(**u) for u in system.tenant_users(tenant_id)]


@app.get("/tenants/{tenant_id}/feed", response_model=FeedResponse)
def feed(tenant_id: str, user_id: str, top_k: int = 10):
    system = get_system()
    result = system.feed(tenant_id, user_id, top_k=top_k)
    return FeedResponse(
        tenant_id=tenant_id,
        user_id=user_id,
        cold_start=result["cold_start"],
        results=[FeedResultItem(**r) for r in result["results"]],
    )


@app.get("/tenants/{tenant_id}/documents", response_model=list[DocumentSummary])
def list_documents(tenant_id: str, limit: int = 50, offset: int = 0, author_user_id: Optional[str] = None):
    system = get_system()
    tenant = system.get_tenant(tenant_id)
    all_docs = list(tenant.documents.values())
    if author_user_id:
        all_docs = [d for d in all_docs if d.metadata.get("author_user_id") == author_user_id]
    docs = all_docs[offset : offset + limit]
    return [
        DocumentSummary(
            document_id=d.id,
            tenant_id=d.tenant_id,
            token_count=sum(tenant.chunks[cid].token_count for cid in d.chunk_ids if cid in tenant.chunks),
            chunk_count=len(d.chunk_ids),
            is_duplicate=d.duplicate_of is not None,
            duplicate_of=d.duplicate_of,
            topic_weights=d.topic_weights,
            metadata=d.metadata,
            preview=d.text[:200],
        )
        for d in docs
    ]


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    system = get_system()
    doc = system.ingest_document(req.tenant_id, req.text, doc_id=req.doc_id, metadata=req.metadata)
    tenant = system.get_tenant(req.tenant_id)
    token_count = sum(tenant.chunks[cid].token_count for cid in doc.chunk_ids if cid in tenant.chunks)
    return IngestResponse(
        document_id=doc.id,
        tenant_id=doc.tenant_id,
        is_duplicate=doc.duplicate_of is not None,
        duplicate_of=doc.duplicate_of,
        chunk_count=len(doc.chunk_ids),
        token_count=token_count,
    )


@app.post("/tenants/{tenant_id}/refit", response_model=RefitResponse)
def refit(tenant_id: str):
    system = get_system()
    stats = system.refit_topics(tenant_id)
    return RefitResponse(tenant_id=tenant_id, topics=stats.get("topics", 0), clusters=stats.get("clusters", 0))


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    system = get_system()
    topic_filter = set(req.topic_filter) if req.topic_filter else None
    results = system.search(
        req.tenant_id,
        req.query,
        user_id=req.user_id,
        profile_name=req.profile,
        top_k=req.top_k,
        topic_filter=topic_filter,
    )
    return SearchResponse(
        tenant_id=req.tenant_id,
        query=req.query,
        results=[SearchResultItem(**r) for r in results],
    )


@app.post("/events")
def record_event(req: EventRequest):
    system = get_system()
    system.record_event(req.tenant_id, req.user_id, req.event_type, req.document_id)
    return {"status": "recorded"}


@app.delete("/tenants/{tenant_id}/users/{user_id}")
def delete_user(tenant_id: str, user_id: str):
    system = get_system()
    system.delete_user(tenant_id, user_id)
    return {"status": "deleted"}


@app.get("/tenants/{tenant_id}/users/{user_id}/profile")
def get_profile(tenant_id: str, user_id: str):
    system = get_system()
    tenant = system.get_tenant(tenant_id)
    profile = tenant.users.get_or_create(user_id)
    return {
        "user_id": user_id,
        "tenant_id": tenant_id,
        "interests": [
            {"mass": i.mass, "last_update": i.last_update} for i in profile.interests
        ],
        "topic_affinity": profile.topic_affinity,
        "followed_topics": sorted(profile.followed_topics),
        "total_positive_mass": profile.total_positive_mass,
    }


@app.get("/tenants/{tenant_id}/topic-groups", response_model=TopicGroupsResponse)
def topic_groups(tenant_id: str):
    system = get_system()
    groups = system.topic_groups(tenant_id)
    return TopicGroupsResponse(tenant_id=tenant_id, groups=groups)


@app.get("/tenants/{tenant_id}/topics")
def list_topics(tenant_id: str):
    system = get_system()
    tenant = system.get_tenant(tenant_id)
    return [
        {"topic_id": t.id, "label": t.label, "keywords": t.keywords, "size": t.size}
        for t in tenant.topic_model.topics.values()
    ]


@app.get("/tenants/{tenant_id}/documents/{document_id}/related", response_model=RelatedDocumentsResponse)
def related_documents(tenant_id: str, document_id: str, top_k: int = 10):
    system = get_system()
    related = system.related_documents(tenant_id, document_id, top_k=top_k)
    return RelatedDocumentsResponse(tenant_id=tenant_id, document_id=document_id, related=related)


# The React dashboard (frontend/) builds to frontend/dist; that's what gets
# served here in production. In dev, run the frontend separately with
# `npm run dev` (port 5173, proxying API calls back to this server) instead
# of hitting /ui on this port -- see frontend/README or the main README.
#
# A plain StaticFiles(html=True) mount only serves index.html for the
# directory root -- it 404s on a deep link or refresh of a client-side
# route like /ui/integration, because no such file exists on disk. The app
# uses react-router's BrowserRouter (clean URLs, not hash routing), so
# every /ui/* path that isn't a real built asset needs to fall back to
# index.html and let the router take over; the two routes below do that
# directly instead of relying on StaticFiles' single-root fallback.
frontend_dist = ROOT / "frontend" / "dist"
if frontend_dist.exists():
    from fastapi.responses import FileResponse

    @app.get("/ui")
    async def ui_root():
        return FileResponse(frontend_dist / "index.html")

    @app.get("/ui/{full_path:path}")
    async def ui_catchall(full_path: str):
        candidate = frontend_dist / full_path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(frontend_dist / "index.html")
