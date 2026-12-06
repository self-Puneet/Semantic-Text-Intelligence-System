"""FastAPI service: JWT-authenticated, single-tenant-per-token API + static SPA.

Every route except /api/health, /api/auth/* and /api/auth/demo-accounts needs
`Authorization: Bearer <access token>`. The tenant and user come from the token claims.
Admin-only: delete documents, refit topics, reset demo samples.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sti import auth  # noqa: E402
from sti.config import SystemConfig  # noqa: E402
from sti.models import IngestError  # noqa: E402
from sti.pipeline import System  # noqa: E402
from sti.store import PgStore  # noqa: E402
from sti.text_utils import clean_markup  # noqa: E402

DSN = os.environ.get("STI_DATABASE_URL", "postgresql://sti:sti_dev_pw@localhost/sti")
DEFAULT_TENANT = os.environ.get("STI_DEFAULT_TENANT", "nexio-hub")
DEMO_MODE = os.environ.get("STI_DEMO_MODE", "1") == "1"
DIST = ROOT / "frontend" / "dist"
HOLDOUT = ROOT / "data" / "demo" / "holdout.jsonl"

store: PgStore | None = None
system: System | None = None
_holdout: list[dict] = []
_boot: dict = {}
_refit_thread: threading.Thread | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global store, system, _holdout, _boot
    t0 = time.time()
    store = PgStore(DSN)
    store.init_schema()
    system = System(SystemConfig(), store=store)
    _boot = system.load_from_store()
    _boot["boot_seconds"] = round(time.time() - t0, 1)
    if HOLDOUT.exists():
        _holdout = [json.loads(l) for l in HOLDOUT.read_text().splitlines() if l.strip()]
    yield
    store.pool.close()


app = FastAPI(title="Semantic Text Intelligence", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
bearer = HTTPBearer(auto_error=False)


@app.exception_handler(auth.AuthError)
async def _auth_error(_: Request, e: auth.AuthError):
    return JSONResponse({"detail": e.message}, status_code=e.status, headers={"WWW-Authenticate": "Bearer"})


@app.exception_handler(IngestError)
async def _ingest_error(_: Request, e: IngestError):
    return JSONResponse({"detail": e.message, "code": e.code}, status_code=422)


def current(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> auth.Principal:
    if cred is None:
        raise auth.AuthError("Not signed in")
    return auth.principal_from_access(cred.credentials)


def admin(p: auth.Principal = Depends(current)) -> auth.Principal:
    if not p.is_admin:
        raise auth.AuthError("Admin only", status=403)
    return p


# ------------------------------------------------------------------- auth
class LoginBody(BaseModel):
    username: str
    password: str
    tenant: Optional[str] = None


class RefreshBody(BaseModel):
    refresh_token: str


def _user_view(u: dict) -> dict:
    return {"user_id": u["user_id"], "username": u["username"], "display_name": u["display_name"],
            "role": u["role"], "persona": u.get("persona"), "tenant_id": u["tenant_id"]}


@app.post("/api/auth/login")
def login(b: LoginBody):
    user, tokens = auth.login(store, b.tenant or DEFAULT_TENANT, b.username.strip(), b.password)
    return {**tokens, "user": _user_view(user)}


@app.post("/api/auth/refresh")
def refresh(b: RefreshBody):
    user, tokens = auth.refresh(store, b.refresh_token)
    return {**tokens, "user": _user_view(user)}


@app.post("/api/auth/logout")
def logout(b: RefreshBody):
    auth.logout(store, b.refresh_token)
    return {"ok": True}


@app.get("/api/auth/me")
def me(p: auth.Principal = Depends(current)):
    u = store.get_user(p.user_id)
    if u is None:
        raise auth.AuthError("User no longer exists")
    return {**_user_view(u), "profile": system.user_overview(p.tenant_id, p.user_id)}


@app.get("/api/auth/demo-accounts")
def demo_accounts():
    """Public list of demo logins (only when STI_DEMO_MODE=1): powers the one-click chips on the login page."""
    if not DEMO_MODE:
        return {"enabled": False, "accounts": []}
    users = store.list_users(DEFAULT_TENANT)
    return {"enabled": True, "password": os.environ.get("STI_DEMO_PASSWORD", "demo1234"),
            "accounts": [{"username": u["username"], "display_name": u["display_name"], "role": u["role"], "persona": u["persona"]}
                         for u in users]}


@app.get("/api/health")
def health():
    return {"status": "ok", "boot": _boot, "tenants": list(system.tenants) if system else []}


# ----------------------------------------------------------------- search
@app.get("/api/search")
def search(q: str = Query(..., min_length=1, max_length=500), top_k: int = Query(10, ge=1, le=50),
           personalize: bool = True, rerank: bool = True, topic_id: Optional[str] = None,
           p: auth.Principal = Depends(current)):
    prof = system.get_tenant(p.tenant_id).users.profiles.get(p.user_id)
    use_user = personalize and prof is not None and bool(prof.interests)
    if not q.strip():
        raise HTTPException(422, "Query is empty")
    out = system.search_full(p.tenant_id, q, user_id=p.user_id if use_user else None,
                             profile_name="personal_search" if use_user else "search", top_k=top_k,
                             topic_filter={topic_id} if topic_id else None, rerank=rerank, log=True)
    out["personalized"] = use_user
    if q.strip():
        try:
            system.record_event(p.tenant_id, p.user_id, "search_query", None, query=q.strip())
        except Exception:  # noqa: BLE001
            pass
    return out


class EventBody(BaseModel):
    document_id: str
    event_type: str = Field(pattern="^(view|click|long_dwell|like|save|share|hide|not_interested|quick_bounce)$")


@app.post("/api/events")
def event(b: EventBody, p: auth.Principal = Depends(current)):
    if b.document_id not in system.get_tenant(p.tenant_id).documents:
        raise HTTPException(404, "Unknown document")
    system.record_event(p.tenant_id, p.user_id, b.event_type, b.document_id)
    return {"ok": True, "profile": system.user_overview(p.tenant_id, p.user_id)}


@app.get("/api/feed")
def feed(top_k: int = Query(10, ge=1, le=30), p: auth.Principal = Depends(current)):
    out = system.feed(p.tenant_id, p.user_id, top_k)
    out["profile"] = system.user_overview(p.tenant_id, p.user_id)
    return out


@app.delete("/api/me/history")
def forget_me(p: auth.Principal = Depends(current)):
    """Right to be forgotten: delete this user's events + profile."""
    system.delete_user(p.tenant_id, p.user_id)
    return {"ok": True}


# -------------------------------------------------------------- documents
class IngestBody(BaseModel):
    title: str = Field("", max_length=300)
    text: str = Field(..., max_length=400_000)


def _ingest_view(res, started: float) -> dict:
    d = res.document
    status = "duplicate" if d.duplicate_of else ("updated" if res.replaced else "accepted")
    tenant_topics = [{"topic_id": t, "label": system.get_tenant(d.tenant_id).topic_model.label_of(t), "weight": round(w, 3)}
                     for t, w in sorted(d.topic_weights.items(), key=lambda x: -x[1])[:4]]
    return {"status": status, "document_id": d.id, "title": d.title, "duplicate_of": d.duplicate_of,
            "duplicate_score": d.duplicate_score, "n_chunks": len(d.chunk_ids), "n_sentences": d.n_sentences,
            "n_tokens": d.n_tokens, "topics": tenant_topics, "is_outlier": d.is_outlier,
            "topic_confidence": round(d.topic_confidence, 3), "warnings": res.warnings, "similar_to": res.similar_to,
            "seconds": round(time.time() - started, 2), "timings": {k: round(v, 3) for k, v in res.seconds.items()}}


@app.post("/api/documents")
def ingest(b: IngestBody, p: auth.Principal = Depends(current)):
    t0 = time.time()
    res = system.ingest_document(p.tenant_id, b.text, title=b.title.strip(), author_user_id=p.user_id, source="user")
    return _ingest_view(res, t0)


@app.post("/api/documents/upload")
async def ingest_upload(file: UploadFile = File(...), title: str = Form(""), p: auth.Principal = Depends(current)):
    raw = (await file.read())[:2_000_000]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    t0 = time.time()
    res = system.ingest_document(p.tenant_id, text, title=title.strip() or Path(file.filename or "upload").stem,
                                 author_user_id=p.user_id, source="upload")
    return _ingest_view(res, t0)


@app.get("/api/documents")
def list_documents(offset: int = 0, limit: int = Query(20, le=100), q: str = "", p: auth.Principal = Depends(current)):
    t = system.get_tenant(p.tenant_id)
    docs = [d for d in t.documents.values() if d.duplicate_of is None]
    if q:
        ql = q.lower()
        docs = [d for d in docs if ql in d.title.lower()]
    docs.sort(key=lambda d: -d.created_at)
    return {"total": len(docs), "items": [
        {"document_id": d.id, "title": d.title, "created_at": d.created_at, "source": d.metadata.get("source"),
         "topics": system._topic_labels(t, d.topic_weights, 2), "is_outlier": d.is_outlier, "n_chunks": len(d.chunk_ids)}
        for d in docs[offset: offset + limit]]}


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str, p: auth.Principal = Depends(current)):
    d = system.document_detail(p.tenant_id, doc_id)
    if d is None:
        raise HTTPException(404, "Document not found")
    d["related"] = system.related_documents(p.tenant_id, doc_id, 6)
    return d


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, p: auth.Principal = Depends(admin)):
    return system.delete_document(p.tenant_id, doc_id)


# ------------------------------------------------------------ demo samples
@app.get("/api/demo/samples")
def demo_samples(p: auth.Principal = Depends(current)):
    t = system.get_tenant(p.tenant_id)
    out = []
    for h in _holdout:
        ext = h.get("external_id") or f"demo:{h['holdout_id']}"
        doc = t.documents.get(t.external_ids.get(ext, ""))
        out.append({"id": h["holdout_id"], "kind": h["kind"], "title": h["title"], "expect": h["expect"],
                    "preview": h["text"][:220], "chars": len(h["text"]), "ingested": doc is not None,
                    "document_id": doc.id if doc else None, "areas": h.get("areas", [])})
    return {"items": out}


@app.post("/api/demo/samples/{hid}/ingest")
def ingest_sample(hid: str, p: auth.Principal = Depends(current)):
    h = next((x for x in _holdout if x["holdout_id"] == hid), None)
    if h is None:
        raise HTTPException(404, "Unknown sample")
    t0 = time.time()
    try:
        res = system.ingest_document(p.tenant_id, h["text"], title=h["title"], created_at=h.get("created_at"),
                                     external_id=h.get("external_id") or f"demo:{hid}", source=h.get("source", "demo"),
                                     author_user_id=p.user_id)
    except IngestError as e:
        return {"status": "rejected", "code": e.code, "message": e.message, "title": h["title"], "expect": h["expect"]}
    return {**_ingest_view(res, t0), "expect": h["expect"]}


@app.post("/api/demo/samples/{hid}/remove")
def remove_sample(hid: str, p: auth.Principal = Depends(admin)):
    t = system.get_tenant(p.tenant_id)
    h = next((x for x in _holdout if x["holdout_id"] == hid), None)
    if h is None:
        raise HTTPException(404, "Unknown sample")
    did = t.external_ids.get(h.get("external_id") or f"demo:{hid}")
    return system.delete_document(p.tenant_id, did) if did else {"deleted": False}


# ------------------------------------------------------------------ topics
@app.get("/api/topics")
def topics(p: auth.Principal = Depends(current)):
    return {"themes": system.topic_overview(p.tenant_id)}


@app.get("/api/topics/{topic_id}/documents")
def topic_docs(topic_id: str, limit: int = Query(20, le=50), p: auth.Principal = Depends(current)):
    return {"items": system.topic_documents(p.tenant_id, topic_id, limit)}


# ---------------------------------------------------------------- insights
@app.get("/api/insights/overview")
def overview(p: auth.Principal = Depends(current)):
    return {"stats": system.tenant_stats(p.tenant_id), "boot": _boot, "refit": system.refit_status(p.tenant_id),
            "users": store.list_users(p.tenant_id) if p.is_admin else None}


@app.get("/api/insights/analysis")
def analysis_list(p: auth.Principal = Depends(current)):
    return {"names": store.list_analysis()}


@app.get("/api/insights/analysis/{name}")
def analysis(name: str, p: auth.Principal = Depends(current)):
    r = store.get_analysis(name)
    if r is None:
        raise HTTPException(404, "No such analysis")
    return r


@app.post("/api/admin/refit")
def refit(p: auth.Principal = Depends(admin)):
    global _refit_thread
    if _refit_thread is not None and _refit_thread.is_alive():
        return {"started": False, "reason": "already running"}
    _refit_thread = threading.Thread(target=system.refit_topics, args=(p.tenant_id,), daemon=True)
    _refit_thread.start()
    return {"started": True}


# ------------------------------------------------------------------ static
if DIST.exists():
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = (DIST / path).resolve()
        if path and f.is_file() and DIST in f.parents:
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
