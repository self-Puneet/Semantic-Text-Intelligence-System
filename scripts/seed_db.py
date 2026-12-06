"""Seed Postgres with the demo tenant: users (bcrypt), ~1.15k documents (chunks, sentences,
embeddings), fitted topics, and the historic interaction events -> user profiles.

    python scripts/seed_db.py [--dsn ...] [--limit N] [--reset]

Idempotent with --reset (wipes the tenant's content, keeps/overwrites its users).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sti.auth import hash_password  # noqa: E402
from sti.config import SystemConfig  # noqa: E402
from sti.models import IngestError  # noqa: E402
from sti.pipeline import System  # noqa: E402
from sti.store import PgStore  # noqa: E402

TENANT = "nexio-hub"
DEMO = ROOT / "data" / "demo"
DEFAULT_DSN = os.environ.get("STI_DATABASE_URL", "postgresql://sti:sti_dev_pw@localhost/sti")


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--password", default=os.environ.get("STI_DEMO_PASSWORD", "demo1234"))
    args = ap.parse_args()

    cfg = SystemConfig()
    store = PgStore(args.dsn)
    store.init_schema()
    store.ensure_tenant(TENANT, "Nexio Research Hub", embedding_model=cfg.embedding.model_name)
    if args.reset:
        store.reset_tenant_data(TENANT)

    pw_hash = hash_password(args.password)   # one hash reused: all demo accounts share the demo password
    users = json.loads((DEMO / "users.json").read_text())
    for u in users:
        store.create_user(f"u-{u['username']}", TENANT, u["username"], u["display_name"], pw_hash,
                          role=u["role"], persona=u["persona"])
    print(f"users: {len(users)}", flush=True)

    system = System(cfg, store=store)
    system.load_from_store()
    docs = read_jsonl(DEMO / "corpus.jsonl")
    if args.limit:
        docs = docs[: args.limit]
    t0 = time.time()
    n_ok = n_dup = n_fail = 0
    for i, d in enumerate(docs, 1):
        try:
            r = system.ingest_document(TENANT, d["text"], title=d["title"], created_at=d["created_at"],
                                       external_id=d["external_id"], source=d["source"],
                                       metadata={"areas": d["areas"], "primary_area": d["primary_area"]})
            n_dup += 1 if r.document.duplicate_of else 0
            n_ok += 0 if r.document.duplicate_of else 1
        except IngestError as e:
            n_fail += 1
            print(f"  skip {d['external_id']}: {e.code}", flush=True)
        if i % 100 == 0:
            print(f"  ingested {i}/{len(docs)}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"documents: ok={n_ok} duplicate={n_dup} rejected={n_fail} in {time.time()-t0:.0f}s", flush=True)

    t1 = time.time()
    status = system.refit_topics(TENANT)
    print("topics:", json.dumps({k: v for k, v in status.items() if k != "topics"})[:400], f"({time.time()-t1:.0f}s)", flush=True)

    tenant = system.get_tenant(TENANT)
    ext2doc = tenant.external_ids
    rows, miss = [], 0
    for e in read_jsonl(DEMO / "events.jsonl"):
        if e["external_id"] is not None and e["external_id"] not in ext2doc:
            miss += 1
            continue
        rows.append((TENANT, f"u-{e['user']}", ext2doc.get(e["external_id"]), e["event_type"], e.get("query"), e["ts"]))
    store.append_events_bulk(rows)
    n = system.rebuild_profiles(TENANT)
    print(f"events: {len(rows)} stored ({miss} skipped), profiles rebuilt: {n}", flush=True)
    print(json.dumps(system.tenant_stats(TENANT), default=str)[:600], flush=True)


if __name__ == "__main__":
    main()
