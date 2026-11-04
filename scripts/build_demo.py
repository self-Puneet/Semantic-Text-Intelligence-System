"""Builds the 2-tenant demo: one tenant of long-form documents, one of
short-form documents, each with ~10 simulated users who author documents
and generate realistic engagement events (so their personalization
profiles are real, not placeholders). Persists the result via
sti.persistence so the API doesn't need to redo this (minutes of real
embedding-model inference) on every restart.

Tenant design
-------------
"newsdesk"      -- ~1000 20-Newsgroups posts (cleaned of headers/quotes/
                   signatures, same as before), genuinely long documents
                   (some run several thousand tokens). 10 users, 2 per
                   category-group persona (comp/rec/sci/talk/misc).
"reviewstream"  -- ~1000 Amazon reviews across 4 product categories,
                   genuinely short documents (most trigger the tab-1
                   short-text single-chunk rule). 10 users, 2-3 per
                   category persona.

Both datasets were already downloaded locally for the earlier 14-tenant
demo (data/raw/20newsgroups, data/raw/amazon_reviews_2023); this script
reuses them rather than fetching anything new.

Tenant isolation is structural, not a property of this script: every
ingested document, event and user lives under its own tenant_id in
System.tenants, and nothing here (or in the pipeline) ever reads across
tenant_id keys.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sti.pipeline import System  # noqa: E402
from sti.personalization import now_epoch  # noqa: E402
from sti.persistence import save_tenants  # noqa: E402

from load_datasets import _clean_newsgroup_text  # noqa: E402

DATA_ROOT = ROOT / "data" / "raw"
DEMO_PICKLE_PATH = ROOT / "data" / "demo_system.pkl"

RNG_SEED = 20261004

# ---------------------------------------------------------------------
# newsdesk tenant: persona -> (display label, newsgroup categories)
# ---------------------------------------------------------------------
NEWSDESK_PERSONAS = {
    "comp": ("Computing", ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware",
                            "comp.sys.mac.hardware", "comp.windows.x"]),
    "rec": ("Recreation & Sports", ["rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey"]),
    "sci": ("Science", ["sci.crypt", "sci.electronics", "sci.med", "sci.space"]),
    "talk": ("Politics & Religion", ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc",
                                      "talk.religion.misc", "alt.atheism", "soc.religion.christian"]),
    "misc": ("Marketplace", ["misc.forsale"]),
}
NEWSDESK_DOCS_PER_PERSONA_GROUP = 200  # 5 groups x 200 = 1000
NEWSDESK_USERS_PER_GROUP = 2
NEWSDESK_MAX_CHARS = 6000  # bounds worst-case embedding cost on very long FAQ-style posts

# ---------------------------------------------------------------------
# reviewstream tenant: category -> (display label, number of users)
# ---------------------------------------------------------------------
REVIEWSTREAM_CATEGORIES = {
    "All_Beauty": ("Beauty Shopper", 3),
    "Software": ("Software Buyer", 3),
    "Musical_Instruments": ("Musician", 2),
    "Office_Products": ("Office Shopper", 2),
}
REVIEWSTREAM_DOCS_PER_CATEGORY = 250  # 4 categories x 250 = 1000

EVENT_TYPE_WEIGHTS = [
    ("view", 0.30), ("click", 0.25), ("save", 0.18), ("long_dwell", 0.15),
    ("like", 0.08), ("hide", 0.03), ("not_interested", 0.01),
]
EVENTS_PER_USER = 28
OWN_PERSONA_EVENT_SHARE = 0.7  # rest explores other personas in the same tenant


def _weighted_choice(rng: random.Random, weighted: list[tuple[str, float]]) -> str:
    total = sum(w for _, w in weighted)
    r = rng.uniform(0, total)
    upto = 0.0
    for value, w in weighted:
        upto += w
        if upto >= r:
            return value
    return weighted[-1][0]


def build_newsdesk_records(rng: random.Random) -> list[dict]:
    """Returns dicts: {text, author_user_id, author_display_name, persona, metadata}."""
    base = DATA_ROOT / "20newsgroups" / "20news-18828"
    records = []
    for persona_key, (label, categories) in NEWSDESK_PERSONAS.items():
        users = [
            (f"newsdesk-{persona_key}-{i}", f"{label} Reader {chr(65 + i)}")
            for i in range(NEWSDESK_USERS_PER_GROUP)
        ]
        # Pool files from every category in this persona group, round-robin
        # across categories so a persona isn't dominated by just one.
        per_category_files = []
        for cat in categories:
            cat_dir = base / cat
            if cat_dir.exists():
                per_category_files.append((cat, sorted(cat_dir.iterdir())))
        pooled = []
        idx = 0
        while len(pooled) < NEWSDESK_DOCS_PER_PERSONA_GROUP:
            progressed = False
            for cat, files in per_category_files:
                if idx < len(files):
                    pooled.append((cat, files[idx]))
                    progressed = True
                    if len(pooled) >= NEWSDESK_DOCS_PER_PERSONA_GROUP:
                        break
            if not progressed:
                break
            idx += 1

        for i, (cat, f) in enumerate(pooled):
            try:
                raw_text = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            text = _clean_newsgroup_text(raw_text)
            if not text:
                continue
            if len(text) > NEWSDESK_MAX_CHARS:
                text = text[:NEWSDESK_MAX_CHARS].rsplit(" ", 1)[0]
            author_user_id, author_display_name = users[i % len(users)]
            records.append(
                {
                    "text": text,
                    "author_user_id": author_user_id,
                    "author_display_name": author_display_name,
                    "persona": persona_key,
                    "metadata_extra": {"source": "20newsgroups", "category": cat},
                }
            )
    return records


def build_reviewstream_records(rng: random.Random) -> list[dict]:
    base = DATA_ROOT / "amazon_reviews_2023"
    records = []
    for category, (label, n_users) in REVIEWSTREAM_CATEGORIES.items():
        users = [(f"reviewstream-{category.lower()}-{i}", f"{label} {chr(65 + i)}") for i in range(n_users)]
        path = base / f"reviews_{category}.jsonl"
        if not path.exists():
            continue
        count = 0
        with open(path) as f:
            for i, line in enumerate(f):
                if count >= REVIEWSTREAM_DOCS_PER_CATEGORY:
                    break
                record = json.loads(line)
                text = (record.get("title", "") + ". " + record.get("text", "")).strip()
                if not text or text == ".":
                    continue
                author_user_id, author_display_name = users[count % len(users)]
                records.append(
                    {
                        "text": text,
                        "author_user_id": author_user_id,
                        "author_display_name": author_display_name,
                        "persona": category,
                        "metadata_extra": {
                            "source": "amazon_reviews_2023",
                            "category": category,
                            "rating": record.get("rating"),
                        },
                    }
                )
                count += 1
    return records


def _ingest_tenant(system: System, tenant_id: str, records: list[dict], rng: random.Random, verbose: bool) -> None:
    now = now_epoch()
    for i, rec in enumerate(records):
        created_at = now - rng.uniform(0, 60 * 86400)  # spread over the last ~60 days
        metadata = dict(rec["metadata_extra"])
        metadata.update(
            {
                "author_user_id": rec["author_user_id"],
                "author_display_name": rec["author_display_name"],
                "persona": rec["persona"],
                "created_at": created_at,
            }
        )
        system.ingest_document(tenant_id, rec["text"], doc_id=f"{tenant_id}-doc-{i}", metadata=metadata)
        if verbose and (i + 1) % 100 == 0:
            print(f"  [{tenant_id}] ingested {i + 1}/{len(records)}")


def _simulate_events(system: System, tenant_id: str, user_personas: dict[str, str], rng: random.Random, verbose: bool) -> None:
    tenant = system.get_tenant(tenant_id)
    docs_by_persona: dict[str, list[str]] = {}
    for doc in tenant.documents.values():
        docs_by_persona.setdefault(doc.metadata.get("persona"), []).append(doc.id)
    all_doc_ids = list(tenant.documents.keys())
    now = now_epoch()

    for user_id, persona in user_personas.items():
        own_pool = docs_by_persona.get(persona, [])
        planned = []
        for _ in range(EVENTS_PER_USER):
            if own_pool and rng.random() < OWN_PERSONA_EVENT_SHARE:
                doc_id = rng.choice(own_pool)
            else:
                doc_id = rng.choice(all_doc_ids)
            event_type = _weighted_choice(rng, EVENT_TYPE_WEIGHTS)
            event_time = now - rng.uniform(0, 45 * 86400)
            planned.append((event_time, event_type, doc_id))
        # Apply oldest-first: decay (session and long-term) is only
        # meaningful forward in time, and a user's *latest* behaviour
        # should be what their current profile reflects, same as a real
        # event stream processed in arrival order.
        planned.sort(key=lambda e: e[0])
        for event_time, event_type, doc_id in planned:
            system.record_event(tenant_id, user_id, event_type, doc_id, now=event_time)
        if verbose:
            print(f"  [{tenant_id}] simulated {EVENTS_PER_USER} events for {user_id} ({persona})")


def build_two_tenant_demo(system: System, verbose: bool = True) -> dict:
    rng = random.Random(RNG_SEED)
    stats = {"tenants": {}}
    t0 = time.time()

    if verbose:
        print("Building newsdesk (long-form) tenant...")
    newsdesk_records = build_newsdesk_records(rng)
    _ingest_tenant(system, "newsdesk", newsdesk_records, rng, verbose)
    system.refit_topics("newsdesk")
    newsdesk_personas = {
        f"newsdesk-{persona_key}-{i}": persona_key
        for persona_key in NEWSDESK_PERSONAS
        for i in range(NEWSDESK_USERS_PER_GROUP)
    }
    _simulate_events(system, "newsdesk", newsdesk_personas, rng, verbose)
    stats["tenants"]["newsdesk"] = len(newsdesk_records)

    if verbose:
        print("Building reviewstream (short-form) tenant...")
    reviewstream_records = build_reviewstream_records(rng)
    _ingest_tenant(system, "reviewstream", reviewstream_records, rng, verbose)
    system.refit_topics("reviewstream")
    reviewstream_personas = {
        f"reviewstream-{cat.lower()}-{i}": cat
        for cat, (_, n_users) in REVIEWSTREAM_CATEGORIES.items()
        for i in range(n_users)
    }
    _simulate_events(system, "reviewstream", reviewstream_personas, rng, verbose)
    stats["tenants"]["reviewstream"] = len(reviewstream_records)

    stats["seconds"] = time.time() - t0
    return stats


if __name__ == "__main__":
    system = System()
    stats = build_two_tenant_demo(system)
    save_tenants(system.tenants, DEMO_PICKLE_PATH)
    print(json.dumps({"seconds": round(stats["seconds"], 1), "tenants": stats["tenants"]}, indent=2))
    print(f"Saved to {DEMO_PICKLE_PATH}")
