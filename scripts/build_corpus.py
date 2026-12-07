"""Build the demo dataset from the fetched pool (data/corpus/*.jsonl).

Outputs (all under data/demo/):
  corpus.jsonl    documents that get INGESTED into the demo tenant (~1.15k)
  holdout.jsonl   documents that are deliberately NOT ingested: the live demo
                  uses them to show ingestion, de-duplication, topic routing,
                  rejection of bad input, etc. Each carries `kind` + `expect`.
  users.json      demo accounts (1 admin + 11 personas + 1 cold-start user)
  events.jsonl    ~600 historic interaction events (referencing external_id)
  manifest.json   sizes, per-area counts, seeds -- documented in docs/02

Everything is deterministic (fixed seed). The remaining arXiv pool is *not*
in the demo tenant; it is the substrate of the scaling study.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from taxonomy import AREAS  # noqa: E402

SEED = 20260601
PER_AREA_ARXIV = 84          # 12 areas x 84 = 1008 research abstracts (14 per month per area)
FRESH_PER_AREA = 5           # held-out, in-domain, never ingested
CROSS_FIELD = 8              # held-out papers that genuinely span 2 areas
REF_NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)   # "today" for the demo's event history

PERSONAS = [
    # username, display, areas (primary first), blurb
    ("alice", "Alice Rao", ["nlp", "ml"], "NLP researcher"),
    ("bruno", "Bruno Costa", ["cv", "robotics"], "Computer-vision engineer"),
    ("chen", "Chen Wei", ["robotics", "ml"], "Roboticist"),
    ("dana", "Dana Okafor", ["security", "systems"], "Security engineer"),
    ("emre", "Emre Kaya", ["systems", "security"], "Infrastructure / distributed systems"),
    ("farah", "Farah Haddad", ["quantum", "condmat"], "Quantum physicist"),
    ("gita", "Gita Menon", ["astro", "condmat"], "Astrophysicist"),
    ("hiro", "Hiro Tanaka", ["genomics", "neuro"], "Bioinformatician"),
    ("ines", "Ines Duarte", ["neuro", "ml"], "Computational neuroscientist"),
    ("jonas", "Jonas Weber", ["econ", "ml"], "Quant economist"),
    ("kira", "Kira Petrova", ["ml", "nlp", "cv"], "ML generalist"),
]
COLD_USER = ("leo", "Leo Martin", [], "New visitor (cold start: no history yet)")
ADMIN = ("admin", "Admin", [], "Tenant administrator")


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def iso_to_epoch(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


# ----------------------------------------------------------------- selection

def pick_arxiv(pool: list[dict], rng: random.Random):
    by_area_month: dict[tuple, list[dict]] = defaultdict(list)
    for r in pool:
        if 500 <= len(r["abstract"]) <= 2600:
            by_area_month[(r["query_area"], r["published"][:7])].append(r)
    months = sorted({m for _, m in by_area_month})
    per_month = PER_AREA_ARXIV // len(months)
    chosen, fresh, left = [], [], []
    for area in AREAS:
        for m in months:
            cands = by_area_month[(area, m)][:]
            rng.shuffle(cands)
            chosen += cands[:per_month]
            left += cands[per_month:]
    used = {r["id"] for r in chosen}
    # fresh held-out: per area, newest-looking spread across months
    by_area = defaultdict(list)
    for r in left:
        by_area[r["query_area"]].append(r)
    for area in AREAS:
        rng.shuffle(by_area[area])
        fresh += by_area[area][:FRESH_PER_AREA]
    used |= {r["id"] for r in fresh}
    # cross-field: genuinely two areas by arXiv category cross-listing
    cross_cands = [r for r in left if r["id"] not in used and len(r["areas"]) >= 2]
    rng.shuffle(cross_cands)
    cross, seen_pairs = [], Counter()
    for r in cross_cands:
        pair = tuple(sorted(r["areas"][:2]))
        if seen_pairs[pair] >= 1:
            continue
        seen_pairs[pair] += 1
        cross.append(r)
        if len(cross) == CROSS_FIELD:
            break
    used |= {r["id"] for r in cross}
    return chosen, fresh, cross, used


def arxiv_doc(r: dict) -> dict:
    return {"external_id": f"arxiv:{r['id']}", "title": r["title"], "text": r["abstract"], "source": "arxiv",
            "created_at": iso_to_epoch(r["published"]), "areas": r["areas"] or [r["query_area"]],
            "primary_area": r["query_area"], "authors": r["authors"], "categories": r["categories"]}


def wiki_doc(r: dict) -> dict:
    return {"external_id": f"wiki:{r['title']}", "title": r["title"], "text": r["text"], "source": "wikipedia",
            "created_at": iso_to_epoch("2026-02-01T00:00:00Z"), "areas": [r["area"]], "primary_area": r["area"],
            "url": r.get("url", "")}


# ------------------------------------------------------------ crafted holdout

def crafted_holdout(corpus: list[dict], rng: random.Random) -> list[dict]:
    src = next(d for d in corpus if d["primary_area"] == "ml" and d["source"] == "arxiv")
    sents = [s.strip() for s in src["text"].replace("?", ".").split(". ") if s.strip()]
    near = ". ".join(sents[:-1]).strip()
    near = near.replace("We ", "Here we ").replace("we ", "here we ")
    near = (near + ". [Repost] This is a lightly edited repost of an earlier article.").upper().replace("[REPOST]", "[repost]")
    out = [
        {"kind": "exact_duplicate", "title": src["title"] + " (copy)", "text": src["text"],
         "expect": f"Rejected as an exact duplicate of '{src['title']}' (linked, not embedded or indexed twice).",
         "dup_of": src["external_id"]},
        {"kind": "near_duplicate", "title": src["title"] + " - repost", "text": near,
         "expect": "Detected as a near-duplicate (MinHash + embedding cosine), linked to the original instead of "
                   "polluting results with a second copy.", "dup_of": src["external_id"]},
        {"kind": "short_note", "title": "Quick note: reproducibility checklist", "primary_area": "ml",
         "text": "Before submitting a machine learning paper, fix the random seeds, report the variance across "
                 "runs, release the training configuration and make sure the test set was never used for model "
                 "selection. Reviewers increasingly ask for all four.",
         "expect": "Accepted as a single short chunk (about 40 tokens). It is generic meta-text about ML practice, so its topic confidence is low and it may be flagged 'outside known topics': short generic notes are the hard case for topic assignment."},
        {"kind": "outlier", "title": "Grandma's sourdough starter", "text":
         "To start a sourdough starter, mix equal parts of whole wheat flour and lukewarm water in a glass jar and "
         "leave it loosely covered on the counter. Each day discard half of the mixture and feed it with fresh flour "
         "and water. After about a week the starter should double in size within a few hours of feeding and smell "
         "pleasantly tangy. Bake with it at the peak of its rise, shaping the dough gently to keep the air bubbles.",
         "expect": "Accepted but flagged 'outside known topics' (outlier). It is still searchable on its own subject (try 'sourdough starter'), does not surface for research queries, and is never recommended in anyone's feed."},
        {"kind": "messy_html", "title": "Lab blog: why attention became everything", "text":
         "<div class='post'><h2>Why attention won</h2><p>Self&nbsp;attention lets every token look at every other token, "
         "so long-range dependencies are one hop away. Visit <a href='https://example.org/blog'>our blog</a> or "
         "https://example.org/subscribe now!!! \U0001F680\U0001F680</p><script>track('visit')</script>"
         "<h2>Cost</h2><p>The price is quadratic compute in sequence length, which is why efficient variants such as "
         "sparse and linear attention keep appearing in new language models.</p></div>",
         "primary_area": "nlp",
         "expect": 'HTML tags, the script block, links, entities and emoji are stripped; the two <h2> headings become sections; it lands in a transformer/attention topic.'},
        {"kind": "non_english", "title": "Aprendizaje automático", "text":
         "El aprendizaje automático es una rama de la inteligencia artificial que permite a las computadoras aprender "
         "patrones a partir de datos sin ser programadas explícitamente para cada tarea. Los modelos se entrenan con "
         "ejemplos y luego se evalúan con datos nuevos para medir su capacidad de generalizar.",
         "expect": "Rejected with a clear message: the shared encoder is English-only, so other languages would pollute the topic space."},
        {"kind": "too_short", "title": "hi", "text": "hello there",
         "expect": "Rejected: not enough content to embed meaningfully."},
        {"kind": "empty", "title": "empty", "text": "   \n\n  ",
         "expect": "Rejected: empty document."},
    ]
    return out


# ------------------------------------------------------------------- events

def make_events(corpus: list[dict], rng: random.Random) -> list[dict]:
    by_area: dict[str, list[dict]] = defaultdict(list)
    for d in corpus:
        for a in d["areas"][:2]:
            by_area[a].append(d)
    now = REF_NOW.timestamp()
    events: list[dict] = []
    for uname, _, areas, _ in PERSONAS:
        n = rng.randint(38, 56)
        weights = [3.0, 1.6, 1.0][: len(areas)]
        liked_docs: list[dict] = []
        for _ in range(n):
            ts = now - rng.random() * 45 * 86400
            if rng.random() < 0.80:                       # on-persona
                area = rng.choices(areas, weights=weights)[0]
                doc = rng.choice(by_area[area])
                et = rng.choices(["view", "click", "long_dwell", "like", "save", "share", "quick_bounce"],
                                 [30, 20, 18, 12, 10, 2, 8])[0]
            else:                                          # wandering / off-persona
                doc = rng.choice(corpus)
                et = rng.choices(["view", "quick_bounce", "click", "not_interested", "hide"], [40, 30, 15, 8, 7])[0]
            events.append({"user": uname, "external_id": doc["external_id"], "event_type": et, "ts": ts})
            if et in ("like", "save"):
                liked_docs.append(doc)
        # a few searches that match the persona's own words
        for _ in range(rng.randint(3, 6)):
            doc = rng.choice(by_area[areas[0]])
            words = doc["title"].split()
            q = " ".join(words[: min(len(words), rng.randint(3, 5))]).strip(":,.")
            events.append({"user": uname, "external_id": None, "event_type": "search_query", "query": q,
                           "ts": now - rng.random() * 45 * 86400})
    events.sort(key=lambda e: e["ts"])
    return events


def main() -> None:
    rng = random.Random(SEED)
    pool = load(ROOT / "data/corpus/arxiv_pool.jsonl")
    wiki = load(ROOT / "data/corpus/wiki.jsonl")

    chosen, fresh, cross, used_ids = pick_arxiv(pool, rng)

    # wikipedia: hold one article per area out for the "long article" demo
    wiki_by_area = defaultdict(list)
    for w in wiki:
        wiki_by_area[w["area"]].append(w)
    wiki_corpus, wiki_hold = [], []
    for area, items in wiki_by_area.items():
        items = sorted(items, key=lambda x: x["title"])
        rng.shuffle(items)
        if len(items) >= 4:
            wiki_hold.append(items[0])
            wiki_corpus += items[1:]
        else:
            wiki_corpus += items

    corpus = [arxiv_doc(r) for r in chosen] + [wiki_doc(w) for w in wiki_corpus]
    rng.shuffle(corpus)

    holdout: list[dict] = []
    for r in fresh:
        d = arxiv_doc(r)
        d.update(kind="fresh_in_domain", expect=(
            f"Ingested; arXiv area: {AREAS[r['query_area']]['label']}. Its leading topic should read as that subject — true for roughly "
            "7 in 10 fresh papers (topic level) and 3 in 4 (theme level), so a miss is possible and is a topic-granularity effect."))
        holdout.append(d)
    for r in cross:
        d = arxiv_doc(r)
        names = " + ".join(AREAS[a]["label"] for a in d["areas"][:2])
        d.update(kind="cross_field", expect=(
            f"Ingested with several topic weights rather than one hard label (arXiv areas: {names}). The second area is visible "
            "among the top-3 topics only for some papers, so show the highlighted ones in docs/06."))
        holdout.append(d)
    for w in wiki_hold:
        d = wiki_doc(w)
        d.update(kind="long_article", expect="Sectioned long article: split at headings into many chunks; each chunk "
                                              "is independently searchable and carries its section path.")
        holdout.append(d)
    holdout += crafted_holdout(corpus, rng)
    for i, h in enumerate(holdout):
        h["holdout_id"] = f"h{i:03d}"
        h.setdefault("source", "demo")
        h.setdefault("areas", [h["primary_area"]] if h.get("primary_area") else [])

    users = [{"username": ADMIN[0], "display_name": ADMIN[1], "role": "admin", "persona": ADMIN[3], "areas": []}]
    users += [{"username": u, "display_name": n, "role": "member", "persona": p, "areas": a} for u, n, a, p in PERSONAS]
    users.append({"username": COLD_USER[0], "display_name": COLD_USER[1], "role": "member", "persona": COLD_USER[3], "areas": []})

    events = make_events(corpus, rng)

    out = ROOT / "data" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("corpus", corpus), ("holdout", holdout), ("events", events)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "users.json").write_text(json.dumps(users, indent=2))

    lens = sorted(len(d["text"]) for d in corpus)
    manifest = {
        "seed": SEED, "tenant": "nexio-hub", "ref_now": REF_NOW.isoformat(),
        "corpus_docs": len(corpus), "arxiv_docs": len(chosen), "wiki_docs": len(wiki_corpus),
        "holdout_docs": len(holdout), "holdout_by_kind": dict(Counter(h["kind"] for h in holdout)),
        "events": len(events), "events_by_type": dict(Counter(e["event_type"] for e in events)),
        "users": len(users), "pool_total_arxiv": len(pool), "pool_unused_arxiv": len(pool) - len(used_ids),
        "per_area_primary": dict(Counter(d["primary_area"] for d in corpus)),
        "text_chars": {"min": lens[0], "median": lens[len(lens) // 2], "p90": lens[int(len(lens) * .9)], "max": lens[-1]},
        "months": dict(sorted(Counter(datetime.fromtimestamp(d["created_at"], tz=timezone.utc).strftime("%Y-%m")
                                      for d in corpus).items())),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    json.dump(sorted(used_ids), open(out / "pool_used_ids.json", "w"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
