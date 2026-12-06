"""Evaluation harness for the core AI. Runs against the SEEDED Postgres tenant (so it tests the
real persisted system) plus small in-memory builds for the ablations that need re-ingestion.

    python scripts/evaluate.py [--quick] [--out data/results/eval.json]

Experiments (names follow the architecture doc's E-series where applicable; every metric is
defined in docs/03_metrics.md):
  E1  known-item retrieval   (title / abstract-sentence / wiki-passage -> its document)
  E2  topical retrieval      (hand-written queries; ground truth = arXiv categories)
  E3  topic model quality    (NMI / ARI / purity vs the arXiv-category areas; soft-topic checks)
  E4  retrieval ablations    (dense | lexical | hybrid | +rerank | normalisation | MMR)
  E5  re-ingest ablations    (contextual header, chunk budget, encoder)
  E6  personalisation        (feed precision vs baselines; search shift; cold start; hard rules)
  E7  robustness             (typos, stop-words, other language, very long/short queries, empty)
  E8  latency                (per-stage p50/p95)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sti.config import SystemConfig  # noqa: E402
from sti.models import IngestError  # noqa: E402
from sti.pipeline import System  # noqa: E402
from sti.store import PgStore  # noqa: E402
from taxonomy import AREAS  # noqa: E402

TENANT = "nexio-hub"
DSN = os.environ.get("STI_DATABASE_URL", "postgresql://sti:sti_dev_pw@localhost/sti")
DEMO = ROOT / "data" / "demo"

# --- hand-written topical queries (3 per area) + cross-area queries -----------------------------
QUERIES = {
    "nlp": ["large language models for machine translation", "named entity recognition and text classification",
            "how do transformers handle long documents"],
    "cv": ["object detection in images", "video understanding and action recognition",
           "image segmentation with deep networks"],
    "ml": ["generalization of neural networks and optimization", "reinforcement learning policy gradient methods",
           "federated learning privacy"],
    "robotics": ["robot manipulation and grasping", "autonomous navigation and motion planning for robots",
                 "learning control policies for legged locomotion"],
    "security": ["adversarial attacks and defenses", "malware and vulnerability detection",
                 "privacy and encryption protocols"],
    "systems": ["distributed systems consensus and fault tolerance", "GPU scheduling and cluster resource management",
                "database query processing performance"],
    "quantum": ["quantum error correction with qubits", "variational quantum algorithms", "quantum entanglement and measurement"],
    "condmat": ["superconductivity and topological phases", "magnetism and spin systems in materials",
                "two-dimensional materials electronic properties"],
    "astro": ["dark matter and galaxy formation", "exoplanet atmospheres and detection", "gravitational waves from black hole mergers"],
    "genomics": ["gene expression and single-cell sequencing", "protein structure and function prediction",
                 "genome-wide association and variant calling"],
    "neuro": ["brain activity and neural recordings", "cognitive models of memory and learning in the brain",
              "fMRI and functional connectivity"],
    "econ": ["causal inference for treatment effects", "auction and market design", "macroeconomic forecasting with machine learning"],
}
CROSS_QUERIES = [
    ("protein language models for genomics", {"nlp", "genomics", "ml"}),
    ("machine learning for quantum many-body physics", {"ml", "quantum", "condmat"}),
    ("reinforcement learning for robot control", {"ml", "robotics"}),
    ("vision-language models for robots", {"cv", "nlp", "robotics"}),
    ("deep learning for neural decoding of brain signals", {"ml", "neuro"}),
    ("adversarial robustness of image classifiers", {"security", "cv", "ml"}),
    ("neural networks for galaxy images and astronomical surveys", {"astro", "cv", "ml"}),
    ("language models for economics and financial text", {"nlp", "econ"}),
]
AMBIGUOUS = ["attention", "network", "model training", "optimization", "learning from data", "scaling", "graph", "efficient inference"]

ROBUST = [
    ("typo", "quantun error corection with superconducing qubits"),
    ("question", "how can neural networks be trained when there are very few labelled examples?"),
    ("one word", "transformers"),
    ("acronym", "RLHF"),
    ("stopwords", "the of and to in"),
    ("other language", "aprendizaje automático para imágenes médicas"),
    ("very long", "We study the problem of learning representations of text and images jointly " * 8),
    ("numbers", "2024 2025 0.95 100"),
    ("symbols", "!!! ??? ###"),
    ("whitespace", "     "),
    ("sql-ish", "'; DROP TABLE documents; --"),
    ("off-domain", "best sourdough bread recipe"),
]


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else 0.0


def rank_of(results, doc_id, k=10):
    for i, r in enumerate(results[:k]):
        if r["document_id"] == doc_id:
            return i + 1
    return None


def known_item_metrics(ranks, n):
    rr = [1 / r if r else 0.0 for r in ranks]
    return {"n": n, "recall@1": round(sum(1 for r in ranks if r == 1) / n, 4),
            "recall@5": round(sum(1 for r in ranks if r and r <= 5) / n, 4),
            "recall@10": round(sum(1 for r in ranks if r) / n, 4), "mrr@10": round(float(np.mean(rr)), 4)}


def doc_ranks_from_chunk_hits(tenant, hits, k=10):
    seen, out = set(), []
    for cid, _ in hits:
        d = tenant.chunks[cid].document_id if cid in tenant.chunks else None
        if d and d not in seen:
            seen.add(d)
            out.append({"document_id": d})
        if len(out) >= k:
            break
    return out


def split_sentences(text):
    import re
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 40]


# =============================================================================== E1 / E4
def retrieval_eval(system: System, corpus: list[dict], quick: bool, rng: random.Random) -> dict:
    t = system.get_tenant(TENANT)
    ext = t.external_ids
    n = 60 if quick else 200
    arx = [d for d in corpus if d["source"] == "arxiv" and d["external_id"] in ext]
    wik = [d for d in corpus if d["source"] == "wikipedia" and d["external_id"] in ext]
    rng.shuffle(arx)
    sets = {"title": [], "abstract_sentence": [], "wiki_passage": []}
    for d in arx[:n]:
        sets["title"].append((d["title"], ext[d["external_id"]]))
        ss = split_sentences(d["text"])
        if len(ss) >= 3:
            sets["abstract_sentence"].append((ss[len(ss) // 2], ext[d["external_id"]]))
    rng.shuffle(wik)
    for d in wik[: (20 if quick else 70)]:
        doc = t.documents[ext[d["external_id"]]]
        chunks = [t.chunks[c] for c in doc.chunk_ids if c in t.chunks]
        for ch in rng.sample(chunks, min(2, len(chunks))):
            ss = split_sentences(ch.text)
            if ss:
                sets["wiki_passage"].append((ss[len(ss) // 2], doc.id))

    def run(mode, normalization="abs", mmr=None, limit=None, top_n=None, blend=None):
        from sti.config import DEFAULT_BLEND_PROFILES as _B

        system.cfg.index.normalization = normalization
        old_n, old_blend = system.cfg.index.reranker_top_n, dict(_B["search_rerank"])
        if top_n:
            system.cfg.index.reranker_top_n = top_n
        if blend:
            _B["search_rerank"] = dict(blend)
        old_mmr = system.cfg.scoring.mmr_lambda_search
        if mmr is not None:
            system.cfg.scoring.mmr_lambda_search = mmr
        out = {}
        for sname, qs in sets.items():
            qs = qs[:limit] if limit else qs
            ranks = []
            for q, target in qs:
                if mode in ("dense", "lexical"):
                    qn = system._normalize_query(q)
                    qe = system.embedder.embed_queries([qn])[0]
                    hits = t.index.search(qn, qe, None, None)[mode]
                    res = doc_ranks_from_chunk_hits(t, hits)
                else:
                    res = system.search_full(TENANT, q, top_k=10, rerank=(mode == "hybrid+rerank"))["results"]
                ranks.append(rank_of(res, target))
            out[sname] = known_item_metrics(ranks, len(qs))
        system.cfg.index.normalization = "abs"
        system.cfg.index.reranker_top_n = old_n
        _B["search_rerank"] = old_blend
        system.cfg.scoring.mmr_lambda_search = old_mmr
        return out

    res = {"dense": run("dense"), "lexical": run("lexical"), "hybrid": run("hybrid"), "hybrid+rerank": run("hybrid+rerank")}
    L = 80  # ablations run on the first 80 queries of every set (identical across variants)
    old = {"semantic": 0.20, "rerank": 0.40, "lexical": 0.20, "topic_match": 0.10, "freshness": 0.05, "user": 0.05}
    ablate = {"default (abs normalisation, tuned blend, MMR 0.3, rerank top-30)": run("hybrid+rerank", limit=L),
              "normalisation = min-max (first version)": run("hybrid+rerank", normalization="minmax", limit=L),
              "normalisation = spec (literal architecture formula)": run("hybrid+rerank", normalization="spec", limit=L),
              "blend = first-version weights (pre-tuning)": run("hybrid+rerank", normalization="minmax", blend=old, limit=L),
              "no MMR (diversity weight 0)": run("hybrid+rerank", mmr=0.0, limit=L),
              "strong MMR (diversity weight 0.6)": run("hybrid+rerank", mmr=0.6, limit=L),
              "rerank top-15": run("hybrid+rerank", top_n=15, limit=L),
              "rerank top-60": run("hybrid+rerank", top_n=60, limit=L)}
    return {"known_item": res, "ablations": ablate, "query_counts": {k: len(v) for k, v in sets.items()}}


# =============================================================================== E2
def topical_eval(system: System, rng) -> dict:
    t = system.get_tenant(TENANT)
    labels = {d.id: set(d.metadata.get("areas") or []) for d in t.documents.values()}
    out = {"per_mode": {}, "per_area": {}, "cross": {}}

    def precision(results, areas):
        got = [bool(labels.get(r["document_id"], set()) & areas) for r in results]
        return sum(got) / max(1, len(got))

    for mode in ("dense", "lexical", "hybrid", "hybrid+rerank"):
        ps = defaultdict(list)
        for area, qs in QUERIES.items():
            for q in qs:
                if mode in ("dense", "lexical"):
                    qn = system._normalize_query(q)
                    qe = system.embedder.embed_queries([qn])[0]
                    res = doc_ranks_from_chunk_hits(t, t.index.search(qn, qe, None, None)[mode])
                else:
                    res = system.search_full(TENANT, q, top_k=10, rerank=(mode == "hybrid+rerank"))["results"]
                ps[area].append(precision(res, {area}))
        out["per_mode"][mode] = round(float(np.mean([np.mean(v) for v in ps.values()])), 4)
        if mode == "hybrid+rerank":
            out["per_area"] = {a: round(float(np.mean(v)), 3) for a, v in ps.items()}
    cr = []
    for q, areas in CROSS_QUERIES:
        res = system.search_full(TENANT, q, top_k=10)["results"]
        covered = set()
        for r in res:
            covered |= labels.get(r["document_id"], set()) & areas
        cr.append({"query": q, "expected_areas": sorted(areas), "precision@10": round(precision(res, areas), 3),
                   "areas_covered": sorted(covered), "coverage": round(len(covered) / len(areas), 2)})
    out["cross"] = {"queries": cr, "mean_precision@10": round(float(np.mean([c["precision@10"] for c in cr])), 3),
                    "mean_area_coverage": round(float(np.mean([c["coverage"] for c in cr])), 3)}
    return out


# =============================================================================== E2b
def heldout_eval(system: System, corpus: list[dict], quick: bool, rng) -> dict:
    """Query = title of a paper that was NEVER ingested (drawn from the unused pool). A result is relevant if it
    shares the paper's primary arXiv category (fine, ~30 classes) -- or, for Wikipedia docs which carry no
    categories, the paper's coarse area. Measures generalisation to unseen text, the situation every new document is in."""
    t = system.get_tenant(TENANT)
    used = set(json.loads((DEMO / "pool_used_ids.json").read_text()))
    pool = [json.loads(l) for l in (ROOT / "data/corpus/arxiv_pool.jsonl").read_text().splitlines() if l.strip()]
    pool = [r for r in pool if r["id"] not in used and r["categories"]]
    rng.shuffle(pool)
    pool = pool[: (60 if quick else 200)]
    cats = {d["external_id"]: set(d.get("categories") or []) for d in corpus}
    fine = {d.id: cats.get(d.external_id, set()) for d in t.documents.values()}
    areas = {d.id: set(d.metadata.get("areas") or []) for d in t.documents.values()}

    def hit(r, q):
        did = r["document_id"]
        return (q["primary_category"] in fine.get(did, set())) or (not fine.get(did) and q["query_area"] in areas.get(did, set()))

    out = {}
    for mode in ("dense", "lexical", "hybrid", "hybrid+rerank"):
        ps_fine, ps_area = [], []
        for q in pool:
            if mode in ("dense", "lexical"):
                qn = system._normalize_query(q["title"])
                qe = system.embedder.embed_queries([qn])[0]
                res = doc_ranks_from_chunk_hits(t, t.index.search(qn, qe, None, None)[mode])
            else:
                res = system.search_full(TENANT, q["title"], top_k=10, rerank=(mode == "hybrid+rerank"))["results"]
            ps_fine.append(np.mean([hit(r, q) for r in res]) if res else 0.0)
            ps_area.append(np.mean([q["query_area"] in areas.get(r["document_id"], set()) for r in res]) if res else 0.0)
        out[mode] = {"precision@10_same_arxiv_category": round(float(np.mean(ps_fine)), 4), "precision@10_same_area": round(float(np.mean(ps_area)), 4)}
    out["n_queries"] = len(pool)
    return out


# =============================================================================== E3
def topic_quality(system: System) -> dict:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    t = system.get_tenant(TENANT)
    docs = [d for d in t.documents.values() if d.duplicate_of is None and d.metadata.get("primary_area") and d.topic_weights]
    gold = [d.metadata["primary_area"] for d in docs]
    leaf = [max(d.topic_weights, key=d.topic_weights.get) for d in docs]
    model = t.topic_model
    theme = [model.hierarchy_parent.get(l, l) for l in leaf]
    non_out = [i for i, d in enumerate(docs) if not d.is_outlier]

    def purity(pred):
        by = defaultdict(Counter)
        for p, g in zip(pred, gold):
            by[p][g] += 1
        return sum(c.most_common(1)[0][1] for c in by.values()) / len(gold)

    eff = [float(np.exp(-sum(w * np.log(w) for w in d.topic_weights.values() if w > 0) / max(sum(d.topic_weights.values()), 1e-9)))
           if d.topic_weights else 1.0 for d in docs]
    cross = [d for d in docs if len(d.metadata.get("areas") or []) >= 2]
    single = [d for d in docs if len(d.metadata.get("areas") or []) == 1]

    def ent(d):
        w = np.array(list(d.topic_weights.values()), float)
        w = w / max(w.sum(), 1e-9)
        return float(np.exp(-(w * np.log(w + 1e-12)).sum()))

    top1 = [max(d.topic_weights.values()) for d in docs]
    topic_major = {}
    by_t = defaultdict(Counter)
    for l, g in zip(leaf, gold):
        by_t[l][g] += 1
    for l, c in by_t.items():
        topic_major[l] = c.most_common(1)[0][0]
    hits = []
    for d in cross:
        areas = [a for a in (d.metadata.get("areas") or []) if a != d.metadata.get("primary_area")]
        top3 = sorted(d.topic_weights, key=d.topic_weights.get, reverse=True)[:3]
        hits.append(any(a in {topic_major.get(t) for t in top3} for a in areas) if areas else False)
    second_area_hit = float(np.mean(hits)) if hits else 0.0

    # does the doc's heaviest theme-level label agree with its primary area? (theme vs gold area majority)
    theme_major = {}
    by = defaultdict(Counter)
    for th, g in zip(theme, gold):
        by[th][g] += 1
    for th, c in by.items():
        theme_major[th] = c.most_common(1)[0][0]
    return {
        "documents": len(docs), "n_leaf_topics": len(model.topics), "n_themes": len(model.themes),
        "leaf": {"NMI": round(normalized_mutual_info_score(gold, leaf), 4), "ARI": round(adjusted_rand_score(gold, leaf), 4),
                 "purity": round(purity(leaf), 4)},
        "theme": {"NMI": round(normalized_mutual_info_score(gold, theme), 4), "ARI": round(adjusted_rand_score(gold, theme), 4),
                  "purity": round(purity(theme), 4)},
        "outlier_docs": sum(1 for d in docs if d.is_outlier), "outlier_rate": round(sum(1 for d in docs if d.is_outlier) / len(docs), 4),
        "mean_effective_topics": {"all": round(float(np.mean([ent(d) for d in docs])), 2),
                                  "cross_listed_docs": round(float(np.mean([ent(d) for d in cross])) if cross else 0, 2),
                                  "single_area_docs": round(float(np.mean([ent(d) for d in single])) if single else 0, 2)},
        "n_cross_listed": len(cross), "n_single": len(single),
        "doc_top1_weight": {"median": round(float(np.median(top1)), 3), "mean": round(float(np.mean(top1)), 3),
                            "share_ge_0.5": round(float(np.mean([x >= 0.5 for x in top1])), 3)},
        "cross_listed_second_area_recovered@top3": round(second_area_hit, 3),
        "topic_sizes": {"min": min((tp.size for tp in model.topics.values()), default=0),
                        "median": int(np.median([tp.size for tp in model.topics.values()])) if model.topics else 0,
                        "max": max((tp.size for tp in model.topics.values()), default=0)},
        "sample_labels": [{"topic": tp.label, "size": tp.size} for tp in sorted(model.topics.values(), key=lambda x: -x.size)[:12]],
        "theme_labels": [{"theme": th.label, "size": th.size, "dominant_area": theme_major.get(th.id)} for th in model.themes.values()],
    }


# =============================================================================== E6
def personalization_eval(system: System, users: list[dict], rng) -> dict:
    t = system.get_tenant(TENANT)
    labels = {d.id: set(d.metadata.get("areas") or []) for d in t.documents.values()}
    pop = Counter()
    for did, c in t.engagement.items():
        pop[did] = sum(c.values())
    all_ids = [d.id for d in t.documents.values() if d.duplicate_of is None]
    out = {"feed": {}, "search_shift": {}, "cold_start": {}, "rules": {}}
    rows = []
    for u in users:
        if not u["areas"]:
            continue
        uid = f"u-{u['username']}"
        fd = system.feed(TENANT, uid, 10)["results"]
        persona = set(u["areas"])
        hit = lambda ids: float(np.mean([bool(labels.get(i, set()) & persona) for i in ids])) if ids else 0.0  # noqa: E731
        rand = np.mean([hit(rng.sample(all_ids, 10)) for _ in range(30)])
        popular = hit([i for i, _ in pop.most_common(10)])
        seen = t.seen(uid)
        feed_ids = [r["document_id"] for r in fd]
        rows.append({"user": u["username"], "persona_areas": u["areas"], "feed_precision@10": round(hit(feed_ids), 3),
                     "random_baseline": round(float(rand), 3), "popularity_baseline": round(popular, 3),
                     "feed_contains_hidden": any(i in seen["hidden"] for i in feed_ids),
                     "feed_contains_saved": any(i in seen["saved"] for i in feed_ids),
                     "max_topic_share": round(max(Counter(max(r["topic_weights"], key=r["topic_weights"].get) if r["topic_weights"] else None for r in fd).values()) / max(1, len(fd)), 2),
                     "n_distinct_areas": len({a for i in feed_ids for a in labels.get(i, set())})})
    out["feed"] = {"per_user": rows,
                   "mean_precision": round(float(np.mean([r["feed_precision@10"] for r in rows])), 3),
                   "mean_random": round(float(np.mean([r["random_baseline"] for r in rows])), 3),
                   "mean_popularity": round(float(np.mean([r["popularity_baseline"] for r in rows])), 3),
                   "violations_hidden_or_saved": sum(r["feed_contains_hidden"] or r["feed_contains_saved"] for r in rows)}
    # search shift: ambiguous queries, persona-area share in top-10 with vs without personalisation
    shifts = []
    for u in users:
        if not u["areas"]:
            continue
        uid = f"u-{u['username']}"
        persona = set(u["areas"])
        for q in AMBIGUOUS:
            base = system.search_full(TENANT, q, top_k=10)["results"]
            pers = system.search_full(TENANT, q, user_id=uid, profile_name="personal_search", top_k=10)["results"]
            f = lambda rs: float(np.mean([bool(labels.get(r["document_id"], set()) & persona) for r in rs]))  # noqa: E731
            shifts.append({"user": u["username"], "q": q, "base": f(base), "personal": f(pers),
                           "overlap@10": len({r["document_id"] for r in base} & {r["document_id"] for r in pers}) / 10})
    out["search_shift"] = {"mean_persona_share_base": round(float(np.mean([s["base"] for s in shifts])), 3),
                           "mean_persona_share_personalized": round(float(np.mean([s["personal"] for s in shifts])), 3),
                           "mean_result_overlap@10": round(float(np.mean([s["overlap@10"] for s in shifts])), 3),
                           "n": len(shifts)}
    # cold start
    cold = system.feed(TENANT, "u-leo", 10)
    out["cold_start"] = {"cold_start_flag": cold.get("cold_start"), "n_results": len(cold["results"]),
                         "areas": dict(Counter(a for r in cold["results"] for a in list(labels.get(r["document_id"], []))[:1]))}
    return out


# =============================================================================== E7
def robustness(system: System) -> list[dict]:
    rows = []
    for name, q in ROBUST:
        t0 = time.perf_counter()
        try:
            out = system.search_full(TENANT, q, top_k=5)
            rows.append({"case": name, "query": q[:60], "ok": True, "n_results": len(out["results"]),
                         "top": (out["results"][0]["title"][:60] if out["results"] else None),
                         "query_confidence": round(float(out.get("query_confidence", 0)), 3),
                         "confidence": out.get("confidence", {}).get("level"),
                         "top_cosine": out.get("confidence", {}).get("top_cosine"),
                         "ms": round((time.perf_counter() - t0) * 1000)})
        except Exception as e:  # noqa: BLE001
            rows.append({"case": name, "query": q[:60], "ok": False, "error": f"{type(e).__name__}: {e}"})
    return rows


# =============================================================================== E8
def latency(system: System, rng) -> dict:
    qs = [q for qq in QUERIES.values() for q in qq]
    for q in qs[:3]:
        system.search_full(TENANT, q)  # warm-up (ONNX session creation)
    stages = defaultdict(list)
    for q in qs * (1 if len(qs) > 30 else 2):
        o = system.search_full(TENANT, q, top_k=10)
        for k, v in o["timings"].items():
            stages[k].append(v)
    return {k: {"p50": round(pct(v, 50), 1), "p95": round(pct(v, 95), 1), "mean": round(float(np.mean(v)), 1)} for k, v in stages.items()} | {"n_queries": len(stages["total"])}


# =============================================================================== E5 (re-ingest ablations)
def reingest_ablations(corpus: list[dict], rng: random.Random, quick: bool) -> dict:
    sub = [d for d in corpus if d["source"] == "arxiv"]
    rng.shuffle(sub)
    sub = sub[: (150 if quick else 400)]
    wiki = [d for d in corpus if d["source"] == "wikipedia"][: (10 if quick else 30)]
    docs = sub + wiki
    queries = []
    for d in sub:
        ss = split_sentences(d["text"])
        if len(ss) >= 3:
            queries.append((ss[len(ss) // 2], d["external_id"]))
    queries = queries[: (80 if quick else 250)]
    shared = {}
    # held-out papers (never ingested) -> relevant = ingested docs sharing the paper's primary arXiv category
    used = set(json.loads((ROOT / "data/demo/pool_used_ids.json").read_text()))
    pool_path = ROOT / "data/corpus/arxiv_pool.jsonl"
    cats = {d["external_id"]: set(d.get("categories") or []) for d in docs}
    held = []
    if pool_path.exists():
        pool = [json.loads(l) for l in pool_path.read_text().splitlines() if l.strip()]
        pool = [r for r in pool if r["id"] not in used and r.get("primary_category")]
        rng.shuffle(pool)
        held = [(r["title"], r["primary_category"]) for r in pool[: (60 if quick else 150)]]

    def build(cfg: SystemConfig, label: str):
        t0 = time.time()
        s = System(cfg, store=None, embedder=shared.get(cfg.embedding.model_name), reranker=shared.get("rr"))
        shared[cfg.embedding.model_name] = s.embedder
        shared["rr"] = s.reranker
        for d in docs:
            try:
                s.ingest_document("ab", d["text"], title=d["title"], external_id=d["external_id"], created_at=d["created_at"])
            except IngestError:
                pass
        t = s.get_tenant("ab")
        ranks = []
        for q, ext in queries:
            res = s.search_full("ab", q, top_k=10, rerank=False)["results"]
            ranks.append(rank_of(res, t.external_ids.get(ext)))
        m = known_item_metrics(ranks, len(queries))
        ext_of = {v: k for k, v in t.external_ids.items()}
        hp = []
        for q, cat in held:
            res = s.search_full("ab", q, top_k=10, rerank=False)["results"]
            if res:
                hp.append(float(np.mean([cat in cats.get(ext_of.get(r["document_id"]), set()) for r in res])))
        m["heldout_P@10"] = round(float(np.mean(hp)), 4) if hp else None
        chunk_toks = [c.token_count for c in t.chunks.values()]
        m.update({"label": label, "chunks": len(t.chunks), "median_chunk_tokens": int(np.median(chunk_toks)),
                  "p95_chunk_tokens": int(pct(chunk_toks, 95)), "build_seconds": round(time.time() - t0, 1)})
        return m

    out = {"docs": len(docs), "queries": len(queries), "runs": []}
    base = SystemConfig()
    out["runs"].append(build(copy.deepcopy(base), "default (header on, b_max=180, MiniLM)"))
    c = copy.deepcopy(base); c.chunking.contextual_header = False
    out["runs"].append(build(c, "contextual header OFF"))
    for bmax in (96, 256):
        c = copy.deepcopy(base); c.chunking.b_max = bmax
        out["runs"].append(build(c, f"b_max={bmax}"))
    if not quick:
        try:
            c = copy.deepcopy(base); c.embedding.model_name = "BAAI/bge-small-en-v1.5"
            out["runs"].append(build(c, "encoder: bge-small-en-v1.5"))
        except Exception as e:  # noqa: BLE001
            out["runs"].append({"label": "encoder: bge-small-en-v1.5", "error": str(e)[:200]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "results" / "eval.json"))
    ap.add_argument("--no-store", action="store_true")
    args = ap.parse_args()
    rng = random.Random(7)

    corpus = [json.loads(l) for l in (DEMO / "corpus.jsonl").read_text().splitlines() if l.strip()]
    users = json.loads((DEMO / "users.json").read_text())
    store = PgStore(DSN)
    system = System(SystemConfig(), store=store)
    system.load_from_store()
    result = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "tenant_stats": system.tenant_stats(TENANT)}

    def step(name, fn):
        t0 = time.time()
        print(f"== {name} ...", flush=True)
        result[name] = fn()
        print(f"   done in {time.time()-t0:.0f}s", flush=True)

    step("E8_latency", lambda: latency(system, rng))
    step("E3_topics", lambda: topic_quality(system))
    step("E1_E4_retrieval", lambda: retrieval_eval(system, corpus, args.quick, rng))
    step("E2_topical", lambda: topical_eval(system, rng))
    step("E2b_heldout_papers", lambda: heldout_eval(system, corpus, args.quick, rng))
    step("E6_personalization", lambda: personalization_eval(system, users, rng))
    step("E7_robustness", lambda: robustness(system))
    if not args.skip_ablations:
        step("E5_reingest_ablations", lambda: reingest_ablations(corpus, rng, args.quick))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, default=str))
    if not args.no_store:
        store.set_analysis("evaluation", json.loads(json.dumps(result, default=str)))
    print(f"wrote {args.out}")
    store.pool.close()


if __name__ == "__main__":
    main()
