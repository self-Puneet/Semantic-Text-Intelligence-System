"""Offline tuning of the score-blend weights and normalisation (the 'hybrid + rerank' ranking stage).

Why: the architecture doc fixes the *shape* of the blend (named score vector -> weighted sum) but its
weights are starting values. Testing showed query-time min-max normalisation + a lexical-heavy cross-encoder
can put a keyword-coincidence document first (see docs/05_core_ai_findings.md, issue "ranking #R1").

Method:
  1. For each query, run the real pipeline once and capture the raw per-candidate features
     (cosine, BM25, cross-encoder logit, freshness, topic overlap) -- the expensive step, cached.
  2. Re-score offline for every (normalisation, weight vector) on a grid; group chunks to documents with
     S = s1 + 0.1*s2 (identical to production); compute the objective.
  3. Tune on one half of the queries, report on the other half (queries are split by index parity).

Objective J = mean( MRR[title], MRR[abstract sentence], MRR[wiki passage], P@10[topical], P@10[cross-field], P@10[held-out paper -> same arXiv category] ).

    python scripts/tune_blend.py [--n 150] [--refresh]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import CROSS_QUERIES, QUERIES, split_sentences  # noqa: E402
from sti.config import SystemConfig  # noqa: E402
from sti.pipeline import System  # noqa: E402
from sti.scoring import topic_match  # noqa: E402
from sti.store import PgStore  # noqa: E402

TENANT = "nexio-hub"
DSN = os.environ.get("STI_DATABASE_URL", "postgresql://sti:sti_dev_pw@localhost/sti")
CACHE = Path(os.environ.get("TUNE_CACHE", "/tmp/tune_cache.pkl"))
DIMS = ["semantic", "rerank", "lexical", "topic_match"]
FIXED_FRESH = 0.05


def collect(n: int) -> list[dict]:
    corpus = [json.loads(l) for l in (ROOT / "data/demo/corpus.jsonl").read_text().splitlines() if l.strip()]
    store = PgStore(DSN)
    system = System(SystemConfig(), store=store)
    system.load_from_store()
    t = system.get_tenant(TENANT)
    ext = t.external_ids
    rng = random.Random(21)
    arx = [d for d in corpus if d["source"] == "arxiv" and d["external_id"] in ext]
    wik = [d for d in corpus if d["source"] == "wikipedia" and d["external_id"] in ext]
    rng.shuffle(arx); rng.shuffle(wik)
    labels = {d.id: set(d.metadata.get("areas") or []) for d in t.documents.values()}
    queries = []
    for d in arx[:n]:
        queries.append({"kind": "title", "q": d["title"], "target": ext[d["external_id"]]})
        ss = split_sentences(d["text"])
        if len(ss) >= 3:
            queries.append({"kind": "abstract", "q": ss[len(ss) // 2], "target": ext[d["external_id"]]})
    for d in wik[: n // 2]:
        doc = t.documents[ext[d["external_id"]]]
        chunks = [t.chunks[c] for c in doc.chunk_ids if c in t.chunks]
        for ch in rng.sample(chunks, min(2, len(chunks))):
            ss = split_sentences(ch.text)
            if ss:
                queries.append({"kind": "wiki", "q": ss[len(ss) // 2], "target": doc.id})
    for area, qs in QUERIES.items():
        for q in qs:
            queries.append({"kind": "topical", "q": q, "areas": {area}})
    for q, areas in CROSS_QUERIES:
        queries.append({"kind": "cross", "q": q, "areas": set(areas)})
    # held-out papers (never ingested): query = title; relevant = ingested docs sharing the paper's primary arXiv category
    used = set(json.loads((ROOT / "data/demo/pool_used_ids.json").read_text()))
    pool = [json.loads(l) for l in (ROOT / "data/corpus/arxiv_pool.jsonl").read_text().splitlines() if l.strip()]
    pool = [r for r in pool if r["id"] not in used and r["categories"]]
    rng.shuffle(pool)
    for r in pool[:n]:
        queries.append({"kind": "heldout", "q": r["title"], "cat": r["primary_category"], "areas": {r["query_area"]}})
    cats = {f"arxiv:{r['id']}": r["categories"] for r in []}
    cats = {d["external_id"]: set(d.get("categories") or []) for d in corpus}
    fine = {d.id: cats.get(d.external_id, set()) for d in t.documents.values()}
    out = []
    for i, qd in enumerate(queries):
        r = system.search_full(TENANT, qd["q"], top_k=10, rerank=True, return_candidates=True)
        qd = dict(qd, cands=r["_candidates"], qw=r["_query_weights"], chunk_doc=r["_chunk_document"], split=i % 2)
        out.append(qd)
        if i % 100 == 0:
            print(f"  collected {i}/{len(queries)}", flush=True)
    for qd in out:
        qd["labels"] = {c["document_id"]: sorted(labels.get(c["document_id"], [])) for c in qd["cands"]}
        qd["fine"] = {c["document_id"]: sorted(fine.get(c["document_id"], [])) for c in qd["cands"]}
    store.pool.close()
    return out


def features(qd: dict, norm: str) -> tuple[np.ndarray, list[str]]:
    c = qd["cands"]
    sem = np.array([x["semantic"] for x in c], float)
    lex = np.array([x["lexical"] for x in c], float)
    rr = np.array([x.get("rerank", 0.0) for x in c], float)  # already sigmoid(logit) in [0,1]
    fr = np.array([x["freshness"] for x in c], float)
    tm = np.array([topic_match(qd["qw"], x["topic_weights"]) for x in c], float)

    def mm(v):
        return (v - v.min()) / (v.max() - v.min()) if v.max() - v.min() > 1e-12 else np.zeros_like(v)

    if norm == "minmax":
        F = np.stack([mm(sem), mm(rr), mm(lex), tm, mm(fr)], 1)
    elif norm == "abs":  # absolute scales: a weak candidate set no longer gets stretched to [0,1]
        F = np.stack([np.clip(sem, 0, 1), rr, lex / lex.max() if lex.max() > 0 else lex, tm, mm(fr)], 1)
    elif norm == "mixed":  # absolute rerank + relative semantic/lexical
        F = np.stack([mm(sem), rr, mm(lex), tm, mm(fr)], 1)
    else:
        raise ValueError(norm)
    return F, [x["document_id"] for x in c]


def doc_ranking(scores: np.ndarray, docs: list[str], k: int = 10) -> list[str]:
    best: dict[str, list[float]] = defaultdict(list)
    for s, d in zip(scores, docs):
        best[d].append(s)
    S = {}
    for d, v in best.items():
        v.sort(reverse=True)
        S[d] = v[0] + (0.1 * v[1] if len(v) > 1 else 0.0)
    return sorted(S, key=S.get, reverse=True)[:k]


def metric(qd: dict, ranked: list[str]) -> float:
    if qd["kind"] in ("title", "abstract", "wiki"):
        return 1.0 / (ranked.index(qd["target"]) + 1) if qd["target"] in ranked else 0.0
    areas = qd["areas"]
    if qd["kind"] == "heldout":
        hit = lambda d: (qd["cat"] in qd["fine"].get(d, [])) or (not qd["fine"].get(d) and bool(set(qd["labels"].get(d, [])) & areas))  # noqa: E731
        return float(np.mean([hit(d) for d in ranked])) if ranked else 0.0
    return float(np.mean([bool(set(qd["labels"].get(d, [])) & areas) for d in ranked])) if ranked else 0.0


def evaluate(data: list[dict], norm: str, w: np.ndarray, split: int | None):
    by_kind: dict[str, list[float]] = defaultdict(list)
    for qd in data:
        if split is not None and qd["split"] != split:
            continue
        F, docs = qd["_F"][norm]
        by_kind[qd["kind"]].append(metric(qd, doc_ranking(F @ w, docs)))
    means = {k: float(np.mean(v)) for k, v in by_kind.items()}
    J = float(np.mean([means.get(k, 0) for k in ("title", "abstract", "wiki", "topical", "cross", "heldout")]))
    return J, means


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data/results/tune_blend.json"))
    a = ap.parse_args()
    if CACHE.exists() and not a.refresh:
        data = pickle.loads(CACHE.read_bytes())
    else:
        data = collect(a.n)
        CACHE.write_bytes(pickle.dumps(data))
    norms = ["minmax", "mixed", "abs"]
    seen_k: dict[str, int] = defaultdict(int)
    for qd in data:  # split by parity *within each query kind* (a global parity would put all titles in one half)
        qd["split"] = seen_k[qd["kind"]] % 2
        seen_k[qd["kind"]] += 1
    for qd in data:
        qd["_F"] = {n: features(qd, n) for n in norms}

    default = np.array([0.20, 0.40, 0.20, 0.10, FIXED_FRESH])
    grid = []
    step = 0.05
    units = int(round((1.0 - FIXED_FRESH - 0.05) / step))  # 0.05 reserved for the (untunable) user slot
    for combo in itertools.product(range(units + 1), repeat=4):
        if sum(combo) == units:
            grid.append(np.array([c * step for c in combo] + [FIXED_FRESH]))
    print(f"{len(data)} queries ({len(grid)} weight vectors x {len(norms)} normalisations)", flush=True)

    results = {"queries": {k: sum(1 for q in data if q["kind"] == k) for k in ("title", "abstract", "wiki", "topical", "cross", "heldout")}}
    base_tr = evaluate(data, "minmax", default, 0)
    base_te = evaluate(data, "minmax", default, 1)
    results["current_default"] = {"weights": dict(zip(DIMS + ["freshness"], default.tolist())), "norm": "minmax",
                                  "train_J": base_tr[0], "test_J": base_te[0], "test_by_kind": base_te[1]}
    print("default  train J=%.4f  test J=%.4f  %s" % (base_tr[0], base_te[0], {k: round(v, 3) for k, v in base_te[1].items()}), flush=True)
    results["best"] = {}
    for norm in norms:
        scored = [(evaluate(data, norm, w, 0)[0], i) for i, w in enumerate(grid)]
        scored.sort(reverse=True)
        top = scored[0]
        w = grid[top[1]]
        te = evaluate(data, norm, w, 1)
        results["best"][norm] = {"weights": dict(zip(DIMS + ["freshness"], [round(x, 3) for x in w.tolist()])), "train_J": top[0],
                                 "test_J": te[0], "test_by_kind": te[1], "top5_train": [
                                     {"weights": dict(zip(DIMS, [round(x, 2) for x in grid[i][:4].tolist()])), "train_J": round(j, 4)} for j, i in scored[:5]]}
        print(f"{norm:7s} best train J={top[0]:.4f} test J={te[0]:.4f} w={ {k: round(float(x), 2) for k, x in zip(DIMS, w[:4])} } {{{', '.join(f'{k}:{v:.3f}' for k, v in te[1].items())}}}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
