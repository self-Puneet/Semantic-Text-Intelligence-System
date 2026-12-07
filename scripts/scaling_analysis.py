"""Scaling / trend analysis: how do ingest cost, memory, Postgres size, index build time and
similarity-search latency/recall grow with the amount of data -- and what does that imply
for the amount of data an index can serve?

Phases (results go to data/results/*.json, plots to docs/figures/, summary to Postgres):
  real        ingest the real arXiv pool incrementally into a scratch tenant and measure at checkpoints
  synthetic   push the three dense backends (exact / hnswlib / pgvector) far past the real data size
              using real chunk vectors jittered to the target size, + filter-selectivity + ef sweep
  fit         power-law / linear fits, extrapolations, decision thresholds, plots

    python scripts/scaling_analysis.py --phase real --max-docs 6600
    python scripts/scaling_analysis.py --phase synthetic
    python scripts/scaling_analysis.py --phase fit
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RES = ROOT / "data" / "results"
FIG = ROOT / "docs" / "figures"
DSN = os.environ.get("STI_DATABASE_URL", "postgresql://sti:sti_dev_pw@localhost/sti")
SCALE = "scale-lab"
N_QUERIES = 150
DIM = 384


def pcts(xs):
    xs = np.asarray(xs, float)
    return {"p50": round(float(np.percentile(xs, 50)), 3), "p95": round(float(np.percentile(xs, 95)), 3), "mean": round(float(xs.mean()), 3)}


def recall_at(found: list, truth: list, k=10) -> float:
    return len(set(found[:k]) & set(truth[:k])) / max(1, min(k, len(truth)))


def exact_topk(M: np.ndarray, q: np.ndarray, k=10):
    s = M @ q
    part = np.argpartition(-s, k - 1)[:k]
    return part[np.argsort(-s[part])]


# ======================================================================= phase 1: real
def phase_real(max_docs: int, checkpoints: list[int], refit_at: list[int]) -> None:
    import psutil
    from sklearn.metrics import normalized_mutual_info_score

    from sti.config import SystemConfig
    from sti.models import IngestError
    from sti.pipeline import System
    from sti.store import PgStore

    pool = [json.loads(l) for l in (ROOT / "data/corpus/arxiv_pool.jsonl").read_text().splitlines() if l.strip()]
    random.Random(11).shuffle(pool)
    queries_docs, pool = pool[-N_QUERIES:], pool[:-N_QUERIES][:max_docs]
    store = PgStore(DSN)
    store.init_schema()
    store.ensure_tenant(SCALE, "Scaling lab")
    store.reset_tenant_data(SCALE)
    system = System(SystemConfig(), store=store)
    system.load_from_store()
    proc = psutil.Process()
    qtexts = [q["title"] for q in queries_docs]
    qvecs = system.embedder.embed_queries(qtexts)
    system.reranker  # warm models
    system.search_full(SCALE, "warm up", top_k=3) if False else None
    rss0 = proc.memory_info().rss
    out = {"checkpoints": [], "config": {"max_docs": max_docs, "n_queries": N_QUERIES, "dim": DIM}}
    path = RES / "scaling_real.json"
    RES.mkdir(parents=True, exist_ok=True)
    t_all, t_win, n_win = 0.0, 0.0, 0
    tenant = system.get_tenant(SCALE)
    for i, d in enumerate(pool, 1):
        t0 = time.perf_counter()
        try:
            system.ingest_document(SCALE, d["abstract"], title=d["title"], external_id=d["id"], source="arxiv",
                                   created_at=time.time(), metadata={"primary_area": d["query_area"]})
        except IngestError:
            pass
        dt = time.perf_counter() - t0
        t_all += dt
        t_win += dt
        n_win += 1
        if i % 500 == 0:
            print(f"  ingested {i}/{len(pool)} ({t_all:.0f}s)", flush=True)
        if i in checkpoints:
            rec = measure_real(system, store, tenant, i, qtexts, qvecs, proc, rss0, t_all, t_win / n_win)
            if i in refit_at:
                t1 = time.perf_counter()
                st = system.refit_topics(SCALE)
                docs = [x for x in tenant.documents.values() if x.duplicate_of is None and x.topic_weights]
                gold = [x.metadata.get("primary_area") for x in docs]
                pred = [max(x.topic_weights, key=x.topic_weights.get) for x in docs]
                rec["topics"] = {"refit_seconds": round(time.perf_counter() - t1, 1), "n_topics": len(tenant.topic_model.topics),
                                 "n_themes": len(tenant.topic_model.themes), "NMI_vs_area": round(float(normalized_mutual_info_score(gold, pred)), 4),
                                 "outlier_rate": round(sum(1 for x in docs if x.is_outlier) / max(1, len(docs)), 4)}
            out["checkpoints"].append(rec)
            path.write_text(json.dumps(out, indent=2))
            print(f"[N={i}] chunks={rec['chunks']} exact_p50={rec['exact']['p50']}ms hnsw_p50={rec['hnsw']['p50']}ms "
                  f"pg_p50={rec['pgvector']['p50']}ms e2e_p50={rec['e2e_rerank']['p50']}ms topics={rec.get('topics')}", flush=True)
            t_win, n_win = 0.0, 0
    store.pool.close()


def measure_real(system, store, tenant, n_docs, qtexts, qvecs, proc, rss0, t_all, per_doc_s) -> dict:
    import hnswlib
    import psutil  # noqa: F401

    chunks = list(tenant.chunks.values())
    ids = [c.id for c in chunks]
    M = np.vstack([c.embedding for c in chunks]).astype(np.float32)
    n = len(ids)
    rec = {"n_docs": n_docs, "chunks": n, "sentences": sum(d.n_sentences for d in tenant.documents.values()),
           "tokens": sum(d.n_tokens for d in tenant.documents.values()), "ingest_seconds_total": round(t_all, 1),
           "ingest_ms_per_doc_window": round(per_doc_s * 1000, 1),
           "rss_mb_total": round(proc.memory_info().rss / 2**20), "rss_mb_delta": round((proc.memory_info().rss - rss0) / 2**20)}
    # --- exact
    truth, lat = [], []
    for q in qvecs:
        t0 = time.perf_counter()
        top = exact_topk(M, q)
        lat.append((time.perf_counter() - t0) * 1000)
        truth.append([ids[j] for j in top])
    rec["exact"] = pcts(lat) | {"matrix_mb": round(M.nbytes / 2**20, 1)}
    # --- hnswlib: build from scratch, measure time + memory + recall
    r0 = proc.memory_info().rss
    t0 = time.perf_counter()
    g = hnswlib.Index(space="cosine", dim=DIM)
    g.init_index(max_elements=n, ef_construction=150, M=16)
    g.add_items(M, np.arange(n))
    build = time.perf_counter() - t0
    mem = (proc.memory_info().rss - r0) / 2**20
    g.set_ef(128)
    lat, rc = [], []
    for q, tr in zip(qvecs, truth):
        t0 = time.perf_counter()
        labels, _ = g.knn_query(q.reshape(1, -1), k=10)
        lat.append((time.perf_counter() - t0) * 1000)
        rc.append(recall_at([ids[int(l)] for l in labels[0]], tr))
    rec["hnsw"] = pcts(lat) | {"build_seconds": round(build, 2), "memory_mb": round(mem, 1), "recall@10": round(float(np.mean(rc)), 4)}
    del g
    # --- pgvector (index maintained incrementally by Postgres)
    lat, rc = [], []
    for q, tr in zip(qvecs[:60], truth[:60]):
        t0 = time.perf_counter()
        hits = store.dense_search(SCALE, q, 10, None, ef_search=128)
        lat.append((time.perf_counter() - t0) * 1000)
        rc.append(recall_at([h[0] for h in hits], tr))
    rec["pgvector"] = pcts(lat) | {"recall@10": round(float(np.mean(rc)), 4)}
    # --- BM25
    lat = []
    for qt in qtexts[:100]:
        t0 = time.perf_counter()
        tenant.index.lexical.search(qt, 100)
        lat.append((time.perf_counter() - t0) * 1000)
    rec["bm25"] = pcts(lat)
    # --- end-to-end
    for name, rr in (("e2e_norerank", False), ("e2e_rerank", True)):
        lat = []
        for qt in qtexts[:40]:
            t0 = time.perf_counter()
            system.search_full(SCALE, qt, top_k=10, rerank=rr)
            lat.append((time.perf_counter() - t0) * 1000)
        rec[name] = pcts(lat)
    # --- postgres storage
    rep = store.storage_report(SCALE)
    with store.conn() as c:
        sizes = {t: c.execute("SELECT pg_total_relation_size(%s) AS s", (t,)).fetchone()["s"]
                 for t in ("documents", "chunks", "sentences", "topic_assignments")}
        sizes["chunks_hnsw_index"] = c.execute("SELECT pg_relation_size('chunks_embedding_hnsw') AS s").fetchone()["s"]
        rows = {t: c.execute(f"SELECT count(*) AS n FROM {t} WHERE tenant_id=%s", (SCALE,)).fetchone()["n"] for t in ("documents", "chunks", "sentences")}
    rec["pg"] = {"rows": rows, "bytes": sizes, "database_bytes": rep["database_bytes"]}
    return rec


# ================================================================= phase 2: synthetic vectors
def jitter_to(base: np.ndarray, size: int, rng: np.random.Generator, noise: float = 0.015) -> np.ndarray:
    idx = rng.integers(0, len(base), size)
    X = base[idx] + rng.normal(0, noise, (size, base.shape[1])).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32)


def phase_synth(sizes: list[int], pg_max: int) -> None:
    import hnswlib
    import psutil

    from sti.embeddings import Embedder
    from sti.config import SystemConfig
    from sti.store import PgStore

    store = PgStore(DSN)
    with store.conn() as c:
        rows = c.execute("SELECT embedding FROM chunks WHERE tenant_id=%s", (SCALE,)).fetchall()
    base = np.vstack([r["embedding"] for r in rows]).astype(np.float32)
    if len(base) < 1000:
        raise SystemExit("run --phase real first (need real chunk vectors)")
    pool = [json.loads(l) for l in (ROOT / "data/corpus/arxiv_pool.jsonl").read_text().splitlines() if l.strip()]
    random.Random(11).shuffle(pool)
    qvecs = Embedder(SystemConfig().embedding).embed_queries([q["title"] for q in pool[-N_QUERIES:]])
    rng = np.random.default_rng(5)
    proc = psutil.Process()
    out = {"base_chunks": len(base), "noise": 0.015, "sizes": [], "ef_sweep": None, "filter": None, "pg_synth": []}
    path = RES / "scaling_synth.json"

    if os.environ.get("PG_ONLY") and path.exists():  # re-run only the pgvector part, keep the rest
        out = json.loads(path.read_text())
        out["pg_synth"] = []
    for S in ([] if os.environ.get("PG_ONLY") else sizes):
        X = jitter_to(base, S, rng)
        rec = {"size": S, "vector_mb": round(X.nbytes / 2**20, 1)}
        truth, lat = [], []
        for q in qvecs:
            t0 = time.perf_counter()
            top = exact_topk(X, q)
            lat.append((time.perf_counter() - t0) * 1000)
            truth.append(top.tolist())
        rec["exact"] = pcts(lat)
        r0 = proc.memory_info().rss
        t0 = time.perf_counter()
        g = hnswlib.Index(space="cosine", dim=DIM)
        g.init_index(max_elements=S, ef_construction=150, M=16)
        g.add_items(X, np.arange(S), num_threads=4)
        rec["hnsw_build_seconds"] = round(time.perf_counter() - t0, 2)
        rec["hnsw_graph_mb"] = round((proc.memory_info().rss - r0) / 2**20 - X.nbytes / 2**20 * 0, 1)
        for ef in (128,):
            g.set_ef(ef)
            lat, rc = [], []
            for q, tr in zip(qvecs, truth):
                t0 = time.perf_counter()
                labels, _ = g.knn_query(q.reshape(1, -1), k=10)
                lat.append((time.perf_counter() - t0) * 1000)
                rc.append(recall_at(labels[0].tolist(), tr))
            rec["hnsw"] = pcts(lat) | {"ef": ef, "recall@10": round(float(np.mean(rc)), 4)}
        if S == sizes[-1] or S == 200000:
            sweep = []
            for ef in (16, 32, 64, 128, 256, 512):
                g.set_ef(ef)
                lat, rc = [], []
                for q, tr in zip(qvecs, truth):
                    t0 = time.perf_counter()
                    labels, _ = g.knn_query(q.reshape(1, -1), k=10)
                    lat.append((time.perf_counter() - t0) * 1000)
                    rc.append(recall_at(labels[0].tolist(), tr))
                sweep.append({"ef": ef, "p50": pcts(lat)["p50"], "recall@10": round(float(np.mean(rc)), 4)})
            out["ef_sweep"] = {"size": S, "points": sweep}
        if S == 100000:
            out["filter"] = filter_selectivity(g, X, qvecs, rng)
        del g
        out["sizes"].append(rec)
        path.write_text(json.dumps(out, indent=2))
        print(f"[synthetic S={S}] exact p50={rec['exact']['p50']}ms hnsw p50={rec['hnsw']['p50']}ms recall={rec['hnsw']['recall@10']} build={rec['hnsw_build_seconds']}s", flush=True)

    # pgvector on synthetic rows (isolated scratch table)
    for S in [s for s in sizes if s <= pg_max]:
        out["pg_synth"].append(pg_synth(store, base, S, qvecs, rng))
        path.write_text(json.dumps(out, indent=2))
        print(f"[pgvector S={S}] {out['pg_synth'][-1]}", flush=True)
    store.pool.close()


def filter_selectivity(g, X, qvecs, rng) -> list[dict]:
    """Post-filter vs in-index filter vs exact-on-allowed, at several filter selectivities."""
    S = len(X)
    res = []
    for frac in (0.5, 0.1, 0.01, 0.001):
        allowed = set(rng.choice(S, max(10, int(S * frac)), replace=False).tolist())
        arr = np.fromiter(allowed, dtype=np.int64)
        truth = []
        lat_ex = []
        for q in qvecs[:60]:
            t0 = time.perf_counter()
            s = X[arr] @ q
            top = arr[np.argsort(-s)[:10]]
            lat_ex.append((time.perf_counter() - t0) * 1000)
            truth.append(top.tolist())
        # in-index filter
        g.set_ef(128)
        lat_f, rc_f = [], []
        for q, tr in zip(qvecs[:60], truth):
            t0 = time.perf_counter()
            try:
                labels, _ = g.knn_query(q.reshape(1, -1), k=10, filter=lambda l: int(l) in allowed)
                got = labels[0].tolist()
            except RuntimeError:
                got = []
            lat_f.append((time.perf_counter() - t0) * 1000)
            rc_f.append(recall_at(got, tr))
        # post-filter (retrieve ef*? then drop disallowed)
        lat_p, rc_p = [], []
        for q, tr in zip(qvecs[:60], truth):
            t0 = time.perf_counter()
            labels, _ = g.knn_query(q.reshape(1, -1), k=128)
            got = [l for l in labels[0].tolist() if l in allowed][:10]
            lat_p.append((time.perf_counter() - t0) * 1000)
            rc_p.append(recall_at(got, tr))
        res.append({"selectivity": frac, "allowed": len(allowed), "exact_on_allowed": pcts(lat_ex),
                    "in_index_filter": pcts(lat_f) | {"recall@10": round(float(np.mean(rc_f)), 4)},
                    "post_filter_128": pcts(lat_p) | {"recall@10": round(float(np.mean(rc_p)), 4)}})
    return res


def pg_synth(store, base, S, qvecs, rng) -> dict:
    X = jitter_to(base, S, rng)
    from pgvector.psycopg import register_vector  # noqa: F401

    with store.conn() as c:
        c.execute("DROP TABLE IF EXISTS synth_vec")
        c.execute(f"CREATE UNLOGGED TABLE synth_vec (id int PRIMARY KEY, embedding vector({DIM}))")
        t0 = time.perf_counter()
        with c.cursor().copy("COPY synth_vec (id, embedding) FROM STDIN") as cp:
            for i in range(S):
                cp.write_row((i, "[" + ",".join(f"{v:.6f}" for v in X[i]) + "]"))
        t_load = time.perf_counter() - t0
        c.execute("SET maintenance_work_mem = '1GB'")
        t0 = time.perf_counter()
        c.execute("CREATE INDEX synth_hnsw ON synth_vec USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=150)")
        t_idx = time.perf_counter() - t0
        idx_bytes = c.execute("SELECT pg_relation_size('synth_hnsw') AS s").fetchone()["s"]
        tbl_bytes = c.execute("SELECT pg_total_relation_size('synth_vec') - pg_relation_size('synth_hnsw') AS s").fetchone()["s"]
        c.execute("ANALYZE synth_vec")
        truth = [exact_topk(X, q).tolist() for q in qvecs[:60]]
        out = {"size": S, "load_seconds": round(t_load, 1), "index_build_seconds": round(t_idx, 1),
               "index_mb": round(idx_bytes / 2**20, 1), "table_mb": round(tbl_bytes / 2**20, 1)}
        # What does the planner pick by default? (first run showed >= 50k rows latencies equal to a sequential scan,
        # recall 1.0 at ef=40: i.e. the index was NOT used in the timed queries.)
        qv0 = "[" + ",".join(f"{x:.6f}" for x in qvecs[0]) + "]"
        plan = c.execute("EXPLAIN SELECT id FROM synth_vec ORDER BY embedding <=> %s::vector LIMIT 10", (qv0,)).fetchall()
        out["default_plan_uses_index"] = any("Index Scan" in list(r.values())[0] for r in plan)
        c.execute("SET enable_seqscan = off")  # force the HNSW index so we measure the index, not the planner's choice
        for label, ef in (("ef128", 128), ("ef40", 40)):
            c.execute(f"SET hnsw.ef_search = {ef}")
            lat, rc = [], []
            for q, tr in zip(qvecs[:60], truth):
                v = "[" + ",".join(f"{x:.6f}" for x in q) + "]"
                t0 = time.perf_counter()
                rows = c.execute("SELECT id FROM synth_vec ORDER BY embedding <=> %s::vector LIMIT 10", (v,)).fetchall()
                lat.append((time.perf_counter() - t0) * 1000)
                rc.append(recall_at([r["id"] for r in rows], tr))
            out[label] = pcts(lat) | {"recall@10": round(float(np.mean(rc)), 4)}
        c.execute("SET enable_seqscan = on")
        c.execute("SET enable_indexscan = off")
        lat = []
        for q in qvecs[:10]:
            v = "[" + ",".join(f"{x:.6f}" for x in q) + "]"
            t0 = time.perf_counter()
            c.execute("SELECT id FROM synth_vec ORDER BY embedding <=> %s::vector LIMIT 10", (v,)).fetchall()
            lat.append((time.perf_counter() - t0) * 1000)
        out["seqscan"] = pcts(lat)
        c.execute("DROP TABLE synth_vec")
    return out


# =========================================================================== phase 3: fits
def fit_power(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.maximum(np.asarray(y, float), 1e-9))
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return {"model": "power", "a": float(np.exp(a)), "b": float(b), "r2": float(r2)}


def fit_linear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return {"model": "linear", "a": float(a), "b": float(b), "r2": float(r2)}


def best_fit(x, y, min_r2: float = 0.6):
    """Power law vs linear (the simpler one wins ties); if neither explains the data (R^2 < min_r2) the honest model is
    'the cost does not depend on size over the measured range': a constant (median). A fitted slope through noise would
    extrapolate nonsense (the first run plotted an end-to-end latency curve plunging to zero)."""
    p, l = fit_power(x, y), fit_linear(x, y)
    f = p if p["r2"] >= l["r2"] - 0.02 else l
    alt = l["r2"] if f is p else p["r2"]
    if f["r2"] < min_r2:
        return {"model": "constant", "a": float(np.median(y)), "b": 0.0, "r2": f["r2"], "alt_r2": alt, "note": "no size trend detected (best R^2 < %.1f)" % min_r2}
    return f | {"alt_r2": alt}


def fit_per_item(x, y, min_x: float):
    """Proportional model y = b*x fitted on the large sizes only (small sizes are dominated by fixed overheads / RSS noise)."""
    ratios = [yy / xx for xx, yy in zip(x, y) if xx >= min_x]
    b = float(np.median(ratios))
    pred = np.array([b * xx for xx in x if xx >= min_x]); act = np.array([yy for xx, yy in zip(x, y) if xx >= min_x])
    r2 = 1 - float(((act - pred) ** 2).sum() / max(((act - act.mean()) ** 2).sum(), 1e-12))
    return {"model": "linear", "a": 0.0, "b": b, "r2": r2, "alt_r2": None, "note": f"proportional fit on sizes >= {int(min_x)}"}


def predict(f, x):
    if f["model"] == "constant":
        return f["a"] + 0 * np.asarray(x, float)
    y = f["a"] * np.asarray(x, float) ** f["b"] if f["model"] == "power" else f["a"] + f["b"] * np.asarray(x, float)
    return np.maximum(y, 0.0)


def phase_fit() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sti.store import PgStore

    real = json.loads((RES / "scaling_real.json").read_text())["checkpoints"]
    synth = json.loads((RES / "scaling_synth.json").read_text()) if (RES / "scaling_synth.json").exists() else None
    FIG.mkdir(parents=True, exist_ok=True)
    chunks = [r["chunks"] for r in real]
    docs = [r["n_docs"] for r in real]
    cpd = float(np.mean([r["chunks"] / r["n_docs"] for r in real]))
    spc = float(np.mean([r["sentences"] / r["chunks"] for r in real]))
    series = {
        "ingest_seconds_total (vs docs)": ("n_docs", docs, [r["ingest_seconds_total"] for r in real]),
        "rss_mb_delta (vs chunks)": ("chunks", chunks, [max(r["rss_mb_delta"], 1) for r in real]),
        "pg_total_mb (vs chunks)": ("chunks", chunks, [r["pg"]["database_bytes"] / 2**20 for r in real]),
        "exact_p50_ms (vs chunks)": ("chunks", chunks, [r["exact"]["p50"] for r in real]),
        "hnsw_p50_ms (vs chunks)": ("chunks", chunks, [r["hnsw"]["p50"] for r in real]),
        "hnsw_build_s (vs chunks)": ("chunks", chunks, [r["hnsw"]["build_seconds"] for r in real]),
        "pgvector_p50_ms (vs chunks)": ("chunks", chunks, [r["pgvector"]["p50"] for r in real]),
        "bm25_p50_ms (vs chunks)": ("chunks", chunks, [r["bm25"]["p50"] for r in real]),
        "e2e_rerank_p50_ms (vs chunks)": ("chunks", chunks, [r["e2e_rerank"]["p50"] for r in real]),
        "e2e_norerank_p50_ms (vs chunks)": ("chunks", chunks, [r["e2e_norerank"]["p50"] for r in real]),
    }
    fits = {}
    for name, (xn, xs, ys) in series.items():
        f = best_fit(xs, ys)
        fits[name] = f | {"x": xn, "points": list(zip(xs, ys))}
    synth_fits = {}
    if synth:
        S = [r["size"] for r in synth["sizes"]]
        for name, ys in {"exact_p50_ms": [r["exact"]["p50"] for r in synth["sizes"]],
                         "hnsw_p50_ms": [r["hnsw"]["p50"] for r in synth["sizes"]],
                         "hnsw_build_s": [r["hnsw_build_seconds"] for r in synth["sizes"]],
                         "hnsw_graph_mb": [max(r["hnsw_graph_mb"], 1) for r in synth["sizes"]]}.items():
            # graph memory is measured as an RSS delta, which is noisy at small sizes (25k -> 1 MB): fit per-vector on >= 50k
            synth_fits[name] = (fit_per_item(S, ys, 50000) if name == "hnsw_graph_mb" else best_fit(S, ys)) | {"points": list(zip(S, ys))}
        if synth["pg_synth"]:
            Sp = [r["size"] for r in synth["pg_synth"]]
            synth_fits["pg_index_build_s"] = best_fit(Sp, [r["index_build_seconds"] for r in synth["pg_synth"]]) | {"points": list(zip(Sp, [r["index_build_seconds"] for r in synth["pg_synth"]]))}
            synth_fits["pgvector_p50_ms"] = best_fit(Sp, [r["ef128"]["p50"] for r in synth["pg_synth"]]) | {"points": list(zip(Sp, [r["ef128"]["p50"] for r in synth["pg_synth"]]))}
            synth_fits["pg_index_mb"] = best_fit(Sp, [r["index_mb"] for r in synth["pg_synth"]]) | {"points": list(zip(Sp, [r["index_mb"] for r in synth["pg_synth"]]))}
            synth_fits["pg_table_mb"] = best_fit(Sp, [r["table_mb"] for r in synth["pg_synth"]]) | {"points": list(zip(Sp, [r["table_mb"] for r in synth["pg_synth"]]))}

    targets_docs = [1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]
    extrap = []
    for D in targets_docs:
        C = D * cpd
        row = {"docs": D, "chunks": int(C), "sentences": int(C * spc),
               "ingest_hours": round(predict(fits["ingest_seconds_total (vs docs)"], D) / 3600, 2),
               "postgres_gb": round(predict(fits["pg_total_mb (vs chunks)"], C) / 1024, 2),
               "exact_ms": round(predict(synth_fits.get("exact_p50_ms", fits["exact_p50_ms (vs chunks)"]) if synth else fits["exact_p50_ms (vs chunks)"], C), 2)}
        if synth:
            row["hnsw_ms"] = round(predict(synth_fits["hnsw_p50_ms"], C), 3)
            row["hnsw_build_min"] = round(predict(synth_fits["hnsw_build_s"], C) / 60, 2)
            row["hnsw_graph_gb"] = round(predict(synth_fits["hnsw_graph_mb"], C) / 1024, 2)
            row["vectors_gb"] = round(C * DIM * 4 / 2**30, 2)
            row["ram_total_gb_est"] = round(row["vectors_gb"] + row["hnsw_graph_gb"], 2)
            if "pg_index_build_s" in synth_fits:
                row["pg_index_build_min"] = round(predict(synth_fits["pg_index_build_s"], C) / 60, 2)
        extrap.append(row)

    # decision thresholds: where does each approach cross a latency budget?
    budget = 20.0
    thresholds = {}
    ex = synth_fits.get("exact_p50_ms") or fits["exact_p50_ms (vs chunks)"]
    if ex["model"] == "power" and ex["b"] > 0:
        c_budget = (budget / ex["a"]) ** (1 / ex["b"])
    else:
        c_budget = (budget - ex["a"]) / ex["b"]
    thresholds["exact_scan_exceeds_20ms_at_chunks"] = int(c_budget)
    thresholds["exact_scan_exceeds_20ms_at_docs"] = int(c_budget / cpd)
    thresholds["chunks_per_doc"] = round(cpd, 2)
    thresholds["sentences_per_chunk"] = round(spc, 2)

    out = {"series_fits": {k: {kk: vv for kk, vv in v.items()} for k, v in fits.items()}, "synthetic_fits": synth_fits,
           "extrapolation": extrap, "thresholds": thresholds, "real": real, "synthetic": synth}
    (RES / "scaling.json").write_text(json.dumps(out, indent=2))
    store = PgStore(DSN)
    store.set_analysis("scaling", json.loads(json.dumps(out)))
    store.pool.close()

    # ------------------------------------------------------------- plots
    def plot_series(ax, name, label, color, logx=True, logy=True, src=fits, extend_to=None):
        f = src[name]
        xs, ys = zip(*f["points"])
        ax.plot(xs, ys, "o-", color=color, label=f"{label} (measured)")
        hi = extend_to or max(xs) * 20
        gx = np.geomspace(min(xs), hi, 60)
        ax.plot(gx, predict(f, gx), "--", color=color, alpha=.6, label=(f"{label} fit: constant ≈ {f['a']:.3g}" if f["model"] == "constant" else f"{label} fit: {f['model']} b={f['b']:.2f} R²={f['r2']:.3f}"))
        if logx: ax.set_xscale("log")
        if logy: ax.set_yscale("log")

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    ax = axes[0, 0]; plot_series(ax, "ingest_seconds_total (vs docs)", "cumulative ingest", "#266a56", logx=True, logy=True)
    ax.set_title("Ingest time vs documents"); ax.set_xlabel("documents"); ax.set_ylabel("seconds"); ax.legend(fontsize=7)
    ax = axes[0, 1]; plot_series(ax, "pg_total_mb (vs chunks)", "Postgres DB size (MB)", "#b86228")
    ax.set_title("Postgres size vs chunks"); ax.set_xlabel("chunks"); ax.set_ylabel("MB"); ax.legend(fontsize=7)
    ax = axes[0, 2]; plot_series(ax, "rss_mb_delta (vs chunks)", "process RAM delta (MB)", "#7a401b")
    ax.set_title("Serving RAM vs chunks"); ax.set_xlabel("chunks"); ax.set_ylabel("MB"); ax.legend(fontsize=7)
    ax = axes[1, 0]
    for nm, lb, col in (("exact_p50_ms (vs chunks)", "exact scan", "#c0392b"), ("hnsw_p50_ms (vs chunks)", "hnswlib", "#266a56"),
                        ("pgvector_p50_ms (vs chunks)", "pgvector", "#2c6fbb"), ("bm25_p50_ms (vs chunks)", "BM25", "#8e44ad")):
        plot_series(ax, nm, lb, col, extend_to=2_000_000)
    ax.set_title("Similarity-search latency p50 vs chunks (real data, extrapolated)"); ax.set_xlabel("chunks"); ax.set_ylabel("ms"); ax.legend(fontsize=6)
    ax = axes[1, 1]
    for nm, lb, col in (("e2e_norerank_p50_ms (vs chunks)", "end-to-end, no rerank", "#266a56"), ("e2e_rerank_p50_ms (vs chunks)", "end-to-end + cross-encoder", "#c0392b")):
        plot_series(ax, nm, lb, col, extend_to=200_000)
    ax.set_title("End-to-end search latency p50"); ax.set_xlabel("chunks"); ax.set_ylabel("ms"); ax.legend(fontsize=7)
    ax = axes[1, 2]
    tp = [(r["n_docs"], r["topics"]) for r in real if "topics" in r]
    if tp:
        ax.plot([t[0] for t in tp], [t[1]["n_topics"] for t in tp], "o-", color="#266a56", label="topics found")
        ax2 = ax.twinx(); ax2.plot([t[0] for t in tp], [t[1]["NMI_vs_area"] for t in tp], "s--", color="#b86228", label="NMI vs gold area")
        ax2.set_ylabel("NMI"); ax2.set_ylim(0, 1)
        ax.set_title("Topic count and quality vs documents"); ax.set_xlabel("documents"); ax.set_ylabel("topics")
    fig.tight_layout(); fig.savefig(FIG / "scaling_real.png", dpi=130); plt.close(fig)

    if synth:
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
        S = [r["size"] for r in synth["sizes"]]
        axes[0].plot(S, [r["exact"]["p50"] for r in synth["sizes"]], "o-", label="exact scan", color="#c0392b")
        axes[0].plot(S, [r["hnsw"]["p50"] for r in synth["sizes"]], "o-", label="hnswlib ef=128", color="#266a56")
        if synth["pg_synth"]:
            axes[0].plot([r["size"] for r in synth["pg_synth"]], [r["ef128"]["p50"] for r in synth["pg_synth"]], "s-", label="pgvector HNSW", color="#2c6fbb")
        axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_title("Query latency p50 (ms) vs vectors"); axes[0].legend(); axes[0].set_xlabel("vectors")
        axes[1].plot(S, [r["hnsw"]["recall@10"] for r in synth["sizes"]], "o-", color="#266a56", label="hnswlib ef=128")
        if synth["pg_synth"]:
            axes[1].plot([r["size"] for r in synth["pg_synth"]], [r["ef128"]["recall@10"] for r in synth["pg_synth"]], "s-", color="#2c6fbb", label="pgvector ef=128")
            axes[1].plot([r["size"] for r in synth["pg_synth"]], [r["ef40"]["recall@10"] for r in synth["pg_synth"]], "s:", color="#2c6fbb", label="pgvector ef=40")
        axes[1].set_xscale("log"); axes[1].set_ylim(0.5, 1.01); axes[1].set_title("Recall@10 vs exact"); axes[1].legend(); axes[1].set_xlabel("vectors")
        if synth["ef_sweep"]:
            pts = synth["ef_sweep"]["points"]
            axes[2].plot([p["p50"] for p in pts], [p["recall@10"] for p in pts], "o-", color="#266a56")
            for p in pts: axes[2].annotate(f"ef={p['ef']}", (p["p50"], p["recall@10"]), fontsize=7)
            axes[2].set_xlabel("p50 ms"); axes[2].set_ylabel("recall@10"); axes[2].set_title(f"HNSW recall/latency trade-off @ {synth['ef_sweep']['size']:,} vectors")
        axes[3].plot(S, [r["hnsw_build_seconds"] for r in synth["sizes"]], "o-", label="hnswlib build (s)", color="#266a56")
        if synth["pg_synth"]:
            axes[3].plot([r["size"] for r in synth["pg_synth"]], [r["index_build_seconds"] for r in synth["pg_synth"]], "s-", label="pgvector CREATE INDEX (s)", color="#2c6fbb")
        axes[3].set_xscale("log"); axes[3].set_yscale("log"); axes[3].set_title("Index build time"); axes[3].legend(); axes[3].set_xlabel("vectors")
        fig.tight_layout(); fig.savefig(FIG / "scaling_synthetic.png", dpi=130); plt.close(fig)
    print(json.dumps({"thresholds": thresholds, "extrapolation": extrap}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["real", "synthetic", "fit", "all"], default="all")
    ap.add_argument("--max-docs", type=int, default=6600)
    ap.add_argument("--checkpoints", default="100,250,500,1000,1500,2000,3000,4000,5000,6600")
    ap.add_argument("--refit-at", default="250,1000,2000,4000,6600")
    ap.add_argument("--sizes", default="10000,25000,50000,100000,200000,500000")
    ap.add_argument("--pg-max", type=int, default=200000)
    a = ap.parse_args()
    cps = [int(x) for x in a.checkpoints.split(",") if int(x) <= a.max_docs]
    if a.phase in ("real", "all"):
        phase_real(a.max_docs, cps, [int(x) for x in a.refit_at.split(",")])
    if a.phase in ("synthetic", "all"):
        phase_synth([int(x) for x in a.sizes.split(",")], a.pg_max)
    if a.phase in ("fit", "all"):
        phase_fit()


if __name__ == "__main__":
    main()
