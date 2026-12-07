# 04 — Scaling analysis: how cost grows with the amount of data

**Question asked:** *when a particular amount of data is already stored, what does indexing and similarity search cost, which way is the
curve heading, and when do we have to change approach?*

Source: `scripts/scaling_analysis.py` → `data/results/scaling_real.json`, `scaling_synth.json`, `scaling.json` (also stored in Postgres,
`analysis_results` key `scaling`, shown on the Insights tab). Figures: `docs/figures/scaling_real.png`, `docs/figures/scaling_synthetic.png`.
Machine: 4 vCPU, 15 GB RAM, PostgreSQL 16 + pgvector on the same host, no GPU.

## 1. Method (and what is real vs. extrapolated)

| Part | What was done | Trust level |
|---|---|---|
| **Real** (10 checkpoints, 100 → 6,600 documents) | The real arXiv pool was ingested incrementally through the production pipeline into a scratch tenant `scale-lab` (13,342 chunks, 52,865 sentences). At each checkpoint: cumulative ingest time, process RSS, Postgres size, exact scan / HNSW / pgvector / BM25 latency (150 queries, p50/p95), recall@10 against exact, end-to-end search latency with and without the cross-encoder. Topics were refit at 250 / 1,000 / 2,000 / 4,000 / 6,600 docs. | Measured |
| **Synthetic** (10 k → 500 k vectors) | Real chunk vectors replicated with small Gaussian noise (σ = 0.015, re-normalised) up to the target size; exact scan, hnswlib (M = 16, efC = 150, ef = 128), pgvector HNSW (up to 200 k), ef sweep, filter-selectivity sweep. | Measured, but on *synthetic* vectors: near-duplicates make ANN recall look different from a natural corpus. Latency of exact scan is data-independent; HNSW recall is not. |
| **Fits / extrapolation** (to 1 M documents) | Power law `y = a·x^b` vs linear `y = a + b·x` by R² (simpler wins ties). **If neither reaches R² ≥ 0.6 the model is a constant** (no size trend detectable), not a fitted slope. | Model, not measurement. Everything beyond 6.6 k documents (real) / 500 k chunks (synthetic) is extrapolation. |

Ratios measured on the real data: **2.01 chunks per document, 3.95 sentences per chunk** (≈ 8 sentences per document).

## 2. Measured curves (real data)

| docs | chunks | cumulative ingest | exact p50 | HNSW p50 | HNSW recall@10 | pgvector p50 | BM25 p50 | search, no rerank p50 | search + rerank p50 | Postgres | process RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 203 | 10 s | 0.013 ms | 0.039 | 1.000 | 1.34 | 0.07 | 35 ms | 242 ms | 144 MB | 511 MB |
| 500 | 1,012 | 53 s | 0.037 | 0.074 | 1.000 | 1.69 | 0.41 | 37 | 256 | 153 | 1,054 |
| 1,000 | 1,992 | 112 s | 0.029 | 0.105 | 0.999 | 2.13 | 0.80 | 37 | 352 | 162 | 1,058 |
| 2,000 | 4,013 | 298 s | 0.047 | 0.141 | 0.998 | 1.84 | 0.91 | 39 | 246 | 187 | 1,139 |
| 4,000 | 8,067 | 710 s | 0.162 | 0.177 | 0.994 | 1.94 | 2.07 | 41 | 252 | 254 | 1,287 |
| 6,600 | 13,342 | 1,248 s | 0.256 | 0.157 | 0.998 | 2.16 | 3.62 | 40 | 240 | 371 | 1,458 |

(All checkpoints are in `scaling.json → real`.) The demo tenant (1,164 documents, 4,497 chunks) sits just above the 1,000-document row.

### Fitted trends

| quantity | model | fit | reading |
|---|---|---|---|
| cumulative ingest time vs documents | power, b = 1.175 | R² 0.997 | slightly super-linear: ≈ 0.11 s/doc (cumulative average) at 1 k docs, 0.19 s/doc at 6.6 k. **Ingest, not search, is the bottleneck.** |
| Postgres size vs chunks | linear, +0.0184 MB/chunk (+ 130 MB fixed) | R² 0.964 | ≈ 19 KB per chunk ≈ 37 KB per document (sentences + embeddings dominate: the `sentences` table is 82 MB of the 150 MB at 1.2 k docs) |
| exact scan vs chunks | linear (≈ 1.9·10⁻⁵ ms/chunk) | R² 0.969 | at 500 k synthetic vectors: 31 ms |
| exact scan vs vectors (synthetic 10 k–500 k) | power, b = 1.27 | R² 0.978 | slightly worse than linear once the matrix no longer fits in cache |
| HNSW query vs chunks | power, b = 0.35 (real); b = 0.14 (synthetic) | R² 0.96 / 0.80 | ≈ 0.15 → 0.25 ms from 13 k to 500 k vectors: effectively flat |
| HNSW build vs vectors | power, b = 1.14 | R² 0.998 | 46 s for 500 k vectors |
| HNSW memory | proportional, 1.63 KB/vector (on ≥ 50 k) | R² 1.00 | 815 MB for 500 k (graph + its own vector copy) |
| BM25 query vs chunks | power, b = 0.93 | R² 0.973 | **grows ~linearly:** 3.6 ms at 13 k chunks → ≈ 33 ms at 150 k chunks, so BM25, not HNSW, becomes the retrieval bottleneck at scale |
| pgvector (real, in-DB index) vs chunks | constant ≈ 2.0 ms | R² 0.08 | no size trend over 0.2 k–13 k chunks |
| end-to-end search, **no rerank** | constant ≈ 39 ms | R² 0.51 | embedding the query (≈ 6 ms) + Python overhead dominate; nothing grows visibly |
| end-to-end search, **+ cross-encoder** | constant ≈ 254 ms | R² 0.09 | **set by the reranker (top-30 passages), not by corpus size** |
| process RSS vs chunks | linear, R² 0.73 | noisy | dominated by the ONNX models (≈ 0.5 GB) and allocator behaviour; use the analytic estimate below for planning |
| topics | see §4 | — | granularity depends on corpus size |

## 3. Extrapolated trajectory (model, not measurement)

Per-document constants: 2.01 chunks, 3.95 sentences/chunk. RAM = chunk vectors (384 × 4 B) + HNSW index (1.63 KB/vector).

| documents | chunks | ingest (4 vCPU, one process) | Postgres | exact-scan p50 | HNSW p50 | HNSW build | pgvector index build | RAM for vectors + HNSW |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 2 k | 0.04 h | 0.16 GB | 0.02 ms | 0.13 ms | < 1 s | < 1 s | < 0.01 GB |
| 10,000 | 20 k | 0.55 h | 0.49 GB | 0.38 ms | 0.18 ms | 1 s | 6 s | 0.06 GB |
| 50,000 | 101 k | 3.6 h | 1.9 GB | 2.9 ms | 0.22 ms | 7 s | 32 s | 0.30 GB |
| 100,000 | 201 k | 8.2 h | 3.7 GB | 7.1 ms | 0.25 ms | 16 s | 66 s | 0.61 GB |
| 500,000 | 1.0 M | 54 h | 18 GB | 55 ms | 0.31 ms | 98 s | 6.0 min | 3.0 GB |
| 1,000,000 | 2.0 M | 123 h | 36 GB | 133 ms | 0.34 ms | 3.6 min | 12.5 min | 6.1 GB |

Rows ≥ 100 k documents are extrapolations from fits on ≤ 6.6 k real documents (ingest, Postgres) or ≤ 500 k synthetic vectors (search, builds).
Treat them as order-of-magnitude. In particular: the ingest line assumes the same machine and a single worker; embedding is the
cost and parallelises across processes.

## 4. What the curves mean: decision thresholds

1. **Up to ≈ 50 k chunks (~25 k documents) the index choice does not matter.** An exact scan is < 1 ms and exact by definition. HNSW
   is used by default because it costs nothing at this size and keeps latency flat as data arrives. For tenants of ≤ 2,000 chunks the
   code skips HNSW and scans exactly.
2. **The exact scan crosses a 20 ms budget at ≈ 450 k chunks (≈ 225 k documents).** That is where ANN becomes *necessary* rather than optional.
3. **HNSW stays ≈ 0.25 ms up to 500 k vectors, but its recall decays with size at a fixed `ef`:** 0.999 (10 k) → 0.979 (100 k) →
   0.973 (200 k) → 0.911 (500 k) at ef = 128. The recall/latency trade-off at 500 k vectors:

   | ef | 16 | 32 | 64 | 128 | 256 | 512 |
   |---|---|---|---|---|---|---|
   | p50 ms | 0.06 | 0.09 | 0.14 | 0.25 | 0.47 | 0.90 |
   | recall@10 | 0.54 | 0.67 | 0.80 | 0.91 | 0.96 | 0.975 |

   Rule of thumb from the data: **past ≈ 100 k chunks raise `ef` (256–512, still < 1 ms) instead of accepting the recall loss.** The
   default (ef = 128) is fine for the demo and for tenants up to ≈ 100 k chunks (≈ 50 k documents).
4. **The end-to-end latency budget is the cross-encoder, not the index** (≈ 254 ms of ≈ 300 ms). Growing the corpus 50× changes
   retrieval by < 1 ms but nothing changes the reranker's cost, which is set by `reranker_top_n`. To go faster, rerank fewer
   candidates (tuning showed top-15/25/40 differ by < 0.01 quality) — not a different index.
5. **BM25 grows linearly** (3.6 ms at 13 k chunks; ≈ 33 ms projected at 150 k) and is the first retrieval component that will
   cost visible time; the in-memory postings are the thing to shard or replace beyond ≈ 100 k chunks.
6. **Ingest is the real capacity limit:** ≈ 0.19 s/document → ~19,000 documents/hour/process on 4 vCPU, i.e. 8 h to build 100 k documents
   from scratch. Plan bulk loads as batch jobs; the incremental path (one document at a time) is fine for normal use.
7. **Postgres size:** ≈ 37 KB/document. 1 M documents ≈ 36 GB; the `sentences` table (per-sentence embeddings) is the largest
   consumer. If storage matters, sentence embeddings are the first thing to drop or quantise.
8. **Memory:** vectors + HNSW ≈ 6 GB for 1 M documents, plus ≈ 1 GB baseline for the models and Python. Fits a 16 GB machine well
   past 500 k documents; startup rebuild (reading vectors from Postgres and rebuilding HNSW) takes ≈ 2 s at 1 k documents and
   scales like the build line (the HNSW build alone is ≈ 1.6 min at 500 k documents).

### Filtered search (tenant/topic/metadata filters)

Measured at 500 k vectors:

| selectivity (share of vectors allowed) | exact scan over allowed rows | HNSW with in-index filter | HNSW then post-filter (ef 128) |
|---|---|---|---|
| 50 % | 26 ms | 0.8 ms, recall 0.998 | 0.3 ms, recall 0.995 |
| 10 % | 2.3 ms | 2.6 ms, recall 1.00 | 0.3 ms, **recall 0.92** |
| 1 % | **0.2 ms** | 20 ms, recall 1.00 | 0.3 ms, **recall 0.10** |
| 0.1 % | **0.013 ms** | 89 ms, recall 1.00 | 0.3 ms, **recall 0.003** |

Post-filtering silently returns almost nothing for selective filters; in-index filtering gets slow when the filter is very selective;
the exact scan of the allowed rows wins below ≈ 10 %. The production rule (`index.py`) is: exact scan of the allowed rows when
`allowed ≤ max(1500, 5 % of n)`, in-index filter otherwise — consistent with this table.

### Topic count vs corpus size

| documents | refit time | leaf topics | themes | NMI vs area | outlier rate |
|---:|---:|---:|---:|---:|---:|
| 250 | 16 s | 39 | 11 | 0.61 | 1.6 % |
| 1,000 | 16 s | 39 | 11 | 0.52 | 1.5 % |
| 2,000 | 19 s | 24 | 8 | 0.51 | 1.5 % |
| 4,000 | 37 s | 23 | 8 | 0.49 | 1.5 % |
| 6,600 | 48 s | 25 | 8 | 0.49 | 1.5 % |

**Topic granularity is not stable as data grows:** the minimum cluster size scales as `n_sentences / 250`, so the same
subject areas are described by *fewer, coarser* topics at 6.6 k documents than at 1 k (39 → 25). NMI against the 12 coarse areas
drifts down slowly (0.52 → 0.49) rather than collapsing. (The 1,164-document demo tenant has 48 leaf topics: 19 k sentences give a minimum cluster size of 76, versus 211 for 52.9 k sentences.) Refit cost grows ≈ linearly in sentences
(48 s for 52 k sentences); refits run offline (`POST /api/admin/refit`) and keep topic ids stable.

## 5. pgvector as a dense backend — measured, with an unresolved anomaly

| vectors | CREATE INDEX | index size | planner uses the index by default? | query p50 (index forced) | recall@10 (ef 128 / 40) | sequential scan p50 |
|---:|---:|---:|---|---:|---|---:|
| 10 k | 2.9 s | 19.5 MB | yes | 1.4 ms | 0.998 / 0.985 | 0.76 ms |
| 25 k | 7.3 s | 48.8 MB | yes | 1.7 ms | 1.00 / 0.967 | 0.95 ms |
| 50 k | 14 s | 97.7 MB | **no** | 47 ms | 0.997 / 0.973 | 45 ms |
| 100 k | 32 s | 195 MB | **no** | 48 ms | 0.990 / 0.938 | 45 ms |
| 200 k | 68 s | 391 MB | **no** | 49 ms | 0.972 / 0.850 | 49 ms |

Two findings and one open question:

* **From ≈ 50 k rows the PostgreSQL planner stops choosing the HNSW index by default** (the plan is a sequential scan) in this
  configuration, so a naive `ORDER BY embedding <=> $1 LIMIT 10` costs ≈ 45–50 ms. The index must be forced
  (`enable_seqscan = off`) or the planner tuned.
* **Open question (not resolved):** even with the index forced, the benchmark measured ≈ 47–49 ms from 50 k rows, equal to the sequential
  scan, while recall (< 1.0 at ef 40) shows the index *was* traversed. A separate check with 100 k *random* vectors on the same server
  gave **1.7 ms** (`EXPLAIN ANALYZE`, index scan). Plausible causes — the near-duplicate structure of the synthetic vectors
  (jittered copies of 13 k real vectors), and the default `shared_buffers = 128 MB` being smaller than the 195 MB index — were not
  isolated. **We therefore do not claim a pgvector latency beyond 25 k vectors**; at the real scale of the demo (13 k chunks) it is a
  steady ≈ 2 ms.
* **Consequence for design:** hnswlib in RAM (rebuilt from Postgres at start) is the serving index; pgvector is kept as an
  alternative backend (`dense_backend = pgvector`) and as the durable store of the vectors. This is also why startup rebuild matters
  (§4.8).

## 6. Caveats

* One machine, one process, 4 vCPU; numbers move with hardware (the cross-encoder in particular).
* Synthetic vectors are jittered copies of real ones; real corpora at 500 k chunks will have different ANN recall (more diverse →
  usually *lower* recall at fixed ef, i.e. the §4.3 advice errs on the safe side but should be re-measured on real data before relying on it).
* Extrapolations past the measured range assume the fitted model continues; the BM25 and ingest lines are the least certain.
* Queries were English titles from the same distribution as the corpus; latency for very long queries was not scaled.
