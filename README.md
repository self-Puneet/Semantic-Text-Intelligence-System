# Semantic Text Intelligence System

Semantic search, personalised recommendations and automatic topic discovery over a customer's text — one modular
service on **PostgreSQL + pgvector**, with **JWT-authenticated** tenant users and a small React UI.

| | |
|---|---|
| Ingest | clean → de-duplicate (SHA-256 + MinHash/LSH) → structure-aware chunking → sentence & chunk embeddings → soft topics → **PostgreSQL** |
| Search | dense (HNSW) + BM25 → RRF → cross-encoder rerank → named score vector + blend profile → MMR → document grouping |
| Personalisation | multi-interest user vectors, session vector, topic affinity, decay, exploration slot, cold start |
| Organisation | UMAP+HDBSCAN soft topics with themes, related documents, topic pages |
| Storage | everything durable lives in Postgres (documents, chunks, sentences, pgvector embeddings, topics, events, profiles, refresh tokens); RAM holds only derived indexes rebuilt at startup (≈2 s) |
| Auth | bcrypt passwords, HS256 JWT access tokens (tenant + role in claims), rotating refresh tokens, per-tenant isolation |

## Quick start (local)
```bash
pip install -r requirements.txt
# PostgreSQL 16 + pgvector with role/db "sti" (see docs/07_deployment.md), then:
python scripts/seed_db.py --reset        # 1,164 docs + 13 users + 570 events  (~6 min)
./run.sh                                  # http://localhost:8000  (demo accounts on the sign-in page, password demo1234)
pytest                                    # 100+ tests
```
Deploy to a VM in one command: `bash deploy/deploy.sh` (see `docs/07_deployment.md`).

## Repository map
```
src/sti/        text_utils, segmentation, dedup, chunking, embeddings, rerank, sparse(BM25), topics, index,
                personalization, clustering, scoring, pipeline (System), store (PostgreSQL), auth (JWT), db/schema.sql
api/main.py     FastAPI: auth, search, feed, events, documents, demo samples, topics, insights (+ serves frontend/dist)
frontend/       React + Vite + Tailwind: Sign-in · Search · For you · Add content · Topics · Insights
scripts/        fetch_corpus, build_corpus, seed_db, evaluate, tune_blend, scaling_analysis
data/demo/      the demo corpus, held-out "un-entered" samples, users, historic events, manifest
deploy/         deploy.sh (Postgres + pgvector + nginx + systemd)
docs/           01…08 structured documentation (see below)   · tests/  pytest suite
```

## Documentation (`docs/`, also concatenated in `docs/FULL_REPORT.md`)
1. `01_overview_and_changes.md` — what was wrong, what changed, architecture as built
2. `02_dataset.md` — corpus, held-out demo data, users and events
3. `03_metrics.md` — every metric and formula, and how it is calculated
4. `04_scaling_analysis.md` — growth curves, fits, extrapolation, index-sizing guidance
5. `05_core_ai_findings.md` — corner cases found by testing, fixes, ablations, results
6. `06_demo_script.md` — a step-by-step live demo including the un-entered data
7. `07_deployment.md` · 8. `08_api_reference.md`
