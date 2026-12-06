# 01 — Overview: what the system is, what was wrong, what changed

## 1. The system in one paragraph

A multi-tenant **semantic text intelligence** service. A customer (tenant) sends it text (articles, papers, posts, reviews). The service
cleans and de-duplicates it, splits it into structure-aware **chunks and sentences**, embeds everything into one shared vector space,
discovers **soft topics** (a document can be 60 % one topic, 40 % another), and then answers three questions:
*"find things like this"* (hybrid semantic + keyword **search**, cross-encoder re-ranked), *"what should this user see next?"*
(**personalised feed** from multi-interest user vectors) and *"how is my content organised?"* (topics, themes, related documents).
Architecture A (modular monolith) of the design spec: one process, one database.

```
                ┌────────────────────────── FastAPI (JWT: tenant+user from token) ──────────────────────────┐
 write path     │ clean → validate → dedup → chunk → embed → soft topics ──► PostgreSQL (write-through)       │
 read path      │ query → embed → [HNSW dense ‖ BM25] → RRF → cross-encoder → score vector → MMR → docs       │
 feed           │ user interests → dense search per interest → RRF → blend → seen penalty → MMR → quota       │
                └──── RAM: HNSW graph · BM25 postings · profile cache (derived; rebuilt from Postgres, ~2 s) ┘
 PostgreSQL 16 + pgvector = system of record: tenants, users, refresh_tokens, documents, chunks, sentences,
 topics, topic_assignments, events (append-only), user_profiles, user_interests, search_log, analysis_results
```

## 2. The 11 requests and what was done

| # | Request | What was done | Where |
|---|---|---|---|
| 1 | Data must be in **Postgres**, not files | Pickle cache deleted. New schema (`src/sti/db/schema.sql`) + repository (`src/sti/store.py`). Every ingest is one transaction (document + chunks + sentences + embeddings as pgvector). Topics, assignments, events, profiles, refresh tokens, search log all persisted. In-RAM HNSW/BM25 are *derived* and rebuilt from Postgres at startup. pgvector HNSW index also available as a dense backend. | `store.py`, `pipeline.py`, `db/schema.sql` |
| 2 | Dataset was weird/unusable | Replaced with real arXiv abstracts (1,008) + Wikipedia articles (156): clean prose, ground-truth labels, real dates. | `docs/02_dataset.md` |
| 3 | Dataset size suited to a demo | 1,164 docs / 4.5k chunks / 19k sentences: seeds in ≈6 min, searches in ≈0.2–0.5 s, big enough that ANN, topics and personalisation behave non-trivially. | `docs/02_dataset.md` §2 |
| 4 | Curve / trajectory analysis: how much data → index/search cost | `scripts/scaling_analysis.py`: ingest the real pool incrementally to 6.6k docs, measure ingest, RAM, Postgres size, HNSW build, exact/HNSW/pgvector/BM25 latency and recall; push vectors to 500k synthetically; power-law/linear fits; extrapolation; decision thresholds; plots. | `docs/04_scaling_analysis.md`, Insights tab |
| 5 | All metrics and how calculated | Every metric and formula (evaluation + system maths). | `docs/03_metrics.md` |
| 6 | Un-entered data for the demo | 88 held-out items (fresh papers, cross-field papers, long articles, messy HTML, duplicates, outlier, rejects) ingestible with one click, each with its expected outcome. | `docs/06_demo_script.md` |
| 7 | Find missing points in the core and fix/introduce | 30+ defects found by reading + testing, fixed (list and evidence in doc 05): encoder prefixes, tokenizer mismatch, O(N) hot paths, no reranker, no outlier floor, no delete/update, feed ignoring hidden items, unused exploration slot, language/garbage input, etc. | `docs/05_core_ai_findings.md` |
| 8 | Dataset size etc. chosen by me | See §3 of doc 02. | |
| 9 | Simplify the frontend; JWT for tenant sessions | 5 tabs (Search, For you, Add content, Topics, Insights) + sign-in. Landing/Integration/Demo pages removed. JWT access+rotating refresh tokens, bcrypt, tenant from token, admin role. | `frontend/`, `src/sti/auth.py`, `api/main.py`, doc 08 |
| 10 | One tenant is enough | Single tenant `nexio-hub` with 12 users (admin, 10 personas, 1 cold-start). | doc 02 §4 |
| 11 | Update/reframe the AI core by testing | Evaluation harness + blend tuning on held-out queries; ablations of header, chunk size, encoder, normalisation, MMR, rerank. | `scripts/evaluate.py`, `scripts/tune_blend.py` |
| – | Deploy on the VM with Postgres | `deploy/deploy.sh` (see doc 07 for what could and could not be done from the build sandbox). | doc 07 |

## 3. What changed in the AI core (summary — details and evidence in doc 05)

* **Embeddings**: stopped applying E5-style `query:`/`passage:` prefixes to MiniLM (not trained with them); batched embedding calls; LRU query cache.
* **Chunking**: structure-aware (headings → sections, never crossed), contextual header (`title — section`) embedded with the chunk,
  `b_max` 256→180 so chunks fit the encoder window, small-paragraph merging (no more 6-token chunks), sentence splitter with abbreviations and a hard-split for unpunctuated runs.
* **Text hygiene**: HTML/markdown/URL/zero-width cleaning, English check, length limits, typed rejections (`empty`, `too_short`, `unsupported_language`).
* **Dedup**: LSH-banded MinHash (O(1) candidate lookup instead of O(N) Python loop); canonical-text shingling so cosmetic edits don't hide duplicates.
* **Index**: incremental append instead of O(N²) `vstack`; O(1) removal with tombstones and auto-compaction; in-index filtering with exact fallback; Porter2-stemmed BM25 using the *same* analyzer for queries and documents; cached average length.
* **Search**: added the **cross-encoder re-ranker**, absolute query confidence (κ), best-sentence evidence, document grouping, re-tuned blend weights.
* **Topics**: outlier floor learned at fit time (the "about nothing we know" pool), stable topic ids across refits, two-level themes, adaptive `min_cluster_size`.
* **Personalisation/feed**: hidden/saved/own items never shown, seen-penalty, the `exploration_epsilon` slot actually implemented, topic quota enforced, cold-start spread over themes, search events recorded, profile rebuild from the event log.
* **Missing capabilities added**: document **delete** and **update-in-place** (re-embed only changed chunks), right-to-be-forgotten, search log, auth.
