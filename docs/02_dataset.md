# 02 — Dataset: what it is, why it was chosen, how it was built

## 1. Why the old data had to go

The first version of the project used 20 Newsgroups plus Amazon reviews. Reading the raw files shows why the user's
complaint ("many unnecessary things come in it that make the data unusable") is correct:

| Problem in the old data | Effect on the system |
|---|---|
| Usenet headers (`From:`, `Path:`, `Organization:`), quoted replies (`> ...`), signatures, e-mail addresses | Topics were learned from boilerplate ("writes", "article", "edu"); BM25 matched on header tokens |
| Review spam, star-rating words, repeated product names | Topic clusters of "great product / works fine" with no semantic content |
| No ground truth beyond the newsgroup name (which is itself noisy: many posts are off-topic) | Impossible to *measure* topic or retrieval quality |
| No real timestamps | Freshness scoring could not be demonstrated |
| Very short texts mixed with very long ones, no structure | Chunking and sentence-level topics barely exercised |

So the data was **replaced, not cleaned**: a new corpus was assembled from public sources that are already clean prose,
carry trustworthy labels and have real timestamps. All raw 20NG / Amazon files and the pickle cache were deleted from the
branch.

## 2. The corpus (single demo tenant `nexio-hub`)

| Source | What | Docs in tenant | Why it is in |
|---|---|---|---|
| **arXiv** (public API, no key) | Real paper titles + abstracts from Jan–Nov 2026, 12 research areas | **1,008** (84 per area, 14 per area per month) | Clean English prose; **ground-truth labels** from arXiv categories (a paper cross-listed in two areas is genuinely a two-topic document); real publication dates for freshness; natural cross-field vocabulary overlap that makes topic separation non-trivial |
| **Wikipedia** (public API) | Long, sectioned explanatory articles on the same 12 areas, `==Heading==` → `## Heading`, reference/see-also sections dropped, capped at ~9k characters | **156** (≈13 per area) | Exercises *structure-aware chunking* (never cross a heading, heading path stored as `section`), long documents (up to ~15k chars → 10+ chunks each), passage-level retrieval |
| **Total** | | **1,164 documents → 4,497 chunks → 18,978 sentences → 526k tokens** | |

The 12 areas (the *taxonomy*; it is used only to build and evaluate the corpus — the system never sees these labels and
discovers its own topics from the text):

`nlp` Natural Language Processing · `cv` Computer Vision · `ml` Machine Learning · `robotics` · `security` · `systems`
(distributed/OS/DB) · `quantum` · `condmat` Condensed Matter · `astro` Astrophysics · `genomics` · `neuro` · `econ`.

Document length: min 510 chars, median 1,487, p90 9,174, max 14,852 — i.e. a deliberate bimodal mix of
abstract-length and article-length text.

### Why this size (1,164 documents)

* **Large enough to be non-trivial.** 4.5k chunks / 19k sentences is past the point where brute-force vs. HNSW,
  BM25-vs-dense, topic discovery (UMAP+HDBSCAN on 19k points) and personalisation behave differently from a toy set.
  25 discovered topics in 6 themes for 12 areas is a realistic granularity.
* **Small enough for a live demo.** Cold start of the API (load from Postgres → rebuild HNSW + BM25 in RAM) takes
  ~1 s; ingest of a new document ~0.1–0.3 s; a search ~0.15 s (≈0.5 s with the cross-encoder re-ranker). A full re-seed
  from scratch takes ~6 min on a 4-vCPU box, so the demo can always be reset.
* **Growth is studied separately.** The remaining 5,689 arXiv papers (not in the demo tenant) plus synthetic vector
  expansion are used by the scaling study (`docs/04_scaling_analysis.md`) to answer "what happens at 10×, 100×, 1000×".

## 3. Held-out “un-entered” data for the live demo (`data/demo/holdout.jsonl`, 88 items)

These are **deliberately not ingested**. In the UI they appear under *Add content → Demo samples*; clicking one ingests it
live. Each has an `expect` sentence describing what should happen, so the presenter and the audience can check.

| Kind | Count | What it demonstrates |
|---|---|---|
| `fresh_in_domain` | 60 (5 per area) | A new paper is chunked, embedded, assigned soft topics and is searchable in <1 s; its leading topic is the right area for ≈ 70 % of them (measured, docs/06); it surfaces in a matching persona's feed only sometimes (3 of 11 personas in testing) |
| `cross_field` | 8 | Papers cross-listed in two areas → topic weight is spread over several topics (soft topics); the second area appears among the top-3 topics for only some (docs/06 lists the reliable ones) |
| `long_article` | 12 (1 per area) | Sectioned Wikipedia article → many chunks, each with its `section` path; passage-level hits |
| `short_note` | 1 | Very short text → a single chunk; being generic meta-text, it is flagged as an outlier (a known hard case, docs/05 §5) |
| `messy_html` | 1 | HTML, entities, links, emoji, `<script>` → cleaned; `<h2>` become section headings |
| `exact_duplicate` | 1 | Byte-identical copy of an ingested doc → linked, **not** re-indexed |
| `near_duplicate` | 1 | Upper-cased / lightly edited repost → MinHash catches it → linked |
| `outlier` | 1 | A sourdough recipe → accepted, flagged "outside known topics", searchable on its own subject, never recommended in a feed and never shown for research queries |
| `non_english` | 1 | Spanish → rejected with a clear reason (encoder is English-only) |
| `too_short`, `empty` | 2 | Rejected with a machine-readable code (HTTP 422) |

## 4. Users and interaction history

`data/demo/users.json` — **one admin, eleven persona users, one cold-start user** (single tenant, as requested):

| username | persona (areas, primary first) |
|---|---|
| admin | tenant administrator (can delete documents, refit topics) |
| alice | NLP researcher (nlp, ml) |
| bruno | Computer-vision engineer (cv, robotics) |
| chen | Roboticist (robotics, ml) |
| dana | Security engineer (security, systems) |
| emre | Infrastructure engineer (systems, security) |
| farah | Quantum physicist (quantum, condmat) |
| gita | Astrophysicist (astro, condmat) |
| hiro | Bioinformatician (genomics, neuro) |
| ines | Computational neuroscientist (neuro, ml) |
| jonas | Quant economist (econ, ml) |
| kira | ML generalist (ml, nlp, cv) |
| leo | **new visitor, no history** (demonstrates cold start) |

All demo accounts share the demo password `demo1234` (set `STI_DEMO_PASSWORD`; set `STI_DEMO_MODE=0` to hide the quick-login
chips in production).

`data/demo/events.jsonl` — **570 historic events** over the 45 days before the demo date, stored in the append-only
`events` table and *replayed* to build each user's profile (profiles are derived data). Per persona 38–56 events plus
3–6 searches; 80 % of events fall in the persona's areas (weighted toward the primary area) and 20 % are "wandering":
views, quick bounces, `not_interested` / `hide`. Event mix: view 171, click 97, quick_bounce 74, long_dwell 65,
like 49, search_query 46, save 42, hide 9, not_interested 9, share 8.

## 5. Reproducibility

```bash
python scripts/fetch_corpus.py --arxiv --wiki     # ~25 min, public APIs, no keys (output: data/corpus/*.jsonl)
python scripts/build_corpus.py                    # deterministic (seed 20260601) → data/demo/*
python scripts/seed_db.py --reset                 # → PostgreSQL (≈6 min)
```

`data/demo/manifest.json` records every count above. The raw pool (`data/corpus/arxiv_pool.jsonl`,
`wiki.jsonl`) is committed so the corpus can be rebuilt offline.

## 6. Licensing note

arXiv abstracts are used for research/demo purposes with attribution to the arXiv id (stored as `external_id =
arxiv:<id>`); Wikipedia text is CC BY-SA 4.0 (the article URL is kept in the record). Neither is redistributed as a product.
