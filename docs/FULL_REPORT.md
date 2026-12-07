# Semantic Text Intelligence System — complete project report

Single consolidated document (concatenation of `01`–`08` in this folder, written to be converted into a structured document).
Branch `claude/postgres-jwt-demo`. Figures: `docs/figures/scaling_real.png`, `docs/figures/scaling_synthetic.png`.

Contents: 01 Overview and changes · 02 Dataset · 03 Metrics and formulas · 04 Scaling analysis · 05 Core AI findings ·
06 Demo script · 07 Deployment · 08 API reference.

---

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
| 7 | Find missing points in the core and fix/introduce | 32 defects found by reading + testing, fixed (list and evidence in doc 05): encoder prefixes, O(N) hot paths, no reranker, no outlier floor, no delete/update, feed ignoring hidden items, unused exploration slot, language/garbage input, etc. | `docs/05_core_ai_findings.md` |
| 8 | Dataset size etc. chosen by me | See §3 of doc 02. | |
| 9 | Simplify the frontend; JWT for tenant sessions | 5 tabs (Search, For you, Add content, Topics, Insights) + sign-in. Landing/Integration/Demo pages removed. JWT access+rotating refresh tokens, bcrypt, tenant from token, admin role. | `frontend/`, `src/sti/auth.py`, `api/main.py`, doc 08 |
| 10 | One tenant is enough | Single tenant `nexio-hub` with 13 users (admin, 11 personas, 1 cold-start visitor). | doc 02 §4 |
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


---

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


---

# 03 — Metrics and formulas: what is measured, and exactly how

Everything below is implemented in `src/sti/*.py` (system formulas) and `scripts/evaluate.py` /
`scripts/scaling_analysis.py` (evaluation metrics). Numeric results are in `docs/05_core_ai_findings.md`
(quality) and `docs/04_scaling_analysis.md` (scale). Notation: *q* = query, *d* = document, *c* = chunk, *s* = sentence,
**e(·)** = unit-length 384-d embedding (so dot product = cosine similarity).

---------------------------------------------------------------------------------------------------

## A. Evaluation metrics (how we judge quality)

### A1. Known-item retrieval (E1) — "can it find the document I'm thinking of?"

Query sets (each query has exactly one correct document):

| Set | Query | Target | What it stresses |
|---|---|---|---|
| `title` | the paper's title | that paper | lexical + semantic match, easy |
| `abstract_sentence` | the *middle* sentence of the abstract (≥40 chars) | that paper | pure paraphrase/semantic: no title words |
| `wiki_passage` | a middle sentence of a random chunk of a long Wikipedia article (4 chunks sampled per article) | that article | **passage-level** retrieval inside long documents |

For query *i* let **rank_i** = position (1-based) of the target among the top-10 *documents* returned (chunks are grouped to
documents first), or ∞ if absent.

* **Recall@k** = (1/N) · Σ 𝟙[rank_i ≤ k], for k ∈ {1, 5, 10}.
* **MRR@10** = (1/N) · Σ 1/rank_i if rank_i ≤ 10 else 0.

### A2. Topical retrieval (E2) — "are the results about the right field?"

36 hand-written queries (3 per area, e.g. *"quantum error correction with qubits"*). Ground truth for a result =
the arXiv-category-derived area labels of the document (a document may have several).

* **Precision@10 (area)** per query = (# of top-10 results whose labels contain the query's area) / 10; reported as the
  mean over queries (macro over areas).
* **Cross-field queries** (8, e.g. *"vision-language models for robots"* → {cv, nlp, robotics}): **precision@10** counts a hit
  if the result carries *any* expected area; **area coverage** = |expected areas that appear in top-10| / |expected areas|.

### A2b. Held-out paper retrieval (E2b, E5) — the discriminating metric

Known-item tests (A1) are saturated: every configuration scores ≈ 1.0, so they cannot rank configurations. This metric uses papers that
were **never ingested**: 200 (E2b) / 150 (E5) random titles from the unused arXiv pool are queries. A returned document counts as relevant
if its arXiv category list contains the query paper's **primary arXiv category** (e.g. `cs.CL`); **P@10 (category)** = mean over queries of
(# relevant in top-10)/10. **P@10 (area)** relaxes this to "shares one of the 12 areas". It is noisy and low in absolute terms (≈ 0.48
for the best system) because arXiv categories are coarse and a paper's nearest neighbours are often in a sibling category; **only
differences ≥ ≈ 0.02 between systems should be read as real.** Ablations (E5) re-ingest 430 documents per setting and evaluate both
known-item R@1 and this metric with the reranker off.

### A2c. Blend tuning objective (`scripts/tune_blend.py`)

**J** = mean of six sub-scores: MRR for title, abstract-sentence and Wikipedia-passage known-item queries (150, 150, 150), P@10 (area) for
the 36 topical queries and for the 8 cross-field queries, and P@10 (category) for 150 held-out titles. Queries are split in two halves by
parity *within each query kind*; weights are tuned on one half (grid step 0.05 over {semantic, rerank, lexical, topic_match}, freshness fixed
at 0.05, 1,330 vectors × 3 normalisations) and reported on the other. Default J (test half) 0.874, best 0.887.

### A3. Topic model quality (E3)

Gold label of a document = its primary area (12 classes). Predicted label = its highest-weight leaf topic (or parent theme).

* **NMI** = 2·I(Y;C) / (H(Y)+H(C)) (scikit-learn `normalized_mutual_info_score`, arithmetic mean).
* **ARI** = adjusted Rand index (chance-corrected pair agreement; 0 = random, 1 = identical partition).
* **Purity** = (1/N) · Σ_clusters max_class |cluster ∩ class|.
  *NMI/ARI/purity under-state quality here by design:* the system discovers 48 fine topics (12 themes) for 12 gold areas, and
  adjacent areas (nlp/ml/cv) genuinely overlap, so a perfect score is neither expected nor desirable.
* **Effective number of topics** of a document with topic weights *w* (Σw=1): **N_eff = exp(−Σ w_k ln w_k)**
  (perplexity of the topic distribution). A single-topic doc has N_eff = 1; a doc split 50/50 has N_eff = 2.
  Soft-topic check: mean N_eff of cross-listed documents should exceed that of single-area documents. **Measured: 5.4 vs 5.0 —
  barely separated, so N_eff is a weak "is this multi-topic" signal.** Two more direct measures are reported:
  **top-1 weight** (median 0.45; share of documents with a dominant topic ≥ 0.5 is 42 %) and
  **second-area recovery@3** = share of cross-listed documents for which at least one of their non-primary gold areas is the majority
  area of one of the document's three heaviest topics (measured 0.43).
* **Outlier rate** = share of documents flagged `is_outlier` (best centroid similarity below the learned floor).

### A4. Personalisation (E6)

* **Feed precision@10** for persona user *u* with persona areas *A_u*: share of the 10 recommended documents whose labels
  intersect *A_u*. Compared with two baselines: **random** (mean of 30 random draws of 10 documents) and **popularity**
  (10 documents with the most events).
* **Search shift** for ambiguous queries (*"attention"*, *"network"*, *"optimization"* …): persona-area share of top-10 with vs.
  without personalisation, and **overlap@10** = |top10_plain ∩ top10_personal| / 10.
* **Hard-rule violations** (must be 0): hidden or already-saved documents appearing in the feed. **max_topic_share** = largest share of the
  10 feed slots held by one dominant (leaf) topic; the document-level quota caps it at ⌈0.4·10⌉ = 4 slots (0.4); measured values are ≤ 0.5
  (the exploration replacement and the "fill if not enough alternatives" rule can push one topic to 5).
* **Cold start**: a user with no events must still receive a non-empty, topic-diverse feed (`cold_start=true`).

### A5. Robustness (E7)

Pass/fail table of pathological queries (typo, single word, acronym, stop-words only, other language, 500-char query,
numbers, symbols, whitespace, SQL-injection string, off-domain) — *no exception* and a sensible response.

### A6. Latency / throughput (E8 and the scaling study)

Per-stage wall-clock in milliseconds (`embed_query`, `retrieve`, `rerank`, `total`) over 36 queries after warm-up:
**p50** (median), **p95** (95th percentile, linear interpolation), mean. Ingest cost = wall-clock seconds per document including
Postgres write (single connection, serial).

### A7. ANN recall (scaling study)

For each of 150 held-out query vectors (embeddings of titles of papers *not* in the index), **truth** = exact top-10 by brute-force
dot product; **recall@10 = |found ∩ truth| / 10**, averaged. Recorded together with p50/p95 query latency.

### A8. Curve fitting (scaling study)

For each measured series *y(x)* (x = documents or chunks):

* **Power law** `y = a · x^b` via least squares on (ln x, ln y); *b* is the scaling exponent
  (b≈1 linear, b≈0.5 sub-linear √N, b<0.3 ≈ logarithmic/flat, b>1 super-linear).
* **Linear** `y = a + b·x`.
* **R² = 1 − SS_res/SS_tot** on the fitted space; the model with the higher R² is kept (power law preferred on ties within 0.02).
* **Extrapolation** = evaluate the fitted model at 10k–1M documents using the measured chunks/document ratio.
  Extrapolations are *indicative*: they are only as good as the extrapolation distance is short (see §6 of doc 04).
* **Decision threshold**: the size at which a method's p50 latency crosses a 20 ms budget, solved from the fit.

---------------------------------------------------------------------------------------------------

## B. System formulas (how the system computes things)

### B1. Ingestion
1. **Clean**: HTML blocks→paragraph breaks, `<h1-6>`→`#` headings, scripts/styles/tags dropped, entities decoded, markdown links
   keep anchor text, bare URLs removed, zero-width/control characters removed; NFC; whitespace collapsed.
2. **Validate**: empty → `empty`; < 5 tokens → `too_short`; English check → `unsupported_language`.
   Language check: Latin-letter share ≥ 0.7, then English function-word share *en* vs. Romance/German function-word share *fo*;
   reject if `fo ≥ 0.12 ∧ fo > 1.5·en`, or `en < 0.03` in ≥ 25 words.
3. **Exact duplicate**: SHA-256 of normalised text. **Near duplicate**: MinHash over word 5-shingles of the *canonical form*
   (lower-case alphanumerics), 128 permutations `h_i(x) = (a_i·x + b_i) mod (2³¹−1)`, LSH banding 16 bands × 8 rows (S-curve
   midpoint ≈ 0.71); candidate verified on the full signature; **duplicate if estimated Jaccard ≥ 0.9** → linked, not embedded.
   An additional *semantic* near-duplicate warning fires at doc-embedding cosine ≥ 0.95 (paraphrased reposts).
4. **Tokens**: regex tokens (`[A-Za-z0-9]+('[A-Za-z]+)?|punct`). ~1.3 wordpieces per regex token, hence `b_max = 180`
   (not 256) so a chunk never exceeds the encoder's 256-wordpiece window.
5. **Chunking** (structure-aware): never cross a heading; within a section, greedily add sentences; cut at
   (a) a *semantic dip* `cos(s_i, s_{i+1}) < μ_section − λ·σ_section` once the chunk ≥ `b_min = 48`; or (b) a paragraph boundary once
   the chunk ≥ 0.65·`b_max`; hard cap at `b_max`. Trailing chunks smaller than `b_min/2` are merged into the previous chunk.
   Documents ≤ 128 tokens are a single chunk. One sentence overlap between consecutive chunks.
6. **Embed text** of a chunk = `"{title} — {section}\n{text}"` when `contextual_header=True` (resolves "what is *it*" ambiguity of chunks
   stripped of context); the stored `text` stays clean for display.
7. **Embeddings**: MiniLM-L6-v2 (384-d, no query/passage prefixes — it was not trained with them), L2-normalised.
   **Document embedding** = token-weighted mean of chunk embeddings, re-normalised.

### B2. Soft topics
* Fit: UMAP(n_neighbors 15, 5 components, cosine) + HDBSCAN on all *sentence* embeddings (≤ 25k sampled).
  `min_cluster_size = max(15, n/250)` (≈ 75 for the 19k-sentence demo tenant, so a bigger tenant does not shatter into micro-topics),
  `min_samples = mcs/4`, cluster selection `leaf` below 2,000 points else `eom`. Centroid = mean of member embeddings, re-normalised.
* Labels via **class-based TF-IDF** over unigrams+bigrams: `W_{t,c} = (f_{t,c}/Σ_t f_{t,c}) · ln(1 + A / F_t) · (1.25 if t is a bigram)`,
  A = mean number of terms per cluster, F_t = number of clusters containing *t*; the top-10 non-redundant terms are the keywords and the
  first three form the label (`"a · b · c"`).
* Parent **themes** = Ward-linkage agglomerative clustering of the (unit-length) topic centroids into
  `k = clip(round(1.7·√#topics), 3, 24)` groups; theme keywords are c-TF-IDF over the members' keywords.
* Assignment of a unit with embedding *e*: `s_k = e·C_k`; keep the top *m* = 5; **w_k = softmax(s_k/τ)**, τ = 0.05; drop `w_k < θ = 0.08`;
  renormalise. **κ = max_k s_k** is the *absolute confidence*.
* **Outlier floor**: `κ_floor = percentile_3(κ over the fitted sentences)`; document-level floor = max(0.5, 3/2) = 1.5th percentile of the documents' token-weighted mean chunk κ.
  Sentences for which `is_formula_like()` holds (≥ 3 math glyphs, ≥ 4 `$`, < 60 % alphabetic characters, or < 3 words of ≥ 3 letters) are
  excluded from topic *fitting* (not from storage or search).
  Below the floor the unit is "about nothing we know".
* **Roll-ups**: chunk weights = token-weighted average of its sentences' weights; document weights = token-weighted average of chunks;
  **coverage(d,k)** = fraction of the document's tokens in chunks with `w_k ≥ 0.25`.

### B3. Retrieval
For query *q* (normalised, whitespace-collapsed, ≤ 500 chars):
1. **Dense**: top-200 chunks by `cos(e(q), e(c))` (hnswlib HNSW, M=16, efC=150, ef=128; exact scan when the filtered set is small).
2. **Lexical**: top-200 chunks by **BM25** `Σ_t idf(t) · f·(k1+1) / (f + k1·(1−b+b·|c|/avgdl))`, k1 = 1.2, b = 0.75,
   `idf(t) = ln(1 + (N − n_t + 0.5)/(n_t + 0.5))`; the *same* analyzer (lower-case → stop-words → Porter2 stem) is used at index
   and query time.
3. **Reciprocal Rank Fusion**: `RRF(c) = Σ_{lists} w_l / (k + rank_l(c))`, k = 60, w_dense = w_lex = 1. Keep the top 100.
4. **Cross-encoder rerank** (ms-marco-MiniLM-L-6, ONNX) on the top 40 fused candidates → logit `r(q, c.embed_text)`.
5. **Named score vector** per candidate (each dimension min–max normalised *within the candidate set* → [0,1]):
   `semantic` (cosine), `lexical` (BM25), `rerank`, `freshness = 2^(−age/half_life)` (half-life 180 d search / 30 d feed),
   `topic_match = Σ_k q_k · c_k` (q_k from the query's own soft topic weights), `user` (see B4), `quality` (see B5).
6. **Blend profile** (tenant-configurable weights):

   | profile | semantic | rerank | lexical | topic_match | freshness | user | quality |
   |---|---|---|---|---|---|---|---|
   | `search_rerank` (default) | 0.20 | 0.40 | 0.20 | 0.10 | 0.05 | 0.05 | – |
   | `personal_search_rerank` | 0.15 | 0.30 | 0.15 | 0.10 | 0.05 | 0.25 | – |
   | `search` / `personal_search` (rerank off) | 0.55 / 0.45 | – | 0.25 / 0.20 | 0.10 | – | 0.10 / 0.25 | – |
   | `feed` | – | – | – | 0.10 | 0.20 | 0.50 | 0.20 |
   | `topic_page` | – | – | – | `topic:k` 0.60 | 0.15 | 0.10 | 0.15 |

   `final(c) = Σ_dim weight_dim · score_dim(c)`.
7. **MMR diversification** over the top 3·k: `pick argmax [ (1−λ_div)·final(c) − λ_div · max_{c'∈selected} cos(c, c') ]`,
   λ_div = 0.3 (search) / 0.5 (feed) — i.e. the architecture doc's λ = 0.7 / 0.5 relevance weight.
8. **Document grouping**: `S(d) = s₁ + 0.1·s₂` (best chunk + 10 % of second-best), top-k documents returned with the evidence chunk and the
   best-matching *sentence* (highest `cos(e(q), e(s))` inside that chunk) for highlighting.

### B4. Personalisation
* **Event weights** a: save/like/share +3, long_dwell +2, click/view +1, search_query +0.5, quick_bounce −0.5, hide/not_interested −2.
* **Interest vectors** (≤ K = 6 per user, each with mass): on a positive event the nearest interest (cos ≥ δ = 0.5, or any when K
  reached) moves `v ← normalize(v + a·e(d))`, `mass += a`; otherwise a new interest is born. Negative events subtract from the nearest interest.
* **Exponential decay** with 30-day half-life on interest masses/vectors and topic affinity; **session vector** has a 30-minute half-life.
* **User score of a candidate**: `user(c) = α·max_i[ cos(v_i, e(c)) · mass_i/max_mass ] + β·affinity_term(c) + γ·cos(session, e(c))`
  with α = 0.5, β = 0.35, γ = 0.15 (affinity term = Σ_k affinity_k·c_k / max affinity).
* **Feed**: every interest vector is itself a query to the dense index; lists are fused by weighted RRF (weight = interest mass); then
  `feed` blend → *seen penalty* ×0.5 for already-viewed → MMR(0.5) → chunks grouped to documents (S = s₁ + 0.1·s₂) → **document-level topic quota**
  (≤ ⌈0.4·top_k⌉ documents per dominant leaf topic; overflow only if there are not enough alternatives) → 1 of 10 slots is
  an **exploration** item from outside the user's top-3 topics, drawn from the best 15 by quality × freshness with a per-user, per-day seed.
  Hidden / saved / self-authored / outlier / duplicate documents are excluded from every feed pool.

### B4b. Query confidence (new)
`top_cos` = best cosine between the query embedding and any retrieved candidate chunk; `top_rr` = best cross-encoder probability.
**level = "ok" iff top_cos ≥ 0.39** (and, when reranked, `top_rr ≥ 0.0`, i.e. no constraint; `top_cos ≥ 0.50` always passes) **and the query does not look
non-English** (`query_looks_foreign`: non-Latin script, or ≥ 2 foreign function words and no English function word, or 1 foreign + accented
letters; needs ≥ 3 words). Otherwise "low" with a reason. Thresholds were grid-searched on 104 in-domain vs 22 off-domain probes to keep
≥ 97 % of in-domain probes and flag as many off-domain ones as possible (result: 99.0 % kept, 100 % flagged; in-domain minimum 0.367 vs
off-domain maximum 0.386, so the classes touch). Reported with the topic κ of the query; shown in the UI as the "Weak match" banner.

### B5. Quality prior
`quality(d) = (positives + α₀) / (views + α₀ + β₀)` with `α₀ = p̄·20`, `β₀ = (1−p̄)·20` — Bayesian shrinkage of the engagement rate toward the tenant average *p̄*
(positives = saves + likes + shares + 0.5·long_dwells).

### B6. Related documents
`rel(d,d') = 0.7·cos(e(d), e(d')) + 0.3·(1 − JSD(w_d, w_{d'}))` over the 6× top-cosine candidates; near-duplicates (cos ≥ 0.95) excluded.
JSD = Jensen–Shannon distance of the topic distributions (base-2, ∈ [0,1]).

---------------------------------------------------------------------------------------------------

## C. Why these metrics (and not others)

* **Known-item / topical precision** need no human judgements yet cover the two ways a customer actually uses search
  (finding a specific thing, exploring a subject). The arXiv labels are *independent of the system's own topics*, so the
  evaluation is not circular.
* **NMI/ARI** are the standard external measures for topic/cluster discovery; **N_eff / top-1 weight / second-area recovery** test the *soft* property that
  hard-label metrics cannot see (N_eff turned out to be the weakest of the three, see A3).
* **Recall of the ANN index vs. exact** isolates the cost of approximation from model quality; **p95** (not just mean) is
  what users feel.
* **Power-law fits** turn point measurements into an *exponent*, which is the one number that transfers to other data sizes and
  tells you whether a component is a scaling risk (exact scan, b≈1) or safe (HNSW, b≈0.1–0.3).


---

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


---

# 05 — Core AI findings: corner cases found, how each was fixed, and the evidence

All numbers are from `data/results/eval.json` (produced by `python scripts/evaluate.py`, the tenant `nexio-hub`: 1,164 documents,
4,497 chunks, 18,978 sentences) unless another file is named. How every metric is computed is in `03_metrics.md`.

## 0. How to read this document honestly

* **The "known-item" tests are saturated.** Querying with a document's own title, or one of its own sentences, and asking whether that
  document comes back, is solved by every configuration (lexical alone gets R@1 = 1.00; hybrid ≈ 1.00). They show nothing except that
  the plumbing is not broken. Every ablation on them differs by ≤ 0.025 and is **not** evidence that a setting is better.
* **The discriminating task is held-out retrieval:** 200 arXiv papers that were never ingested are used as queries (their title);
  "relevant" = an ingested document in the same arXiv category. This is noisy by nature (categories are coarse) so absolute values are
  low (~0.48 for the best system); differences between systems on it are meaningful, differences below ≈ 0.02 are not.
* **Topic quality is measured against arXiv/Wikipedia-derived area labels** (`primary_area`); those are coarse proxies, not ground truth.
* Nothing here was tuned on the demo's held-out documents (`data/demo/holdout.jsonl`).

## 1. Defect register

Legend — **Evidence**: *measured* = a number in this document or in `eval.json`; *test* = covered by a unit test; *review* = found by
reading the code, fixed, covered by a test but not separately benchmarked.

| ID | Area | Corner case / defect | Fix | Evidence |
|----|------|----------------------|-----|----------|
| A1 | Storage | Everything lived in a pickle/JSON cache; nothing in Postgres. | `PgStore` (+pgvector): one transaction per ingest; derived HNSW/BM25 rebuilt at start (~2 s). | test (`test_api`, `test_pipeline_memory`) |
| A2 | Auth | No authentication; tenant came from the request. | HS256 JWT access (30 min) + rotating refresh tokens stored in Postgres; tenant/user only from claims. | test (`test_auth`, `test_api`) |
| A3 | Lifecycle | No delete, no update, no right-to-be-forgotten. | `DELETE /api/documents/{id}`, update-in-place, `DELETE /api/me/history`. | test |
| A4 | Storage | psycopg returns pgvector `Vector` objects; `np.asarray` produced object arrays. | numpy loader registered on the pool; `_vec` unwrap. | test |
| T1 | Text | HTML / markdown / URLs / zero-width characters reach the encoder. | Cleaner in `text_utils.py`. | test (`test_html_input_is_cleaned`) |
| T2 | Text | **Language gate both ways.** First detector (English stop-word share ≥ 0.12) rejected short noun-heavy English ("Tomato plants need full sun, …"); a Spanish/French/German text with few stop-words passed. | Wider English function-word list + Romance/Germanic marker list; reject only when foreign markers ≥ 12 % **and** > 1.5× English, or no English signal in ≥ 25 words. | measured: 0 false rejects over the 1,164 corpus documents; es/fr/de samples rejected (`test_text_utils`) |
| T3 | Text | `"Ok."` created a meaningless 1-token chunk. | `too_short` rejection (< 5 tokens). | test |
| T4 | Chunking | A 118-token two-paragraph document became two tiny chunks (paragraph = chunk). | Merge small paragraphs up to `b_min/target`; `b_max` 256→180 so chunks fit the encoder window. | test (`test_chunking`) |
| T5 | Chunking | Sentence splitter broke on abbreviations and never split unpunctuated runs. | Abbreviation list + hard split. | test |
| T6 | Topics | **Display equations / LaTeX fragments** ("∇xC=(W1)T⋅(f1)′∘…") embed close together and formed a 117-sentence topic labelled "cos · alc · sin" (found in the first fit of this session). | `is_formula_like()` excludes such sentences from topic *fitting* (symbol ratio, math glyphs, `$`, < 3 words). | measured: junk topic gone after refit (48 topics, none degenerate) |
| E1 | Embedding | E5-style `query:`/`passage:` prefixes were applied to MiniLM (which was not trained with them). | Removed. | review; E5 ablations (§4) |
| D1 | Dedup | O(N) Python loop over all signatures per insert; cosmetic edits hid duplicates. | LSH-banded MinHash; canonical-text shingles. | test |
| I1 | Index | O(N²) `np.vstack` per insert. | Incremental append. | review |
| I2 | Index | `needs_compaction` was a flag nobody read; tombstones grew forever. | Auto-compact when tombstones > 20 %. | test (`test_index`) |
| I3 | Lexical | BM25 used a different analyzer for queries and documents. | One Porter2 analyzer for both. | test |
| S1 | Ranking | No cross-encoder although the design has one. | int8-quantized ONNX `ms-marco-MiniLM-L-6-v2`, 192-token cap; fp32 available (`RERANK_FP32=1`). | measured: rerank latency 2 s → 282 ms p50 |
| S2 | Ranking | **Query-time min-max normalisation**: the best candidate always gets 1.0 on every dimension, even when all candidates are poor; a lexical-heavy blend could put a keyword-coincidence first. | Default `normalization="abs"` (cosine as-is, cross-encoder probability as-is, lexical ÷ max, topic overlap as-is). `minmax` and the literal `spec` kept for ablation. | measured §3 (≤ 0.01 effect on every metric: kept for correctness, not for a score gain) |
| S3 | Ranking | Blend weights were starting values. | Grid search of 1,330 weight vectors × 3 normalisations on 644 queries (train/test split by parity within each query kind): default J = 0.874, best ≈ 0.887, all variants within ±0.01. Adopted `{semantic .35, rerank .25, lexical .05, topic_match .25, freshness .05, user .05}`. | measured (`tune_blend.json`) |
| S4 | API | Empty / whitespace query raised `ValueError` → HTTP 500. | API returns **422**; engine still raises `ValueError` (kept, see §5). | test (`test_api`) |
| S5 | Search | **Off-domain queries returned confident-looking junk** ("best sourdough bread recipe" → a tabular-synthesis paper at rank 1, nothing indicated it was a bad match). | `confidence` block: level `ok`/`low`, best cosine, best cross-encoder probability, topic κ. Threshold `top_cosine ≥ 0.39` calibrated on 104 in-domain vs 22 off-domain probes. UI shows a "Weak match" banner. | measured §2 |
| S6 | Search | **Non-English queries** pass the similarity check (Spanish query → cosine 0.52 with unrelated English text; MiniLM is English-only). | `query_looks_foreign()` (non-Latin script, or ≥ 2 foreign function words and no English one) forces `low` with a reason. | test |
| P1 | Topics | No outlier floor: every off-topic text was force-fitted to its least-bad topic. | κ floor learned at fit time (low percentile of in-domain best-similarity). | measured: 18 outlier documents (1.55 %) |
| P2 | Topics | HDBSCAN `eom` produced one 2.5 k-sentence mega-topic. | `leaf` selection; cluster size scales with n. | measured §2.3 |
| P3 | Topics | Soft weights were nearly flat (τ = 0.1). | τ = 0.05. | measured (top-1 weight median 0.45) |
| P4 | Topics | Theme labels read "misc" ×3 (single-member themes lost all keywords to a min-count filter); one 3.4 k-sentence mega-theme (8 themes for 42 topics). | Keyword filter relaxed for theme labels; Ward linkage; √K·1.7 themes. | measured §2.3 (12 readable themes, each maps to one area) |
| P5 | Topics | Labels repeated words ("stars star · star mass · mass stellar"). | `_label_from_keywords` takes up to 3 keywords sharing no word. | test |
| P6 | Topics | Topic ids changed on every refit. | Centroid matching keeps ids stable. | test |
| F1 | Feed | Hidden/saved/own items could reappear. | Eligibility filter. | measured: 0 violations for all 11 users |
| F2 | Feed | `exploration_epsilon` existed but nothing used it. | One slot in ten from outside the user's top-3 topics. | review |
| F3 | Feed | **Topic quota never bound.** It was applied to chunks with cap = 0.4 × (3·top_k) = 12; measured max topic share 0.9 for three personas. | `apply_doc_topic_quota`: document level, cap = ⌈0.4·top_k⌉ per dominant topic, overflow used only if there are not enough alternatives. | measured §2.4: max share ≤ 0.5 for all 11 users |
| F4 | Feed | Cold start returned one subject. | Spread over themes by quality × freshness. | measured: cold start returns 10 results over 8 areas |
| F5 | Feed | **Outliers were recommended.** Found while rehearsing the demo: the off-topic sourdough note appeared in the feeds of four users (cold-start pool and the exploration slot, where a brand-new document always has the best freshness). The exploration slot also showed the *same* newest document to every user. | Outliers are excluded from every feed pool; the exploration pick is drawn from the best 15 with a per-user, per-day seed. | test (`test_outlier_documents_are_never_recommended`); re-checked via API: 0 outliers in any feed |

32 distinct defects in the table above were found and fixed; a further set of smaller items (typed ingest rejections, search log,
profile rebuild from the event log, LRU query cache, batched encoding) are listed in `01_overview_and_changes.md` §3.

## 2. Evidence for the larger changes

### 2.1 Latency (E8, 36 queries, rerank on, 4 vCPU)

| stage | p50 ms | p95 ms |
|---|---|---|
| embed query | 6.0 | 14.8 |
| dense + BM25 retrieve | 1.4 | 6.8 |
| cross-encoder (top-30, int8) | 281.6 | 364.6 |
| **total** | **301.3** | **391.2** |

The first reranker (fp32, 512 tokens) took ≈ 2 s per query and made the first full evaluation take > 35 min. Quantizing and capping at
192 tokens cut it ~7× (the blend tuning showed rerank top-15/25/40 differ by < 0.01, so top-30 is a conservative setting).

### 2.2 Confidence / off-domain handling (S5, S6)

Calibration (`scripts/calibrate_confidence.py`): best candidate cosine

| set | n | min | p5 | median | max |
|---|---|---|---|---|---|
| in-domain (topical, cross-field, held-out titles) | 104 | 0.367 | 0.419 | 0.545 | 0.770 |
| off-domain (cooking, sport, symbols, numbers, stop-words, es/de/fr) | 22 | 0.173 | 0.181 | 0.251 | 0.386 |

Threshold 0.39 keeps 99.0 % of in-domain probes and flags 100 % of off-domain probes. **The classes touch** (in-domain min 0.367 <
off-domain max 0.386) so a few legitimate, very short queries will be flagged: in the robustness suite the acronym `RLHF` (cosine 0.275)
is flagged `low` although the library contains related text. The flag is a banner, not a filter: results are still returned.
The cross-encoder probability turned out not to add separation (its optimum threshold was 0), so it is reported but not used.

Robustness suite (E7, 13 cases): all return without error except the whitespace query (handled by the API, §1 S4). Flagged `low`:
stop-words, numbers, symbols, SQL-ish string, `RLHF`, "best sourdough bread recipe". Passed as `ok`: typo query ("quantun error
corection…" → *Superconducting quantum computing*), natural-language question, one word ("transformers"), very long query. The Spanish
query is `ok` by cosine alone and is caught by S6.

### 2.3 Topic model (E3)

| | first fit | now |
|---|---|---|
| leaf topics / themes | 25 / 6 | 48 / 12 |
| largest topic (sentences) | 2,524 | 506 |
| leaf NMI / ARI / purity | 0.523 / 0.372 / 0.612 | 0.463 / 0.201 / 0.622 |
| theme NMI / purity | 0.373 / 0.279 | **0.487 / 0.577** |
| outlier documents | 18 (1.55 %) | 18 (1.55 %) |

The honest reading: leaf-level NMI went **down** (more, smaller topics always lower NMI against 12 coarse areas) while purity is flat;
the browsing level (themes) improved a lot and now each theme maps to one area (`dominant_area` in `eval.json`: ml, systems, econ,
security, astro, condmat, neuro, nlp, genomics, cv, robotics, quantum).
An offline study (`exp_topics.py`, sentence-level UMAP+HDBSCAN varying `min_cluster_size`, `leaf`/`eom`, τ 0.1…0.02) left document-level
NMI at 0.48–0.52 everywhere, and KMeans directly on document embeddings reaches only 0.58 (k = 12) / 0.54 (k = 25) — so roll-up topic
quality is near the ceiling of this encoder and label set; topics were changed for **usability** (no mega-topic, readable labels),
not to chase NMI. 42–59 % of sentences are HDBSCAN noise; that is expected for short sentences and is why documents, not sentences,
carry the topic weights.

Soft weights: document top-1 weight median 0.45 (42 % of documents have a dominant topic ≥ 0.5), mean effective number of topics 5.1
(5.4 for cross-listed vs 5.0 single-area). **The effective-topic count barely separates cross-listed from single-area documents,
so it is a poor "is this document multi-topic" signal;** use top-1 weight / top-2 coverage instead. For cross-listed documents the
second gold area appears among the top-3 topics only 43 % of the time. Multi-topic assignment is therefore *weaker* than the single-topic
assignment and the demo should not over-claim it.

### 2.4 Personalisation (E6)

| | before fixes | now |
|---|---|---|
| feed precision@10 (mean of 11 personas; hit = area ∈ persona areas) | 0.718 | **0.682** |
| random / popularity baseline | 0.273 / 0.364 | 0.280 / 0.364 |
| hidden/saved items in feed | 0 | 0 |
| max single-topic share in feed | 0.9 (3 users) | ≤ 0.5 |
| personalised-search persona share (base → personalised) | 0.357 → 0.434 | 0.364 → 0.423 |
| result overlap@10 of personalised vs plain search | 0.809 | 0.793 |

The quota costs ≈ 0.04 precision; that is the intended diversity trade-off, not a regression to chase. `alice` (nlp+ml, 0.40) is
below the popularity baseline (0.50) and `kira` (ml+nlp+cv, 0.60) only ties it: the persona areas are the biggest areas in the
corpus, so a popularity feed already hits them. Personalisation is clearly useful for the narrow personas (quantum+condmat 0.9 vs
popularity 0.2; cv+robotics 0.7 vs 0.2) and *not demonstrably useful* for broad ones. The demo script should use `farah`/`bruno`, not `alice`.

## 3. Ranking ablations

Known-item (saturated; shown for completeness): see `eval.json` → `E1_E4_retrieval`.
Topical precision@10 over 36 hand-written queries: dense 0.861, lexical 0.811, hybrid 0.864, hybrid+rerank 0.880. Weakest areas:
ml 0.667, nlp 0.705 (the two areas whose vocabulary overlaps most with every other area).
Cross-field queries (8): precision@10 0.963, area coverage 0.916; the one miss was "neural networks for galaxy images and astronomical
surveys", where only the astro side was retrieved.
**Held-out papers (the discriminating task):**

| system | P@10 same arXiv category | P@10 same area |
|---|---|---|
| dense | 0.484 | 0.606 |
| lexical (BM25) | 0.351 | 0.416 |
| hybrid (RRF) | 0.468 | 0.576 |
| hybrid + rerank | 0.479 | 0.600 |

Dense retrieval carries almost all of the quality; BM25 alone is much worse on this task and RRF fusion does *not* beat dense alone
here (0.468 vs 0.484), while it does on exact-match queries. The cross-encoder recovers most of the fusion loss. We keep hybrid+rerank
because exact-term queries (identifiers, rare names) are the case dense retrieval handles worst, and the known-item tests confirm no
regression — but on topical queries the benefit of hybrid and rerank over dense is small (≤ 0.02).

## 4. Ingest-side ablations (E5, 430 documents re-ingested per setting, held-out P@10, 150 queries)

| setting | chunks | known-item R@1 | held-out P@10 |
|---|---|---|---|
| **default** (header on, b_max 180, MiniLM-L6) | 1,310 | 0.996 | 0.355 |
| contextual header off | 1,310 | 0.996 | 0.349 |
| b_max = 96 | 2,012 | 0.996 | 0.346 |
| b_max = 256 | 1,145 | 0.996 | 0.363 |
| encoder bge-small-en-v1.5 | 1,307 | 0.992 | 0.314 |

Header, chunk size and the 96→256 range change held-out P@10 by ≤ 0.017, which is inside the noise of 150 queries. No evidence to change
the defaults; the only separable result is that **bge-small is worse here (0.314) and ~15× slower to build (1,064 s vs 70–90 s)**
in this CPU-only setup, so MiniLM-L6 stays.

## 5. Known limitations (not fixed, deliberately disclosed)

1. **Confidence threshold is calibrated on 22 off-domain probes**; very short or acronym-only queries can be flagged `low` wrongly (RLHF).
2. **Engine-level empty query still raises `ValueError`;** only the API converts it to 422. Library users must catch it.
3. **Multi-topic assignment is weak** (§2.3): cross-listed documents recover their second area in the top-3 topics 43 % of the time.
4. **Broad personas are not served better than a popularity feed** (§2.4).
5. **English only**, by design (encoder + detector); other languages are rejected at ingest and flagged at query time.
6. Held-out relevance uses arXiv categories, which are coarse and sometimes arbitrary; absolute held-out numbers should be read as a
   relative yardstick, not as user-perceived quality. No human relevance judgements were collected.
7. **A generic "bayesian · conditional · test" statistics topic acts as a catch-all** for some ML, genomics and economics papers (demo samples `h048`, `h065`, `h066`); it is the largest leaf cluster after refit and is why topic-level routing of fresh papers is 42/60 rather than higher.
8. **Short generic notes are flagged as outliers** (`h082`: 42 tokens, topic confidence 0.26 vs floor 0.29). The doc-level floor is a percentile of the corpus' own confidences, so short texts with low mean κ fall below it.
9. **After a few signals the feed is dominated by one area** (a cold-start user with 3 clicks + 1 save + 1 like gets astro 9 / quantum 1). The topic quota is per *leaf* topic, so three sibling astro topics all pass it; there is no area-level cap.
10. The 18 outlier documents are 1.55 % by construction (the floor is a percentile), so that figure is a setting, not a measurement.


---

# 06 — Demo script (every step was executed against the running system; outputs below are what it actually returned)

Preconditions: the database holds the seeded tenant `nexio-hub` (1,164 documents, 13 users), **no demo sample ingested yet**, the app
is open at `http://<server>/`. Sign-in: any username below with password `demo1234` (the sign-in screen lists them as one-click chips
while `STI_DEMO_MODE=1`). Reset between runs: `python scripts/reset_demo.py --forget all` (removes every ingested sample and clears all users' history; needs
the server running), or by hand: as `admin` open an ingested document → *Delete document* (the sample reappears in the list), and as the user
*For you → Forget me*.

| user | persona | areas |
|---|---|---|
| `admin` | tenant administrator (can delete documents, refit topics, manage samples) | — |
| `alice` · `bruno` · `chen` | NLP researcher · computer-vision engineer · roboticist | nlp+ml · cv+robotics · robotics+ml |
| `dana` · `emre` | security engineer · distributed-systems engineer | security+systems · systems+security |
| `farah` · `gita` | quantum physicist · astrophysicist | quantum+condmat · astro+condmat |
| `hiro` · `ines` · `jonas` | bioinformatician · computational neuroscientist · quant economist | genomics+neuro · neuro+ml · econ+ml |
| `kira` | ML generalist | ml+nlp+cv |
| `leo` | new visitor: **no history** (cold start) | — |

Search latency you will see: ≈ 270–360 ms with "Precision re-ranking" on (≈ 40 ms with it off).

## Act 1 — "What does the library know?" (3 min, as `farah`)

1. **Search → `quantum error correction`.** Top result *Quantum error correction* (Wikipedia), then *Quantum computing*, a recent arXiv
   paper, *Superconducting quantum computing*. Point at: the "understood as" topic chips, the highlighted evidence sentence, the
   timing breakdown (embed 4–9 ms · retrieve ≈ 1.5 ms · rerank ≈ 280 ms).
2. **Personalization toggle.** Search `kernel`, as `farah` and again as `dana`:
   * farah → *Kernel Dynamics under Path Entropy Maximization*, *Dimensionality reduction (kernel PCA)*, *Attention Kernels…*
   * dana → *Characterizing LLM Kernel Access and Memory Interaction…*, then *Operating system (types of operating systems)*
   The same word is ranked differently per user because each user's interest vectors enter the blend (weight 0.25 in personal search).
3. **Cross-field query.** `reinforcement learning for robot control` → 10/10 relevant, spans ML and robotics (evaluation: cross-field
   precision@10 0.96 over 8 such queries).
4. **Topics tab.** 12 themes (e.g. "language · text · natural", "dna · clinical cancer · prediction", "stars · neutron mass · core") each
   with its leaf topics and document counts; click a topic → its documents. These labels are *discovered by the system* (c-TF-IDF), not given.

## Act 2 — "What if I ask about something it has never seen?" (2 min)

1. As `farah` search **`best sourdough bread recipe`**. A yellow **Weak match** banner appears ("best similarity 0.19"), and the
   misleading "understood as" chips are hidden. (Before the confidence check this returned ten confident-looking research papers.)
2. Sign in as `admin` → **Add content → Demo samples** → ingest **"Grandma's sourdough starter"** (sample `h083`). It is accepted and
   **flagged as an outlier** (topic confidence 0.08 against a floor of 0.29): the system refuses to force it into a research topic.
3. Back as `farah`, search `sourdough starter`: now **no banner** (similarity 0.71) and the new note is result #1. Search
   `neural network training` or `quantum error correction`: the note never appears. Open *For you* as any user: it is never recommended
   (outliers are excluded from feeds — fixed after this very demo showed it to four users).

## Act 3 — "Add new content, live" (5 min, as `admin`)

Ingest from *Add content → Demo samples* (each ingest takes ≈ 0.1–0.8 s; the response shows chunks, sentences, top topics with weights,
and timings). Samples whose leading topic was **verified to be the right area** and with a high weight:

| sample | what it is | verified outcome |
|---|---|---|
| `h074` *Quantum supremacy* (long Wikipedia article) | 12 chunks, section paths | top topic "quantum · classical · computer" weight 0.79. Search `quantum supremacy random circuit sampling` → #1 *Quantum supremacy* (score 0.88) with the matching passage as evidence |
| `h077` *Gene expression* (long article) | 14 chunks | top topic "rna · protein · proteomics" weight 0.96 |
| `h021` security paper (agentic AI policy evaluation) | fresh arXiv | top topic "attacks · adversarial · security" 0.90; **rank 1 in `dana`'s For-you feed** ("Matches your interests") right after ingest |
| `h037` astro paper (Little Red Dots in JADES protoclusters) | fresh arXiv | top topic "star · neutron · mass" 0.67; appears in `gita`'s feed |
| `h064` condmat+quantum paper (equation-of-motion method) | cross-field | top-3 topics: condmat, quantum, condmat — both areas present |
| `h056` economics paper | fresh arXiv | top topic weight 0.94 |
| `h084` messy HTML blog post | cleaning | HTML tags, `<script>`, link, emoji and `&nbsp;` stripped; two `<h2>` → two sections; lands in "attention · visual · transformer" |
| `h080` exact duplicate | rejected as duplicate | response: *Duplicate of <doc> (estimated Jaccard 1.00); linked, not re-indexed.* |
| `h081` near duplicate (upper-cased repost) | linked | *estimated Jaccard 0.91* |
| `h085` Spanish text | **rejected** | "This looks like non-English text. The encoder is English-only, so ingesting it would pollute the topic space; it was rejected." |
| `h086` two-word text | **rejected** | "Only 2 tokens of text; need at least 5." |
| `h087` empty | **rejected** | "The document has no text." |

**Do not oversell topic routing.** Across all 60 fresh papers (ingested and checked): the leading topic belongs to the paper's arXiv area for
**42/60 (70 %)** and its theme for **46/60 (77 %)**; cross-field papers: 5/8 at topic level (7/8 at theme level), and *both* areas appear
among the top-3 topics for only **1/8** (`h064`). Misses go mostly to a generic "bayesian · conditional · test" statistics topic (which absorbs
some ML/genomics/economics papers, e.g. `h048`, `h065`, `h066`). Long Wikipedia articles route correctly for 10/12 at topic level. If a live
sample lands in an unexpected topic, say so: it is a topic-granularity effect, not a failure to ingest.

`h082` (short note about reproducibility) is accepted as one chunk but is flagged as an outlier: it is generic meta-text about ML practice
with low topic confidence (0.26 < floor 0.29). This is a known hard case (doc 05 §5), not a bug in the sample.

## Act 4 — "It learns what you like" (3 min, as `leo`)

`leo` has no history, so *For you* says "Popular & recent (no history yet)" and shows 10 items spread over 8 areas
(cv 2, nlp 2, condmat, robotics, quantum, security, astro, ml).

1. Search `galaxy formation dark matter halos` and click the titles of three results (each click is recorded as an interaction); **Save** the first and **Like** the second.
2. Open *For you*: the reason is now "Matches your interests", and the feed is **astro 9 / quantum 1** — the profile panel lists the
   learned top topics ("star · neutron · mass", "universe · dark · matter", "galaxy · milky way · galaxies"). One slot is reserved for
   exploration outside the user's topics; nothing saved or hidden is ever shown again.
3. Honest remark for the audience: this is a strong filter after only five signals; the per-topic quota (max 4 documents per
   dominant topic) is why the feed spreads across three astro sub-topics rather than one.
4. *For you → Forget me* resets `leo` to cold start (verified through the API, `DELETE /api/me/history`).

## Act 5 — "Sessions and security" (2 min)

* Sign out and call the API without a token → `401`; with a token for `farah` ask for `/api/documents` of another tenant → there is no
  such parameter: **the tenant is read from the signed token only**.
* JWT access token lives 30 min; the UI silently refreshes with a rotating, revocable refresh token (stored in Postgres). Sign out
  revokes it. (See doc 08.)
* **Insights tab:** the scaling curves of doc 04 (ingest time, Postgres size, latency vs data size, recall of HNSW, extrapolation to
  1 M documents) and the evaluation table of doc 03/05.

## Appendix — questions the audience will ask, with the honest answer

| Question | Answer |
|---|---|
| Is the data really in Postgres? | Yes: documents, chunks, sentences + 384-d pgvector embeddings, topics, assignments, events, profiles, refresh tokens, search log. Restart the app: it rebuilds its in-RAM HNSW/BM25 from Postgres in ≈ 2 s. |
| Why 300 ms per search? | ≈ 280 ms is the cross-encoder re-ranker on 30 candidates (turn it off: ≈ 40 ms; known-item recall is unchanged because those tests are saturated; on held-out topical retrieval re-ranking adds ≈ 0.01 precision). |
| How does it scale? | doc 04: search cost is flat up to ≈ 500 k vectors (HNSW 0.25 ms); ingest (≈ 0.19 s/doc on 4 vCPU) and the re-ranker are the real costs. |
| How good are the topics? | Themes: 12 themes, each dominated by one research area (NMI 0.49, purity 0.58); leaf topics: purity 0.62. Near the ceiling of this encoder (KMeans on document vectors: NMI 0.54–0.58). |
| Is personalization better than "most popular"? | For narrow personas yes (e.g. farah 0.9 vs 0.2); for broad ones (alice, kira) no better than popularity (doc 05 §2.4). |
| Languages? | English only; others are rejected at ingest and flagged at query time. |


---

# 07 — Deployment (PostgreSQL + API + UI on one VM)

## Target
Ubuntu 22.04 / 24.04 VM, ≥ 2 vCPU / 4 GB RAM (the cross-encoder + embedder need ≈ 1.2 GB; seeding peaks at ≈ 3 GB), 15 GB disk.
Inbound **TCP 80** must be open in the cloud firewall / security group.

```
Browser ──80──▶ nginx ──127.0.0.1:8000──▶ uvicorn (FastAPI, 1 worker, serves API + built React UI)
                                              │  psycopg pool
                                              ▼
                                   PostgreSQL 16 + pgvector  (system of record)
```
The single uvicorn worker holds the derived in-RAM structures (HNSW graph, BM25 postings, profile cache) for write-through
consistency; at this scale one worker handles dozens of requests per second. Scaling out = read replicas + the pgvector
backend (`dense_backend="pgvector"`), see doc 04.

## One-command install (run **on the VM**)

```bash
curl -fsSL https://raw.githubusercontent.com/self-Puneet/Semantic-Text-Intelligence-System/claude/postgres-jwt-demo/deploy/deploy.sh | bash
```
or from a checkout: `bash deploy/deploy.sh`. It is idempotent (re-run to update). It:
1. installs PostgreSQL 16 + `postgresql-16-pgvector`, nginx, Python venv tools (adds the PGDG apt repo on 22.04);
2. creates role/database `sti` with a random password and a random JWT secret, written to `/etc/sti.env` (mode 600);
3. clones the branch to `/opt/sti`, builds `/opt/sti/.venv`, installs `requirements.txt` (ONNX models are downloaded on first use);
4. restores `deploy/sti_demo.dump` if present, otherwise seeds from `data/demo` (`scripts/seed_db.py`, ≈ 6–10 min);
5. installs `sti.service` (systemd, auto-restart) and an nginx site proxying `:80` → `:8000`;
6. waits for `/api/health` and prints the URL.

Then open `http://<vm-ip>/` and click a demo account (password `demo1234`).

## What could and could not be done from the build sandbox (read this first)

The VM at the address supplied with the task (user `ubuntu`) was **not reachable from the sandbox in which this work was built**: all three
supplied private keys were tried and the connection was refused at TCP port 22 for each, so **nothing has been deployed from here and
no key was verified to work** (the cause — security group, network egress policy or a different key — could not be determined from
the sandbox). The deployment is therefore delivered as an idempotent installer plus a pre-built database dump, to be run once on the VM:

1. open **TCP 80** (and 22 for yourself) in the VM's security group;
2. on the VM run the one-liner above (it clones this branch, installs PostgreSQL 16 + pgvector, restores `deploy/sti_demo.dump`
   — 1,164 documents, 18,978 sentences, 13 users, topics, 570 events — and starts the service);
3. open `http://<vm-ip>/`. Nothing in this repository contains a private key (`*.pem` is git-ignored).

The dump contains the bcrypt hashes of the demo password `demo1234`. **Change it (or disable `STI_DEMO_MODE`) before exposing the VM
publicly**: with `STI_DEMO_MODE=1` the sign-in page lists all demo accounts, and `/etc/sti.env` holds a random JWT secret generated at install time.

## Operations
| Task | Command |
|---|---|
| status / logs | `systemctl status sti` · `journalctl -u sti -f` |
| restart | `sudo systemctl restart sti` (index rebuilt from Postgres in ≈ 2 s) |
| psql | `sudo -u postgres psql sti` — tables: tenants, users, refresh_tokens, documents, chunks, sentences, topics, topic_assignments, events, user_profiles, user_interests, search_log, analysis_results |
| reset demo data | `cd /opt/sti && sudo -u sti bash -c 'set -a; . /etc/sti.env; .venv/bin/python scripts/seed_db.py --reset'` |
| backup | `sudo -u postgres pg_dump -Fc sti > sti.dump` |
| update code | `bash /opt/sti/deploy/deploy.sh` |
| rotate JWT secret | edit `STI_JWT_SECRET` in `/etc/sti.env`, `systemctl restart sti` (all sessions end) |
| hide demo chips | `STI_DEMO_MODE=0` in `/etc/sti.env` |

## Verifying
```bash
curl -s localhost/api/health                       # boot stats per tenant
TOKEN=$(curl -s localhost/api/auth/login -H 'content-type: application/json' -d '{"username":"alice","password":"demo1234"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
curl -s "localhost/api/search?q=quantum+error+correction" -H "authorization: Bearer $TOKEN" | head -c 600
```

## Local development
```bash
sudo apt-get install postgresql postgresql-16-pgvector        # then create role/db sti (see deploy.sh)
pip install -r requirements.txt
python scripts/seed_db.py --reset
uvicorn api.main:app --port 8000                              # API + built UI at http://localhost:8000
cd frontend && npm ci && npm run dev                          # hot-reload UI on :5173 (proxies /api)
pytest                                                        # unit tests + API tests (API tests skip without Postgres)
```


---

# 08 — HTTP API reference

Base URL: `http://<host>/` — all endpoints live under `/api`. Interactive Swagger UI: `/docs`.
JSON in / JSON out. **Every endpoint except `/api/health`, `/api/auth/*` and `/api/auth/demo-accounts` needs
`Authorization: Bearer <access_token>`.** The tenant and the user are read from the token — they are never sent by the client.

## Authentication (JWT)

| | |
|---|---|
| Algorithm | HS256, secret from env `STI_JWT_SECRET` (set once per deployment; tokens die if it changes) |
| Access token | 30 min (`STI_ACCESS_TTL`), stateless. Claims: `sub` user id, `tid` tenant id, `role` (`admin`/`member`), `usr` username, `typ=access`, `iat`, `exp`, `jti` |
| Refresh token | 7 days (`STI_REFRESH_TTL`), `typ=refresh`, its `jti` is stored in Postgres (`refresh_tokens`). **Rotating**: every refresh revokes the old token and returns a new pair; logout revokes. |
| Passwords | bcrypt (cost 10) in `users.password_hash`; login does the same work for unknown users (no username oracle); both failure modes return the same `401` |
| Tenant isolation | the token's `tid` is the only tenant any query sees; the in-RAM indexes are per tenant |
| Roles | `admin`: delete documents, remove demo samples, refit topics, list users. `member`: everything else |

The SPA keeps `{access, refresh}` in `localStorage`, retries once through `/auth/refresh` on a 401, and signs out if that fails.

### `POST /api/auth/login`
`{"username": "alice", "password": "demo1234", "tenant": "nexio-hub"?}` → `200 {access_token, refresh_token, token_type, expires_in, user:{user_id, username, display_name, role, persona, tenant_id}}` · `401 {"detail":"Incorrect username or password"}`
(`tenant` defaults to `STI_DEFAULT_TENANT`.)

### `POST /api/auth/refresh`   `{"refresh_token": "..."}` → new token pair (old refresh token is revoked) · `401` if revoked/expired/reused
### `POST /api/auth/logout`    `{"refresh_token": "..."}` → `{ok:true}`
### `GET  /api/auth/me`        → user + `profile` (interest vectors count, top topics, viewed/saved/hidden counts)
### `GET  /api/auth/demo-accounts` (public, only when `STI_DEMO_MODE=1`) → `{enabled, password, accounts:[{username, display_name, role, persona}]}`
### `GET  /api/health` (public) → `{status, boot:{tenant:{documents, chunks, topics, seconds}}, tenants}`

## Search and feed

### `GET /api/search?q=…&top_k=10&personalize=true&rerank=true&topic_id=…`
`q` 1–500 chars. Returns
```json
{ "results": [ { "document_id", "chunk_id", "score", "title", "evidence", "evidence_sentence", "section",
                 "scores": {"semantic","lexical","rerank","freshness","topic_match","user"},
                 "topics": [{"topic_id","label","weight"}], "metadata": {"source", …}, "created_at", "is_outlier" } ],
  "timings": {"embed_query","retrieve","rerank","total"},      // ms
  "query_topics": [{"topic_id","label","weight"}], "query_confidence",
  "confidence": {"level": "ok|low", "reason": "", "top_cosine": 0.71, "top_rerank": 0.93, "topic_kappa": 0.54},
  "reranked": true,
  "profile": "personal_search_rerank", "personalized": true }
```
`confidence.level = "low"` means the library holds nothing closely about the query (best cosine < 0.39) or the query does not look English;
results are still returned, the UI shows a "Weak match" banner. A blank / whitespace-only `q` returns `422 {"detail": "Query is empty"}`.
`personalize` is silently ignored for users with no interest vectors (cold start). Every search is written to `search_log` and, for the
signed-in user, recorded as a `search_query` event.

### `GET /api/feed?top_k=10` → `{results:[…, "reason"], cold_start, profile}`
No query: interest vectors → dense search → fusion → blend → seen-penalty → MMR → document-level topic quota → one exploration slot. Hidden, saved, self-authored and outlier items are excluded.

### `POST /api/events`  `{"document_id", "event_type": view|click|long_dwell|like|save|share|hide|not_interested|quick_bounce}`
Appended to the `events` table, applied to the in-RAM profile and persisted to `user_profiles` / `user_interests`. `404` unknown document, `422` bad type.
### `DELETE /api/me/history` — right to be forgotten: deletes the caller's events and profile.

## Documents

### `POST /api/documents`  `{"title": "", "text": "…"}` (≤ 400k chars)
→ `200 {status: accepted|updated|duplicate, document_id, n_chunks, n_sentences, n_tokens, topics:[…], is_outlier, topic_confidence, duplicate_of, duplicate_score, warnings:[…], similar_to:[…], seconds, timings}`
or `422 {detail, code}` with `code ∈ empty | too_short | unsupported_language | invalid`.
### `POST /api/documents/upload` — multipart `file` (.txt/.md/.html, ≤ 2 MB) + optional `title`; same response.
### `GET /api/documents?offset=0&limit=20&q=` → `{total, items:[{document_id, title, created_at, source, topics, is_outlier, n_chunks}]}` (newest first; `q` = title substring)
### `GET /api/documents/{id}` → full text, topics (soft), N_eff, per-chunk sections/previews, engagement, quality, `related[]`
### `DELETE /api/documents/{id}` (admin) → `{deleted, promoted_duplicate}` — removes Postgres rows (cascade), the HNSW/BM25 entries and, if it was the canonical copy of near-duplicates, promotes one of them.

## Demo helpers (the “un-entered data”)

### `GET  /api/demo/samples` → 88 held-out items `{id, kind, title, expect, preview, chars, ingested, document_id}`
### `POST /api/demo/samples/{id}/ingest` → same shape as ingest, or `{status:"rejected", code, message, expect}` (200) for inputs that are *supposed* to be rejected
### `POST /api/demo/samples/{id}/remove` (admin) — delete a previously ingested sample so it can be demoed again.

## Topics and insights

### `GET /api/topics` → `{themes:[{theme_id,label,keywords,n_documents,topics:[{topic_id,label,keywords,n_documents}]}]}`
### `GET /api/topics/{topic_id}/documents?limit=20` → ranked documents of a topic or theme (topic_page blend)
### `GET /api/insights/overview` → `{stats, boot, refit, users?}` (users only for admins)
### `GET /api/insights/analysis` / `GET /api/insights/analysis/{name}` — stored evaluation (`evaluation`) and scaling (`scaling`) results
### `POST /api/admin/refit` (admin) → `{started}`; runs topic discovery in a background thread (≈1–2 min for the demo tenant), keeps topic ids stable by centroid matching, re-assigns every unit and rebuilds user profiles from the event log.

## Errors
`401` missing/invalid/expired token (`WWW-Authenticate: Bearer`) · `403` admin only · `404` unknown id · `422` validation (`code` for ingest rejections).

## Environment variables
`STI_DATABASE_URL`, `STI_JWT_SECRET`, `STI_DEFAULT_TENANT` (nexio-hub), `STI_DEMO_MODE` (1), `STI_DEMO_PASSWORD` (demo1234), `STI_ACCESS_TTL`, `STI_REFRESH_TTL`.


---

