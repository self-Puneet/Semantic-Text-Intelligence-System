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
