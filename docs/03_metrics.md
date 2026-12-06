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

### A3. Topic model quality (E3)

Gold label of a document = its primary area (12 classes). Predicted label = its highest-weight leaf topic (or parent theme).

* **NMI** = 2·I(Y;C) / (H(Y)+H(C)) (scikit-learn `normalized_mutual_info_score`, arithmetic mean).
* **ARI** = adjusted Rand index (chance-corrected pair agreement; 0 = random, 1 = identical partition).
* **Purity** = (1/N) · Σ_clusters max_class |cluster ∩ class|.
  *NMI/ARI/purity under-state quality here by design:* the system discovers 25 fine topics for 12 gold areas, and
  adjacent areas (nlp/ml/cv) genuinely overlap, so a perfect score is neither expected nor desirable.
* **Effective number of topics** of a document with topic weights *w* (Σw=1): **N_eff = exp(−Σ w_k ln w_k)**
  (perplexity of the topic distribution). A single-topic doc has N_eff = 1; a doc split 50/50 has N_eff = 2.
  Soft-topic check: mean N_eff of cross-listed documents must exceed that of single-area documents.
* **Outlier rate** = share of documents flagged `is_outlier` (best centroid similarity below the learned floor).

### A4. Personalisation (E6)

* **Feed precision@10** for persona user *u* with persona areas *A_u*: share of the 10 recommended documents whose labels
  intersect *A_u*. Compared with two baselines: **random** (mean of 30 random draws of 10 documents) and **popularity**
  (10 documents with the most events).
* **Search shift** for ambiguous queries (*"attention"*, *"network"*, *"optimization"* …): persona-area share of top-10 with vs.
  without personalisation, and **overlap@10** = |top10_plain ∩ top10_personal| / 10.
* **Hard-rule violations** (must be 0): hidden or already-saved documents appearing in the feed; any one topic taking more than
  the quota (40 %) of the slots.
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
* Parent **themes** = average-linkage agglomerative clustering (cosine) of the topic centroids into
  `k = clip(round(1.2·√#topics), 3, 24)` groups; theme keywords are c-TF-IDF over the members' keywords.
* Assignment of a unit with embedding *e*: `s_k = e·C_k`; keep the top *m* = 5; **w_k = softmax(s_k/τ)**, τ = 0.1; drop `w_k < θ = 0.08`;
  renormalise. **κ = max_k s_k** is the *absolute confidence*.
* **Outlier floor**: `κ_floor = percentile_3(κ over the fitted sentences)`; document-level floor = 3rd percentile of mean chunk κ.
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
  `feed` blend → *seen penalty* ×0.5 for already-viewed → MMR(0.5) → **topic quota** (≤ 40 % of slots per dominant topic) → 1 of 10 slots is
  an **exploration** item from outside the user's top-3 topics. Hidden / saved / self-authored documents are excluded.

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
* **NMI/ARI** are the standard external measures for topic/cluster discovery; **N_eff** tests the *soft* property that
  hard-label metrics cannot see.
* **Recall of the ANN index vs. exact** isolates the cost of approximation from model quality; **p95** (not just mean) is
  what users feel.
* **Power-law fits** turn point measurements into an *exponent*, which is the one number that transfers to other data sizes and
  tells you whether a component is a scaling risk (exact scan, b≈1) or safe (HNSW, b≈0.1–0.3).
