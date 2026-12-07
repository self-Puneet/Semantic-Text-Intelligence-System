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
