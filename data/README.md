# Experiment datasets

Three datasets, picked to exercise different parts of the design spec
(`docs/design-spec` conversation) and to double as multi-tenant fixtures —
each one splits naturally into several "tenants" with their own topic space,
so the system's per-tenant isolation (tab 8) can be tested without needing
real multi-customer data.

## 1. `raw/20newsgroups/20news-18828/`

Source: http://qwone.com/~jason/20Newsgroups/20news-18828.tar.gz (cleaned,
deduplicated version). 18,828 Usenet posts across 20 categories, one
directory per category, one file per post.

- Use for: chunking (tab 1), topic discovery quality against known labels
  (tab 3), similarity clustering (tab 6).
- Suggested tenant split: group the 20 categories into tenants by top-level
  prefix — `comp.*` (5 groups), `rec.*` (4), `sci.*` (4), `talk.*` + `alt.*`
  + `soc.*` (4), `misc.forsale` (1). Each tenant then has its own coherent
  topic space, which is what the spec assumes (tab 8: "topics are not
  shared across tenants").

## 2. `raw/amazon_reviews_2023/`

Source: McAuley-Lab/Amazon-Reviews-2023 on Hugging Face (raw review and
item-metadata files), sampled rather than fetched in full — the full files
run 300MB–1GB+ per category.

- `reviews_<category>.jsonl` — 1,500 reviews per category (first 1,500 lines
  of each category's file, newest-first ordering as published). Fields:
  `user_id`, `asin`/`parent_asin`, `rating`, `title`, `text`, `timestamp`,
  `helpful_vote`, `verified_purchase`.
- `meta_<category>.jsonl` — 800 item records per category (title,
  description, price, average_rating, features, images, etc.).
- Categories fetched: `All_Beauty`, `Software`, `Musical_Instruments`,
  `Office_Products`.
- Use for: personalization (tab 5) — real `user_id` + `timestamp` +
  short review text gives genuine event sequences to build long-term/session
  interest vectors and topic affinity against; short-text chunking rule
  (tab 1, most reviews are under 128 tokens); scoring/ranking blend
  profiles (tab 7, has rating + helpful_vote as a quality signal).
- Suggested tenant split: one tenant per product category — this is the
  cleanest multi-tenant mapping since each category is already a separate
  file with its own vocabulary, users and item catalog (users do not
  overlap across Amazon categories in this sample, which also matches the
  spec's "profiles are per tenant and never shared" rule).

## 3. `raw/arxiv/`

Source: public arXiv Atom API (`export.arxiv.org/api/query`), no key
needed. `fetch_arxiv.py` pulls recent submissions for four category
groups, 400 records each (1,600 total).

- `arxiv_cs.jsonl` — cs.AI / cs.CL / cs.LG / cs.IR
- `arxiv_physics.jsonl` — physics.gen-ph / astro-ph.GA / cond-mat.mtrl-sci
- `arxiv_q-bio.jsonl` — q-bio.GN / q-bio.PE / q-bio.NC
- `arxiv_econ_stat.jsonl` — econ.GN / stat.ME / stat.ML

Each record: `id`, `title`, `abstract`, `authors`, `categories` (arXiv's own
multi-label tags — 57–82% of records carry 2+ categories in this sample),
`primary_category`, `published`, `updated`, `tenant`.

- Use for: multi-label topic weight evaluation (tab 3 names "arXiv papers
  with several categories" explicitly as the calibration corpus for τ/θ and
  multi-label F1); longer-form document chunking (abstracts run 100–300
  tokens, good for testing the semantic-boundary cut rule against a single
  paragraph); topic hierarchy / topic relationship graph (tab 6) using the
  existing arXiv category taxonomy as ground truth to check NPMI co-occurrence
  against.
- Tenant split: the four pulls are already four tenants (`tenant` field is
  stamped on every record). Re-run `fetch_arxiv.py` with more entries in
  `QUERIES`/`PER_QUERY` for a larger sample if needed — it's polite-rate-limited
  (3s between batches) so a bigger pull takes longer but needs no code changes.

## Sizes

| Dataset | Size on disk | Docs |
|---|---|---|
| 20 Newsgroups | ~84 MB | 18,828 |
| Amazon Reviews 2023 (sampled) | ~17 MB | 6,000 reviews + 3,200 item records |
| arXiv (sampled) | ~3 MB | 1,600 abstracts |

Nothing here is committed to git yet — add a `data/` entry to `.gitignore`
before committing code if these raw dumps shouldn't go into version control.
