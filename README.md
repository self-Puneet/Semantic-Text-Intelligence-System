# Semantic-Text-Intelligence-System

A working implementation of the design spec (chunking → embeddings → topic
modelling → retrieval → personalization → clustering → scoring → data
flow), wired into a multi-tenant FastAPI service with a dashboard for
manually spectating how the platform performs for two independent
"customers" (tenants), each with their own users.

## Project layout

```
src/sti/            Core pipeline, one module per spec tab:
  models.py            document/chunk/sentence data model
  config.py             all tunable parameters, named to match the spec
  text_utils.py, segmentation.py, dedup.py, chunking.py   -- tab 1
  embeddings.py, sparse.py                                -- tab 2
  topics.py                                                -- tab 3
  index.py                                                 -- tab 4
  personalization.py                                       -- tab 5
  clustering.py                                             -- tab 6
  scoring.py                                                -- tab 7
  pipeline.py           orchestration + multi-tenant System -- tab 8
  persistence.py        pickle cache for the built demo dataset

api/                 FastAPI app (api/main.py) + pydantic schemas
frontend/            React + TypeScript + Tailwind app (Vite), react-router.
                     Builds to frontend/dist, which api/main.py serves at
                     /ui (with a real SPA fallback, not just StaticFiles'
                     single-root one -- deep links like /ui/integration
                     work on refresh). Pages:
                       /            product landing page
                       /integration 3-step integration guide + code tabs
                       /widgets     live embeddable search + feed widgets,
                                    genuinely calling the real API
                       /dashboard   the internal multi-tenant test console
                                    (tenant switcher, "viewing as" per-user
                                    feed, search, events, documents, topics)
                     src/widgets/ holds the actual embeddable components
                     (SearchWidget, FeedWidget) shown on /widgets -- the
                     same components a customer would drop into their site
scripts/
  build_demo.py         builds the 2-tenant demo (see below) and caches it
  load_datasets.py      dataset loaders + the 20-Newsgroups cleaning step
                         build_demo.py reuses
data/                Downloaded datasets (see data/README.md) +
                     demo_system.pkl (built dataset cache, gitignored)
tests/               139 tests: fake-embedder unit/integration (fast),
                     real-model smoke tests, API tests, persistence
                     round-trip test
NOTES.md             Known environment limitation (hnswlib/hdbscan can't
                     build here) and how the pipeline falls back
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`hnswlib` and `hdbscan` are **not** in requirements.txt because their
native builds fail on this machine's broken SDK (see NOTES.md). The
pipeline falls back automatically to exact brute-force dense search and a
cosine-threshold clusterer when they're missing -- no code changes needed
if you later install them on a machine where they build.

## Running the tests

```bash
source .venv/bin/activate
python3 -m pytest tests/ -q
```

## Running the API + dashboard

The dashboard is a React app (`frontend/`, Vite + TypeScript + Tailwind);
`api/main.py` serves both the JSON API and that app's production build
(`frontend/dist`, mounted at `/ui`). `./run.sh` is the one-step way to run
it -- creates the Python venv, installs frontend deps, builds the
dashboard, then starts the server and opens it in your browser:

```bash
./run.sh                  # build + start on port 8000, open the browser
./run.sh --dev            # hot-reload dev mode: backend on :8000, UI on :5173
./run.sh --port 8080      # different backend port
./run.sh --skip-demo      # boot empty (fast, no model needed)
./run.sh --rebuild-demo   # ignore any cached data/demo_system.pkl and rebuild
./run.sh --no-open        # don't auto-open a browser
./run.sh --no-reload      # disable uvicorn's --reload, for a steady demo run
```

`--dev` is what you want while editing the dashboard: it starts the Vite
dev server (hot module reload) alongside the backend and proxies the
frontend's API calls back to it, so there's no CORS friction and no
rebuild-on-every-change. Without `--dev`, the frontend is built once
(production bundle) and served by the same process as the API -- one URL,
one port, closer to how it'd actually be deployed.

Equivalently, by hand:

```bash
source .venv/bin/activate
cd frontend && npm install && npm run build && cd ..
uvicorn api.main:app --reload --port 8000
# or, for frontend hot-reload: cd frontend && npm run dev  (separate terminal)
```

On first run (no `data/demo_system.pkl` yet) the API builds the 2-tenant
demo dataset from scratch -- real embedding-model inference over ~2000
documents, a few minutes. Every run after that loads the cached pickle in
well under a second. Env vars (`run.sh`'s flags set these for you):

```bash
STI_SKIP_DEMO_DATA=1 uvicorn api.main:app --port 8000   # boot empty, fast
STI_REBUILD_DEMO=1 uvicorn api.main:app --port 8000      # ignore the cache, rebuild
```

Then open **http://127.0.0.1:8000/ui/** for the dashboard (or
**http://127.0.0.1:5173/** in `--dev` mode), or hit the API directly --
interactive docs at **http://127.0.0.1:8000/docs**.

## The 2-tenant demo

Two tenants, simulating two independent customers of the same platform,
built by `scripts/build_demo.py` from the already-downloaded datasets
(no new downloads needed):

| Tenant | Source | Documents | Users | Regime |
|---|---|---|---|---|
| `newsdesk` | 20 Newsgroups (cleaned of headers/quotes/signatures) | ~1000 | 10, 2 per persona (Computing / Recreation & Sports / Science / Politics & Religion / Marketplace) | **long-form** — real Usenet posts, some several thousand tokens |
| `reviewstream` | Amazon Reviews 2023, 4 categories | ~1000 | 10, spread across persona categories (Beauty / Software / Musicians / Office) | **short-form** — most reviews trigger the tab-1 short-text single-chunk rule |

This pair is deliberately chosen to show the platform under two very
different document-length regimes with the same code path.

Each document carries an `author_user_id` + `author_display_name` (one of
that tenant's 10 users "uploaded" it), and every user has a simulated
history of ~28 realistic engagement events (view/click/save/like/
long_dwell/hide, weighted ~70% toward their own persona, ~30% exploring
elsewhere in the tenant, applied in chronological order) -- so every
user's personalization profile (interest vectors, topic affinities) is
real, not a placeholder.

**Tenant isolation is structural**, not a UI convention: every document,
chunk, index, topic model and user profile lives under its own
`tenant_id` key in `System.tenants`, and no pipeline method ever reads
across tenant keys -- there's no code path that *could* leak tenant A's
data into tenant B. **Within** a tenant, a user's feed deliberately
surfaces content from *other* users (that's the point of `GET
/tenants/{tenant}/feed` -- see tab 5's "Recommendations/feed" row): pick a
user in the dashboard and their feed shows documents authored by anyone
else in that same tenant, ranked by their own interest vectors.

### Dashboard

- **Tenant switcher** (left) -- exactly the 2 tenants above.
- **User switcher** (left, below tenants) -- the selected tenant's 10
  users, each showing upload/interest counts; clicking one sets a
  "Viewing as ..." banner and drives the Feed, auto-fills the user id into
  Search/Events, and can filter the Documents list to just that user's
  uploads.
- **Feed** -- that user's personalized, no-query recommendation feed
  (cold-start users fall back to recent documents, clearly badged).
- **Search**, **Personalization events**, **Documents**, **Topics &
  groups** -- as before, now author-aware.
- **Advanced: ingest a custom document** (collapsed by default) -- still
  there for ad-hoc testing beyond the curated 2-tenant demo.

## Known limitation

See [NOTES.md](NOTES.md) -- `hnswlib` and `hdbscan` can't build on this
machine due to a broken macOS SDK; the pipeline's documented fallbacks
(exact brute-force dense search, cosine-threshold clustering) are what's
actually running in this environment. Both are correctness-equivalent or
close to it at this project's test scale; see NOTES.md for specifics,
including a real-data issue the fallback clusterer's default threshold
caused and the fix applied, and a decay-overflow bug the demo's event
simulation surfaced in `sti/personalization.py`.
