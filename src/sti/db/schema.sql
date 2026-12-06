-- Semantic Text Intelligence System: PostgreSQL schema (system of record).
--
-- Postgres owns ALL durable state. The serving process keeps *derived*
-- structures in RAM (HNSW graph, BM25 postings, user-profile cache) and
-- rebuilds them from these tables at startup; every write goes through to
-- Postgres in the same request (write-through), so a restart loses nothing.
--
-- `{DIM}` is substituted with the embedding dimension (384 for MiniLM/bge-small).

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------- tenants
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id        TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    config           JSONB NOT NULL DEFAULT '{}',
    embedding_model  TEXT,
    topic_version    INT  NOT NULL DEFAULT 0,       -- bumped on every topic refit
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ------------------------------------------------------------------ users
-- Platform end-users. `password_hash` is a bcrypt hash; logins mint JWTs.
CREATE TABLE IF NOT EXISTS users (
    user_id        TEXT PRIMARY KEY,
    tenant_id      TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    username       TEXT NOT NULL,
    display_name   TEXT NOT NULL,
    password_hash  TEXT NOT NULL,
    role           TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('admin','member')),
    persona        TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, username)
);

-- JWT refresh-token registry (access tokens are stateless; refresh tokens
-- can be revoked, which is how logout works).
CREATE TABLE IF NOT EXISTS refresh_tokens (
    jti         TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    expires_at  TIMESTAMPTZ NOT NULL,
    revoked     BOOLEAN NOT NULL DEFAULT FALSE
);

-- -------------------------------------------------------------- documents
CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    external_id     TEXT,                    -- the platform's own id (e.g. arXiv id)
    title           TEXT NOT NULL DEFAULT '',
    text            TEXT NOT NULL,           -- normalised text (what was chunked)
    content_hash    TEXT NOT NULL,           -- SHA-256 of normalised text
    minhash         BYTEA,                   -- 128 x uint64 MinHash signature (near-dup)
    duplicate_of    TEXT,                    -- set => linked, NOT embedded/indexed
    duplicate_score REAL,
    status          TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','deleted')),
    author_user_id  TEXT,
    source          TEXT,
    language        TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),   -- publication/content time (freshness)
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    version         INT NOT NULL DEFAULT 1,
    n_chunks        INT NOT NULL DEFAULT 0,
    n_sentences     INT NOT NULL DEFAULT 0,
    n_tokens        INT NOT NULL DEFAULT 0,
    embedding       vector({DIM}),           -- length-weighted mean of chunk embeddings
    topic_weights   JSONB NOT NULL DEFAULT '{}',
    topic_coverage  JSONB NOT NULL DEFAULT '{}',
    topic_confidence REAL NOT NULL DEFAULT 0,
    is_outlier      BOOLEAN NOT NULL DEFAULT FALSE,   -- "about nothing we know" (outlier pool)
    metadata        JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS documents_tenant_idx   ON documents (tenant_id, status);
CREATE INDEX IF NOT EXISTS documents_hash_idx     ON documents (tenant_id, content_hash);
CREATE INDEX IF NOT EXISTS documents_external_idx ON documents (tenant_id, external_id);
CREATE INDEX IF NOT EXISTS documents_created_idx  ON documents (tenant_id, created_at DESC);

-- ----------------------------------------------------------------- chunks
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id          TEXT PRIMARY KEY,
    doc_id            TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    tenant_id         TEXT NOT NULL,
    ordinal           INT  NOT NULL,
    section           TEXT NOT NULL DEFAULT '',   -- heading path the chunk lives under
    text              TEXT NOT NULL,
    text_hash         TEXT NOT NULL,              -- skip re-embedding unchanged chunks on update
    token_count       INT  NOT NULL,
    sentence_ids      TEXT[] NOT NULL DEFAULT '{}',
    embedding         vector({DIM}),
    topic_weights     JSONB NOT NULL DEFAULT '{}',
    topic_confidence  REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS chunks_doc_idx    ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_tenant_idx ON chunks (tenant_id);
-- pgvector HNSW index: an alternative dense backend (STI_DENSE_BACKEND=pgvector)
-- and the basis of the in-database similarity benchmarks.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 150);

-- -------------------------------------------------------------- sentences
CREATE TABLE IF NOT EXISTS sentences (
    sent_id           TEXT PRIMARY KEY,
    doc_id            TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_id          TEXT,
    tenant_id         TEXT NOT NULL,
    ordinal           INT  NOT NULL,
    text              TEXT NOT NULL,
    token_count       INT  NOT NULL,
    embedding         vector({DIM}),
    topic_weights     JSONB NOT NULL DEFAULT '{}',
    topic_confidence  REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS sentences_doc_idx    ON sentences (doc_id);
CREATE INDEX IF NOT EXISTS sentences_tenant_idx ON sentences (tenant_id);

-- ----------------------------------------------------------------- topics
CREATE TABLE IF NOT EXISTS topics (
    tenant_id   TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    topic_id    TEXT NOT NULL,
    version     INT  NOT NULL DEFAULT 0,
    label       TEXT NOT NULL DEFAULT '',
    keywords    TEXT[] NOT NULL DEFAULT '{}',
    centroid    vector({DIM}) NOT NULL,
    size        INT NOT NULL DEFAULT 0,
    parent_id   TEXT,
    level       INT  NOT NULL DEFAULT 1,      -- 1 = leaf topic, 2 = parent theme
    PRIMARY KEY (tenant_id, topic_id)
);

-- Sparse topic assignments (unit_type: 'd'ocument | 'c'hunk), top-k per unit.
CREATE TABLE IF NOT EXISTS topic_assignments (
    tenant_id  TEXT NOT NULL,
    unit_type  CHAR(1) NOT NULL CHECK (unit_type IN ('d','c')),
    unit_id    TEXT NOT NULL,
    topic_id   TEXT NOT NULL,
    weight     REAL NOT NULL,
    PRIMARY KEY (unit_type, unit_id, topic_id)
);
CREATE INDEX IF NOT EXISTS topic_assign_topic_idx
    ON topic_assignments (tenant_id, topic_id, unit_type, weight DESC);

-- ----------------------------------------------- events + user profiles
-- Append-only interaction log = source of truth for profiles. A profile can
-- always be rebuilt by replaying it; "right to be forgotten" = delete rows.
CREATE TABLE IF NOT EXISTS events (
    event_id     BIGSERIAL PRIMARY KEY,
    tenant_id    TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    document_id  TEXT,
    event_type   TEXT NOT NULL,
    query        TEXT,
    ts           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS events_user_idx ON events (tenant_id, user_id, ts DESC);
CREATE INDEX IF NOT EXISTS events_doc_idx  ON events (tenant_id, document_id);

CREATE TABLE IF NOT EXISTS user_profiles (
    tenant_id                   TEXT NOT NULL,
    user_id                     TEXT NOT NULL,
    session_vector              vector({DIM}),
    session_last_update         DOUBLE PRECISION NOT NULL DEFAULT 0,
    topic_affinity              JSONB NOT NULL DEFAULT '{}',
    topic_affinity_last_update  JSONB NOT NULL DEFAULT '{}',
    followed_topics             TEXT[] NOT NULL DEFAULT '{}',
    total_positive_mass         DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, user_id)
);
CREATE TABLE IF NOT EXISTS user_interests (
    tenant_id    TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    idx          INT  NOT NULL,
    vector       vector({DIM}) NOT NULL,
    mass         DOUBLE PRECISION NOT NULL,
    last_update  DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (tenant_id, user_id, idx)
);

-- ------------------------------------------------------ observability
CREATE TABLE IF NOT EXISTS search_log (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT NOT NULL,
    user_id     TEXT,
    query       TEXT NOT NULL,
    profile     TEXT,
    n_results   INT,
    latency_ms  REAL,
    ts          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS search_log_tenant_idx ON search_log (tenant_id, ts DESC);

-- Evaluation / scaling-analysis outputs, served to the Insights page.
CREATE TABLE IF NOT EXISTS analysis_results (
    name        TEXT PRIMARY KEY,
    payload     JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
