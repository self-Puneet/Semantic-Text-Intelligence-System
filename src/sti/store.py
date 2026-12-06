"""PostgreSQL repository: the system of record (replaces the old pickle cache).

Everything durable lives here -- tenants, users (bcrypt hashes), documents, chunks,
sentences (with pgvector embeddings), topics, sparse topic assignments, the append-only
event log, user profiles, JWT refresh tokens, the search log and analysis results.
The in-RAM structures in `pipeline.System` are *derived* from these tables and are
rebuilt at startup; every mutation is written through in the same request.
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from .dedup import sig_to_bytes
from .models import Chunk, Document, Sentence

SCHEMA_PATH = Path(__file__).parent / "db" / "schema.sql"


def _ts(epoch: float | None) -> datetime:
    return datetime.fromtimestamp(epoch or time.time(), tz=timezone.utc)


def _epoch(dt) -> float:
    return dt.timestamp() if dt is not None else 0.0


def _vec(v):
    if v is None:
        return None
    if hasattr(v, "to_numpy"):  # pgvector.Vector
        return np.asarray(v.to_numpy(), dtype=np.float32)
    return np.asarray(v, dtype=np.float32)


class PgStore:
    def __init__(self, dsn: str, dim: int = 384, max_size: int = 10):
        self.dsn, self.dim = dsn, dim
        self._configure_lock = threading.Lock()
        self._bootstrap_extension()
        from pgvector.psycopg import register_vector
        from psycopg.adapt import Loader

        class _NumpyVecLoader(Loader):
            """Text-format loader: pgvector '[0.1,0.2]' -> float32 ndarray (no Vector wrapper)."""

            def load(self, data):
                s = bytes(data).decode()
                return np.fromstring(s[1:-1], dtype=np.float32, sep=",")

        def _configure(conn):
            register_vector(conn)
            info = register_vector.__globals__["TypeInfo"].fetch(conn, "vector")
            conn.adapters.register_loader(info.oid, _NumpyVecLoader)

        self.pool = ConnectionPool(
            dsn, min_size=1, max_size=max_size, kwargs={"row_factory": dict_row},
            configure=_configure, open=True,
        )

    def _bootstrap_extension(self) -> None:
        import psycopg

        with psycopg.connect(self.dsn, autocommit=True) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")

    @contextmanager
    def conn(self):
        with self.pool.connection() as c:
            yield c

    def close(self) -> None:
        self.pool.close()

    # ------------------------------------------------------------ schema
    def init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text().replace("{DIM}", str(self.dim))
        with self.conn() as c:
            c.execute(sql)

    def reset_tenant_data(self, tenant_id: str) -> None:
        """Delete a tenant's content (not its users). Used by the seeding script."""
        with self.conn() as c:
            for t in ("topic_assignments", "events", "user_profiles", "user_interests", "search_log",
                      "sentences", "chunks", "documents", "topics"):
                c.execute(f"DELETE FROM {t} WHERE tenant_id = %s", (tenant_id,))

    # ----------------------------------------------------------- tenants
    def ensure_tenant(self, tenant_id: str, name: str, config: dict | None = None, embedding_model: str | None = None):
        with self.conn() as c:
            c.execute(
                """INSERT INTO tenants (tenant_id, name, config, embedding_model) VALUES (%s,%s,%s,%s)
                   ON CONFLICT (tenant_id) DO UPDATE SET name = EXCLUDED.name,
                   embedding_model = COALESCE(EXCLUDED.embedding_model, tenants.embedding_model)""",
                (tenant_id, name, Jsonb(config or {}), embedding_model),
            )

    def list_tenants(self) -> list[dict]:
        with self.conn() as c:
            return c.execute("SELECT * FROM tenants ORDER BY tenant_id").fetchall()

    def get_tenant(self, tenant_id: str) -> dict | None:
        with self.conn() as c:
            return c.execute("SELECT * FROM tenants WHERE tenant_id=%s", (tenant_id,)).fetchone()

    def update_tenant_config(self, tenant_id: str, patch: dict) -> None:
        with self.conn() as c:
            c.execute("UPDATE tenants SET config = config || %s WHERE tenant_id=%s", (Jsonb(patch), tenant_id))

    def bump_topic_version(self, tenant_id: str) -> int:
        with self.conn() as c:
            row = c.execute("UPDATE tenants SET topic_version = topic_version + 1 WHERE tenant_id=%s "
                            "RETURNING topic_version", (tenant_id,)).fetchone()
            return row["topic_version"]

    # ------------------------------------------------------------- users
    def create_user(self, user_id, tenant_id, username, display_name, password_hash, role="member", persona=None):
        with self.conn() as c:
            c.execute(
                """INSERT INTO users (user_id, tenant_id, username, display_name, password_hash, role, persona)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (user_id) DO UPDATE SET display_name=EXCLUDED.display_name,
                   password_hash=EXCLUDED.password_hash, role=EXCLUDED.role, persona=EXCLUDED.persona""",
                (user_id, tenant_id, username, display_name, password_hash, role, persona),
            )

    def get_user_by_username(self, tenant_id: str, username: str) -> dict | None:
        with self.conn() as c:
            return c.execute("SELECT * FROM users WHERE tenant_id=%s AND lower(username)=lower(%s)",
                             (tenant_id, username)).fetchone()

    def get_user(self, user_id: str) -> dict | None:
        with self.conn() as c:
            return c.execute("SELECT * FROM users WHERE user_id=%s", (user_id,)).fetchone()

    def list_users(self, tenant_id: str) -> list[dict]:
        with self.conn() as c:
            return c.execute("SELECT user_id, tenant_id, username, display_name, role, persona, created_at "
                             "FROM users WHERE tenant_id=%s ORDER BY role, display_name", (tenant_id,)).fetchall()

    # --------------------------------------------------- refresh tokens
    def save_refresh(self, jti: str, user_id: str, expires_at: datetime) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO refresh_tokens (jti, user_id, expires_at) VALUES (%s,%s,%s)", (jti, user_id, expires_at))

    def refresh_valid(self, jti: str) -> bool:
        with self.conn() as c:
            r = c.execute("SELECT 1 FROM refresh_tokens WHERE jti=%s AND NOT revoked AND expires_at > now()", (jti,)).fetchone()
            return r is not None

    def revoke_refresh(self, jti: str) -> None:
        with self.conn() as c:
            c.execute("UPDATE refresh_tokens SET revoked = TRUE WHERE jti=%s", (jti,))

    def revoke_all_refresh(self, user_id: str) -> None:
        with self.conn() as c:
            c.execute("UPDATE refresh_tokens SET revoked = TRUE WHERE user_id=%s", (user_id,))

    # --------------------------------------------------------- documents
    def save_ingest(self, doc: Document, sentences: list[Sentence], chunks: list[Chunk],
                    source: str | None = None) -> None:
        """One transaction: document + chunks + sentences + sparse topic assignments."""
        with self.conn() as c, c.transaction():
            self._upsert_document(c, doc, source)
            c.execute("DELETE FROM chunks WHERE doc_id=%s", (doc.id,))
            c.execute("DELETE FROM sentences WHERE doc_id=%s", (doc.id,))
            c.execute("DELETE FROM topic_assignments WHERE tenant_id=%s AND unit_id = ANY(%s)",
                      (doc.tenant_id, [doc.id] + [ch.id for ch in chunks]))
            with c.cursor() as cur:
                cur.executemany(
                    """INSERT INTO sentences (sent_id, doc_id, chunk_id, tenant_id, ordinal, text, token_count,
                       embedding, topic_weights, topic_confidence) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    [(s.id, doc.id, s.chunk_id, doc.tenant_id, s.order, s.text, s.token_count, _vec(s.embedding),
                      Jsonb(s.topic_weights), s.topic_confidence) for s in sentences])
                cur.executemany(
                    """INSERT INTO chunks (chunk_id, doc_id, tenant_id, ordinal, section, text, text_hash, token_count,
                       sentence_ids, embedding, topic_weights, topic_confidence)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    [(ch.id, doc.id, doc.tenant_id, ch.order, ch.section, ch.text, ch.text_hash, ch.token_count,
                      ch.sentence_ids, _vec(ch.embedding), Jsonb(ch.topic_weights), ch.topic_confidence) for ch in chunks])
                rows = [(doc.tenant_id, "d", doc.id, t, w) for t, w in doc.topic_weights.items()]
                rows += [(doc.tenant_id, "c", ch.id, t, w) for ch in chunks for t, w in ch.topic_weights.items()]
                cur.executemany("INSERT INTO topic_assignments (tenant_id, unit_type, unit_id, topic_id, weight) "
                                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", rows)

    def _upsert_document(self, c, doc: Document, source: str | None) -> None:
        meta = {k: v for k, v in doc.metadata.items() if not k.startswith("_")}
        c.execute(
            """INSERT INTO documents (doc_id, tenant_id, external_id, title, text, content_hash, minhash, duplicate_of,
                 duplicate_score, status, author_user_id, source, language, created_at, n_chunks, n_sentences, n_tokens,
                 embedding, topic_weights, topic_coverage, topic_confidence, is_outlier, metadata)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'active',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (doc_id) DO UPDATE SET external_id=EXCLUDED.external_id, title=EXCLUDED.title,
                 text=EXCLUDED.text, content_hash=EXCLUDED.content_hash, minhash=EXCLUDED.minhash,
                 duplicate_of=EXCLUDED.duplicate_of, duplicate_score=EXCLUDED.duplicate_score, status='active',
                 n_chunks=EXCLUDED.n_chunks, n_sentences=EXCLUDED.n_sentences, n_tokens=EXCLUDED.n_tokens,
                 embedding=EXCLUDED.embedding, topic_weights=EXCLUDED.topic_weights,
                 topic_coverage=EXCLUDED.topic_coverage, topic_confidence=EXCLUDED.topic_confidence,
                 is_outlier=EXCLUDED.is_outlier, metadata=EXCLUDED.metadata, version = documents.version + 1""",
            (doc.id, doc.tenant_id, doc.external_id, doc.title, doc.text, doc.content_hash,
             sig_to_bytes(doc.minhash) if doc.minhash is not None else None, doc.duplicate_of, doc.duplicate_score,
             doc.author_user_id, source or meta.get("source"), doc.language, _ts(doc.created_at), len(doc.chunk_ids),
             doc.n_sentences, doc.n_tokens, _vec(doc.embedding), Jsonb(doc.topic_weights), Jsonb(doc.topic_coverage),
             doc.topic_confidence, doc.is_outlier, Jsonb(meta)),
        )

    def save_duplicate(self, doc: Document) -> None:
        with self.conn() as c:
            self._upsert_document(c, doc, None)

    def delete_document(self, tenant_id: str, doc_id: str) -> list[str]:
        """Hard delete (documents -> chunks/sentences cascade). Returns the removed chunk ids."""
        with self.conn() as c, c.transaction():
            ids = [r["chunk_id"] for r in c.execute("SELECT chunk_id FROM chunks WHERE doc_id=%s", (doc_id,)).fetchall()]
            c.execute("DELETE FROM topic_assignments WHERE tenant_id=%s AND unit_id = ANY(%s)", (tenant_id, [doc_id] + ids))
            c.execute("DELETE FROM events WHERE tenant_id=%s AND document_id=%s", (tenant_id, doc_id))
            c.execute("DELETE FROM documents WHERE doc_id=%s AND tenant_id=%s", (doc_id, tenant_id))
            return ids

    def document_full(self, tenant_id: str, doc_id: str) -> dict | None:
        with self.conn() as c:
            return c.execute("SELECT doc_id, title, text, created_at, metadata, source, author_user_id, language, n_tokens "
                             "FROM documents WHERE tenant_id=%s AND doc_id=%s", (tenant_id, doc_id)).fetchone()

    def sentences_for_chunks(self, chunk_ids: list[str]) -> dict[str, list[dict]]:
        """Sentences (text + embedding) of the given chunks, in order -- used to pick the best
        evidence sentence for each result without keeping every sentence vector in RAM."""
        if not chunk_ids:
            return {}
        with self.conn() as c:
            rows = c.execute(
                """SELECT ch.chunk_id, s.sent_id, s.text, s.embedding FROM chunks ch
                   JOIN sentences s ON s.sent_id = ANY(ch.sentence_ids)
                   WHERE ch.chunk_id = ANY(%s) ORDER BY ch.chunk_id, s.ordinal""", (chunk_ids,)).fetchall()
        out: dict[str, list[dict]] = {}
        for r in rows:
            out.setdefault(r["chunk_id"], []).append({"id": r["sent_id"], "text": r["text"], "embedding": _vec(r["embedding"])})
        return out

    # ------------------------------------------------------------- load
    def load_documents(self, tenant_id: str) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                """SELECT doc_id, external_id, title, left(text, 600) AS preview, content_hash, minhash, duplicate_of,
                          duplicate_score, author_user_id, source, language, created_at, ingested_at, n_chunks, n_sentences,
                          n_tokens, embedding, topic_weights, topic_coverage, topic_confidence, is_outlier, metadata
                   FROM documents WHERE tenant_id=%s AND status='active' ORDER BY created_at""", (tenant_id,)).fetchall()

    def load_chunks(self, tenant_id: str) -> list[dict]:
        with self.conn() as c:
            return c.execute(
                """SELECT chunk_id, doc_id, ordinal, section, text, text_hash, token_count, sentence_ids, embedding,
                          topic_weights, topic_confidence FROM chunks WHERE tenant_id=%s ORDER BY doc_id, ordinal""",
                (tenant_id,)).fetchall()

    # ----------------------------------------------------------- topics
    def save_topics(self, tenant_id: str, topics: list[dict], version: int) -> None:
        with self.conn() as c, c.transaction():
            c.execute("DELETE FROM topics WHERE tenant_id=%s", (tenant_id,))
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO topics (tenant_id, topic_id, version, label, keywords, centroid, size, parent_id, level) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(tenant_id, t["topic_id"], version, t["label"], t["keywords"], _vec(t["centroid"]), t["size"], t["parent_id"], t["level"])
                     for t in topics])

    def load_topics(self, tenant_id: str) -> list[dict]:
        with self.conn() as c:
            return c.execute("SELECT topic_id, label, keywords, centroid, size, parent_id, level, version FROM topics "
                             "WHERE tenant_id=%s ORDER BY topic_id", (tenant_id,)).fetchall()

    def iter_sentences(self, tenant_id: str, batch: int = 20000):
        """Streams (ids, texts, embeddings, token_counts) in batches -- topic refit input."""
        with self.conn() as c:
            with c.cursor(name=f"sent_{int(time.time()*1e6)}") as cur:
                cur.itersize = batch
                cur.execute("SELECT sent_id, text, embedding, token_count FROM sentences WHERE tenant_id=%s ORDER BY sent_id",
                            (tenant_id,))
                ids, texts, vecs, toks = [], [], [], []
                for r in cur:
                    ids.append(r["sent_id"]); texts.append(r["text"]); vecs.append(r["embedding"]); toks.append(r["token_count"])
                    if len(ids) >= batch:
                        yield ids, texts, np.asarray(vecs, dtype=np.float32), toks
                        ids, texts, vecs, toks = [], [], [], []
                if ids:
                    yield ids, texts, np.asarray(vecs, dtype=np.float32), toks

    def write_topic_assignments(self, tenant_id: str, sentences, chunks, docs, hierarchy_rows=None) -> None:
        """Bulk write-back after a refit. sentences: [(id, weights, kappa)], chunks: [(id, weights, kappa)],
        docs: [(id, weights, coverage, kappa, is_outlier)]."""
        with self.conn() as c, c.transaction():
            with c.cursor() as cur:
                cur.executemany("UPDATE sentences SET topic_weights=%s, topic_confidence=%s WHERE sent_id=%s",
                                [(Jsonb(w), k, i) for i, w, k in sentences])
                cur.executemany("UPDATE chunks SET topic_weights=%s, topic_confidence=%s WHERE chunk_id=%s",
                                [(Jsonb(w), k, i) for i, w, k in chunks])
                cur.executemany("UPDATE documents SET topic_weights=%s, topic_coverage=%s, topic_confidence=%s, is_outlier=%s "
                                "WHERE doc_id=%s", [(Jsonb(w), Jsonb(cov), k, o, i) for i, w, cov, k, o in docs])
            c.execute("DELETE FROM topic_assignments WHERE tenant_id=%s", (tenant_id,))
            with c.cursor() as cur:
                rows = [(tenant_id, "d", i, t, w) for i, w, _cov, _k, _o in docs for t, w in w.items()]
                rows += [(tenant_id, "c", i, t, w) for i, w, _k in chunks for t, w in w.items()]
                cur.executemany("INSERT INTO topic_assignments (tenant_id, unit_type, unit_id, topic_id, weight) "
                                "VALUES (%s,%s,%s,%s,%s)", rows)

    # ------------------------------------------------- events + profiles
    def append_event(self, tenant_id, user_id, document_id, event_type, ts: float | None = None, query: str | None = None):
        with self.conn() as c:
            c.execute("INSERT INTO events (tenant_id, user_id, document_id, event_type, query, ts) VALUES (%s,%s,%s,%s,%s,%s)",
                      (tenant_id, user_id, document_id, event_type, query, _ts(ts)))

    def append_events_bulk(self, rows: list[tuple]) -> None:
        with self.conn() as c, c.cursor() as cur:
            cur.executemany("INSERT INTO events (tenant_id, user_id, document_id, event_type, query, ts) VALUES (%s,%s,%s,%s,%s,%s)",
                            [(t, u, d, e, q, _ts(ts)) for t, u, d, e, q, ts in rows])

    def load_events(self, tenant_id: str, user_id: str | None = None) -> list[dict]:
        with self.conn() as c:
            if user_id:
                return c.execute("SELECT * FROM events WHERE tenant_id=%s AND user_id=%s ORDER BY ts, event_id",
                                 (tenant_id, user_id)).fetchall()
            return c.execute("SELECT * FROM events WHERE tenant_id=%s ORDER BY ts, event_id", (tenant_id,)).fetchall()

    def delete_user_data(self, tenant_id: str, user_id: str) -> None:
        """Right to be forgotten: events + profile (the user account row is kept)."""
        with self.conn() as c, c.transaction():
            c.execute("DELETE FROM events WHERE tenant_id=%s AND user_id=%s", (tenant_id, user_id))
            c.execute("DELETE FROM user_interests WHERE tenant_id=%s AND user_id=%s", (tenant_id, user_id))
            c.execute("DELETE FROM user_profiles WHERE tenant_id=%s AND user_id=%s", (tenant_id, user_id))
            c.execute("DELETE FROM search_log WHERE tenant_id=%s AND user_id=%s", (tenant_id, user_id))

    def save_profile(self, p) -> None:
        with self.conn() as c, c.transaction():
            c.execute(
                """INSERT INTO user_profiles (tenant_id, user_id, session_vector, session_last_update, topic_affinity,
                     topic_affinity_last_update, followed_topics, total_positive_mass, updated_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s, now())
                   ON CONFLICT (tenant_id, user_id) DO UPDATE SET session_vector=EXCLUDED.session_vector,
                     session_last_update=EXCLUDED.session_last_update, topic_affinity=EXCLUDED.topic_affinity,
                     topic_affinity_last_update=EXCLUDED.topic_affinity_last_update, followed_topics=EXCLUDED.followed_topics,
                     total_positive_mass=EXCLUDED.total_positive_mass, updated_at=now()""",
                (p.tenant_id, p.user_id, _vec(p.session_vector), p.session_last_update, Jsonb(p.topic_affinity),
                 Jsonb(p.topic_affinity_last_update), sorted(p.followed_topics), p.total_positive_mass))
            c.execute("DELETE FROM user_interests WHERE tenant_id=%s AND user_id=%s", (p.tenant_id, p.user_id))
            with c.cursor() as cur:
                cur.executemany("INSERT INTO user_interests (tenant_id,user_id,idx,vector,mass,last_update) VALUES (%s,%s,%s,%s,%s,%s)",
                                [(p.tenant_id, p.user_id, i, _vec(it.vector), it.mass, it.last_update) for i, it in enumerate(p.interests)])

    def load_profiles(self, tenant_id: str) -> tuple[list[dict], dict[str, list[dict]]]:
        with self.conn() as c:
            profs = c.execute("SELECT * FROM user_profiles WHERE tenant_id=%s", (tenant_id,)).fetchall()
            ints = c.execute("SELECT * FROM user_interests WHERE tenant_id=%s ORDER BY user_id, idx", (tenant_id,)).fetchall()
        by_user: dict[str, list[dict]] = {}
        for r in ints:
            by_user.setdefault(r["user_id"], []).append(r)
        return profs, by_user

    def engagement_stats(self, tenant_id: str) -> dict[str, dict[str, int]]:
        with self.conn() as c:
            rows = c.execute("SELECT document_id, event_type, count(*) AS n FROM events WHERE tenant_id=%s AND document_id IS NOT NULL "
                             "GROUP BY 1,2", (tenant_id,)).fetchall()
        out: dict[str, dict[str, int]] = {}
        for r in rows:
            out.setdefault(r["document_id"], {})[r["event_type"]] = r["n"]
        return out

    # ----------------------------------------------------- observability
    def log_search(self, tenant_id, user_id, query, profile, n_results, latency_ms) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO search_log (tenant_id,user_id,query,profile,n_results,latency_ms) VALUES (%s,%s,%s,%s,%s,%s)",
                      (tenant_id, user_id, query[:500], profile, n_results, latency_ms))

    def recent_searches(self, tenant_id: str, user_id: str | None = None, limit: int = 8) -> list[str]:
        with self.conn() as c:
            if user_id:
                rows = c.execute("SELECT query, max(ts) AS t FROM search_log WHERE tenant_id=%s AND user_id=%s GROUP BY query "
                                 "ORDER BY t DESC LIMIT %s", (tenant_id, user_id, limit)).fetchall()
            else:
                rows = c.execute("SELECT query, max(ts) AS t FROM search_log WHERE tenant_id=%s GROUP BY query "
                                 "ORDER BY t DESC LIMIT %s", (tenant_id, limit)).fetchall()
        return [r["query"] for r in rows]

    def search_stats(self, tenant_id: str) -> dict:
        with self.conn() as c:
            r = c.execute("SELECT count(*) AS n, coalesce(avg(latency_ms),0) AS avg_ms, "
                          "coalesce(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms),0) AS p50, "
                          "coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms),0) AS p95 "
                          "FROM search_log WHERE tenant_id=%s", (tenant_id,)).fetchone()
        return {k: float(v) for k, v in r.items()}

    def set_analysis(self, name: str, payload: dict) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO analysis_results (name, payload) VALUES (%s,%s) ON CONFLICT (name) "
                      "DO UPDATE SET payload=EXCLUDED.payload, created_at=now()", (name, Jsonb(payload)))

    def list_analysis(self) -> list[str]:
        with self.conn() as c:
            return [r["name"] for r in c.execute("SELECT name FROM analysis_results ORDER BY name").fetchall()]

    def get_analysis(self, name: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT payload FROM analysis_results WHERE name=%s", (name,)).fetchone()
            return r["payload"] if r else None

    def storage_report(self, tenant_id: str) -> dict:
        """Row counts and on-disk size per table (feeds the scaling analysis + Insights page)."""
        with self.conn() as c:
            out = {}
            for t in ("documents", "chunks", "sentences", "topic_assignments", "events"):
                n = c.execute(f"SELECT count(*) AS n FROM {t} WHERE tenant_id=%s", (tenant_id,)).fetchone()["n"]
                size = c.execute("SELECT pg_total_relation_size(%s) AS s", (t,)).fetchone()["s"]
                out[t] = {"rows": n, "bytes_total_table": size}
            out["database_bytes"] = c.execute("SELECT pg_database_size(current_database()) AS s").fetchone()["s"]
            return out

    # ----------------------------------------------- pgvector dense search
    def dense_search(self, tenant_id, query, top_k, allowed_ids=None, ef_search: int = 128):
        with self.conn() as c, c.transaction():
            c.execute(f"SET LOCAL hnsw.ef_search = {int(max(ef_search, top_k))}")
            if allowed_ids is None:
                rows = c.execute("SELECT chunk_id, 1 - (embedding <=> %s) AS sim FROM chunks WHERE tenant_id=%s "
                                 "ORDER BY embedding <=> %s LIMIT %s", (_vec(query), tenant_id, _vec(query), top_k)).fetchall()
            else:
                rows = c.execute("SELECT chunk_id, 1 - (embedding <=> %s) AS sim FROM chunks WHERE tenant_id=%s AND chunk_id = ANY(%s) "
                                 "ORDER BY embedding <=> %s LIMIT %s", (_vec(query), tenant_id, list(allowed_ids), _vec(query), top_k)).fetchall()
        return [(r["chunk_id"], float(r["sim"])) for r in rows]
