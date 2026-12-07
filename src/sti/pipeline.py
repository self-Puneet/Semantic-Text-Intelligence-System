"""Tab 8: data-flow glue. One `TenantState` per tenant (own index, topic model, user
store, dedup index -- nothing shared across tenants). `System` is the single entry
point the API layer talks to.

Persistence model: PostgreSQL (`store.PgStore`) is the system of record. Every
mutation is written through in the same request; the in-RAM structures (HNSW graph,
BM25 postings, profile cache) are *derived* and rebuilt by `System.load_from_store()`
at startup. With `store=None` the System runs purely in memory (unit tests).

Sentences are NOT kept in RAM when a store is attached (25k sentences x 384 floats is
the largest object in the system); topic refit streams them back from Postgres.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from .chunking import contextual_text, process_document
from .clustering import jensen_shannon_distance, topic_cooccurrence_npmi, topic_graph_edge_weight, topic_group_membership
from .config import DEFAULT_BLEND_PROFILES, SystemConfig
from .dedup import DedupIndex, sig_from_bytes
from .embeddings import Embedder
from .index import TenantIndex, group_chunks_to_documents, reciprocal_rank_fusion
from .models import Chunk, Document, IngestError, Sentence
from .personalization import Interest, TenantUserStore, UserProfile, now_epoch
from .text_utils import query_looks_foreign
from .scoring import (
    ScoreVector,
    apply_doc_topic_quota,
    apply_topic_quota,
    bayesian_smoothed_rate,
    blend_and_rank,
    build_score_vectors,
    freshness_score,
    mmr_diversify,
)
from .topics import (
    Topic,
    TopicModel,
    effective_num_topics,
    rollup_embedding,
    rollup_weighted_average,
    topic_coverage,
)

POSITIVE_EVENTS = {"save", "like", "share"}
HIDE_EVENTS = {"hide", "not_interested"}
VIEW_EVENTS = {"view", "click", "long_dwell"}


@dataclass
class TenantState:
    tenant_id: str
    cfg: SystemConfig
    store: object = None
    dedup_index: DedupIndex = field(default_factory=DedupIndex)
    topic_model: TopicModel = None
    index: TenantIndex = None
    users: TenantUserStore = None
    documents: dict[str, Document] = field(default_factory=dict)
    chunks: dict[str, Chunk] = field(default_factory=dict)
    sentences: dict[str, Sentence] = field(default_factory=dict)  # only populated when store is None
    engagement: dict[str, dict[str, int]] = field(default_factory=dict)  # doc_id -> event_type -> count
    user_seen: dict[str, dict[str, set]] = field(default_factory=dict)  # user_id -> {"viewed","saved","hidden"} -> doc ids
    event_log: list[tuple] = field(default_factory=list)  # (user, doc, type, ts, query) -- store=None only
    external_ids: dict[str, str] = field(default_factory=dict)  # external_id -> doc_id
    lock: threading.RLock = field(default_factory=threading.RLock)
    _doc_matrix: tuple | None = None  # (ids, matrix) cache for related-docs

    def __post_init__(self):
        self.topic_model = self.topic_model or TopicModel(tenant_id=self.tenant_id, cfg=self.cfg.topic)
        self.index = self.index or TenantIndex(self.tenant_id, self.cfg.embedding.dimension, self.cfg.index, store=self.store)
        self.users = self.users or TenantUserStore(tenant_id=self.tenant_id)

    def seen(self, user_id: str) -> dict[str, set]:
        return self.user_seen.setdefault(user_id, {"viewed": set(), "saved": set(), "hidden": set()})


@dataclass
class IngestResult:
    document: Document
    warnings: list[str] = field(default_factory=list)
    similar_to: list[dict] = field(default_factory=list)
    n_chunks: int = 0
    n_sentences: int = 0
    seconds: dict = field(default_factory=dict)
    replaced: bool = False


class System:
    """Multi-tenant entry point. One embedder (and reranker) is shared across tenants (no
    tenant-specific state); everything else is per-tenant."""

    def __init__(self, cfg: SystemConfig | None = None, embedder=None, store=None, reranker=None):
        self.cfg = cfg or SystemConfig()
        self.embedder = embedder or Embedder(self.cfg.embedding)
        self.store = store
        self._reranker = reranker
        self.tenants: dict[str, TenantState] = {}
        self._refit_status: dict[str, dict] = {}

    @property
    def reranker(self):
        if self._reranker is None and self.cfg.index.use_reranker:
            from .rerank import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(self.cfg.index.reranker_model)
        return self._reranker

    def get_tenant(self, tenant_id: str) -> TenantState:
        if tenant_id not in self.tenants:
            self.tenants[tenant_id] = TenantState(tenant_id=tenant_id, cfg=self.cfg, store=self.store)
            if self.store is not None:
                self.store.ensure_tenant(tenant_id, tenant_id, embedding_model=self.cfg.embedding.model_name)
        return self.tenants[tenant_id]

    # ================================================================ startup
    def load_from_store(self) -> dict:
        """Rebuild every tenant's in-RAM state from Postgres. Returns timing/size stats."""
        assert self.store is not None
        out = {}
        for row in self.store.list_tenants():
            t0 = time.perf_counter()
            self._load_tenant(row)
            ts = self.tenants[row["tenant_id"]]
            out[row["tenant_id"]] = {"documents": len(ts.documents), "chunks": len(ts.chunks),
                                     "topics": len(ts.topic_model.topics), "seconds": round(time.perf_counter() - t0, 2)}
        return out

    def _load_tenant(self, trow: dict) -> None:
        tid = trow["tenant_id"]
        ts = TenantState(tenant_id=tid, cfg=self.cfg, store=self.store)
        self.tenants[tid] = ts
        conf = trow.get("config") or {}

        # topics
        leaf, themes = [], []
        for r in self.store.load_topics(tid):
            t = Topic(id=r["topic_id"], centroid=np.asarray(r["centroid"], dtype=np.float32), keywords=list(r["keywords"]),
                      label=r["label"], size=r["size"], parent_id=r["parent_id"], level=r["level"])
            (themes if t.level == 2 else leaf).append(t)
        ts.topic_model.restore(leaf, themes, trow["topic_version"], conf.get("kappa_floor", 0.0), conf.get("doc_kappa_floor", 0.0))

        # documents (+ dedup registry)
        for r in self.store.load_documents(tid):
            d = Document(
                id=r["doc_id"], tenant_id=tid, text=r["preview"], raw_text="", title=r["title"], content_hash=r["content_hash"],
                duplicate_of=r["duplicate_of"], duplicate_score=r["duplicate_score"] or 0.0, language=r["language"] or "en",
                created_at=r["created_at"].timestamp(), author_user_id=r["author_user_id"], external_id=r["external_id"],
                embedding=None if r["embedding"] is None else np.asarray(r["embedding"], dtype=np.float32),
                topic_weights=r["topic_weights"], topic_coverage=r["topic_coverage"], topic_confidence=r["topic_confidence"] or 0.0,
                is_outlier=r["is_outlier"], n_sentences=r["n_sentences"], n_tokens=r["n_tokens"],
                metadata={**(r["metadata"] or {}), "source": r["source"], "ingested_at": r["ingested_at"].timestamp()},
            )
            ts.documents[d.id] = d
            if d.external_id:
                ts.external_ids[d.external_id] = d.id
            if d.duplicate_of is None and r["minhash"] is not None:
                ts.dedup_index.register(d.id, d.content_hash, sig_from_bytes(bytes(r["minhash"])))

        # chunks -> indexes
        crow = self.store.load_chunks(tid)
        ids, vecs = [], []
        for r in crow:
            doc = ts.documents.get(r["doc_id"])
            if doc is None:
                continue
            ch = Chunk(id=r["chunk_id"], tenant_id=tid, document_id=r["doc_id"], text=r["text"], order=r["ordinal"],
                       sentence_ids=list(r["sentence_ids"]), token_count=r["token_count"], section=r["section"],
                       text_hash=r["text_hash"], embedding=np.asarray(r["embedding"], dtype=np.float32),
                       topic_weights=r["topic_weights"], topic_confidence=r["topic_confidence"] or 0.0)
            ch.embed_text = contextual_text(doc.title, ch.section, ch.text, self.cfg.chunking)
            ts.chunks[ch.id] = ch
            doc.chunk_ids.append(ch.id)
            ts.index.add_chunk(ch.id, ch.document_id, ch.embed_text, ch.embedding, ch.topic_weights, self._filter_meta(doc), defer_dense=True)
            ids.append(ch.id)
            vecs.append(ch.embedding)
        if ids:
            if hasattr(ts.index.dense, "add_batch"):
                ts.index.dense.add_batch(ids, np.vstack(vecs))
            else:
                for i, v in zip(ids, vecs):
                    ts.index.dense.add(i, v)

        # profiles + engagement
        profs, ints = self.store.load_profiles(tid)
        for p in profs:
            up = UserProfile(user_id=p["user_id"], tenant_id=tid, topic_affinity=p["topic_affinity"],
                             topic_affinity_last_update=p["topic_affinity_last_update"], followed_topics=set(p["followed_topics"]),
                             total_positive_mass=p["total_positive_mass"], session_last_update=p["session_last_update"],
                             session_vector=None if p["session_vector"] is None else np.asarray(p["session_vector"], dtype=np.float32))
            up.interests = [Interest(vector=np.asarray(i["vector"], dtype=np.float32), mass=i["mass"], last_update=i["last_update"])
                            for i in ints.get(p["user_id"], [])]
            ts.users.profiles[up.user_id] = up
        ts.engagement = self.store.engagement_stats(tid)
        for e in self.store.load_events(tid):
            self._track_seen(ts, e["user_id"], e["document_id"], e["event_type"])

    @staticmethod
    def _filter_meta(doc: Document) -> dict:
        """The scalar metadata fields exposed as search filters."""
        m = {k: v for k, v in doc.metadata.items() if k in ("source", "area", "kind") and isinstance(v, (str, int, bool))}
        if doc.author_user_id:
            m["author_user_id"] = doc.author_user_id
        return m

    # ================================================================ ingest
    def ingest_document(
        self, tenant_id: str, text: str, doc_id: str | None = None, metadata: dict | None = None, title: str = "",
        created_at: float | None = None, author_user_id: str | None = None, external_id: str | None = None,
        source: str | None = None, allow_non_english: bool = False,
    ) -> IngestResult:
        """Write path (tab 8): validate -> clean -> dedup -> chunk -> embed -> topics -> persist -> index.
        Raises IngestError for input that must be rejected. If `external_id` already exists the
        document is UPDATED in place (unchanged chunks keep their embeddings: diffed by text hash)."""
        t_start = time.perf_counter()
        tenant = self.get_tenant(tenant_id)
        timings: dict[str, float] = {}
        meta = dict(metadata or {})
        if source:
            meta["source"] = source
        replaced = False
        reuse_embeddings: dict[str, np.ndarray] = {}

        with tenant.lock:
            if external_id and external_id in tenant.external_ids:
                old_id = tenant.external_ids[external_id]
                doc_id = doc_id or old_id
                for cid in tenant.documents[old_id].chunk_ids:
                    ch = tenant.chunks.get(cid)
                    if ch is not None and ch.text_hash:
                        reuse_embeddings[ch.text_hash] = ch.embedding
                self._remove_document_from_ram(tenant, old_id, keep_events=True)
                replaced = True
            doc_id = doc_id or f"{tenant_id}-doc-{uuid.uuid4().hex[:12]}"

            t0 = time.perf_counter()
            result = process_document(
                doc_id=doc_id, tenant_id=tenant_id, raw_text=text, embed_fn=self.embedder.embed_passages,
                cfg=self.cfg.chunking, dedup_index=tenant.dedup_index, metadata=meta, title=title,
                created_at=created_at or now_epoch(), author_user_id=author_user_id, external_id=external_id,
                allow_non_english=allow_non_english,
            )
            timings["chunk_and_sentence_embed"] = time.perf_counter() - t0
            doc = result.document
            doc.metadata.setdefault("source", meta.get("source", "user"))

            if doc.duplicate_of is not None:
                tenant.documents[doc_id] = doc
                if self.store is not None:
                    self.store.save_duplicate(doc)
                    doc.text, doc.raw_text = doc.text[:600], ""
                return IngestResult(doc, result.warnings + [f"Duplicate of {doc.duplicate_of} (estimated Jaccard {doc.duplicate_score:.2f}); linked, not re-indexed."],
                                    seconds=timings, replaced=replaced)
            if not result.chunks:
                raise IngestError("empty", "No indexable content.")

            # chunk embeddings (contextual header text); unchanged chunks reuse their old vector
            t0 = time.perf_counter()
            need = [c for c in result.chunks if c.text_hash not in reuse_embeddings]
            if need:
                embs = self.embedder.embed_passages([c.embed_text for c in need])
                for c, e in zip(need, embs):
                    c.embedding = e
            for c in result.chunks:
                if c.embedding is None:
                    c.embedding = reuse_embeddings[c.text_hash]
            timings["chunk_embed"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            self._assign_topics_to_new_units(tenant, result.sentences, result.chunks, doc)
            timings["topics"] = time.perf_counter() - t0
            similar = self._similar_documents(tenant, doc)

            t0 = time.perf_counter()
            if self.store is not None:
                self.store.save_ingest(doc, result.sentences, result.chunks, source=doc.metadata.get("source"))
            else:
                for s in result.sentences:
                    tenant.sentences[s.id] = s
            timings["persist"] = time.perf_counter() - t0

            tenant.documents[doc_id] = doc
            if external_id:
                tenant.external_ids[external_id] = doc_id
            fm = self._filter_meta(doc)
            for ch in result.chunks:
                tenant.chunks[ch.id] = ch
                tenant.index.add_chunk(ch.id, doc_id, ch.embed_text, ch.embedding, ch.topic_weights, fm)
            tenant._doc_matrix = None
            if self.store is not None:  # keep RAM bounded: full text lives in Postgres
                doc.text, doc.raw_text = doc.text[:600], ""
            timings["total"] = time.perf_counter() - t_start
            return IngestResult(doc, result.warnings, similar, len(result.chunks), len(result.sentences), timings, replaced)

    def _assign_topics_to_new_units(self, tenant: TenantState, sentences, chunks, document) -> None:
        model = tenant.topic_model
        embs = np.vstack([s.embedding for s in sentences])
        for s, (w, kappa) in zip(sentences, model.soft_weights_batch(embs)):
            s.topic_weights, s.topic_confidence = w, kappa
        self._rollup(sentences, chunks, document)
        document.is_outlier = model.is_outlier_kappa(document.topic_confidence, doc_level=True)

    def _rollup(self, sentences, chunks, document) -> None:
        by_id = {s.id: s for s in sentences}
        for ch in chunks:
            kids = [by_id[i] for i in ch.sentence_ids if i in by_id]
            ch.topic_weights = rollup_weighted_average([k.topic_weights for k in kids], [k.token_count for k in kids]) if kids else {}
            ch.topic_confidence = float(np.mean([k.topic_confidence for k in kids])) if kids else 0.0
        cw = [c.topic_weights for c in chunks]
        cl = [c.token_count for c in chunks]
        document.topic_weights = rollup_weighted_average(cw, cl) if cw else {}
        document.topic_coverage = topic_coverage(cw, self.cfg.topic.coverage_threshold)
        document.topic_confidence = float(np.average([c.topic_confidence for c in chunks], weights=cl)) if chunks else 0.0
        document.embedding = rollup_embedding([c.embedding for c in chunks], cl)

    def _similar_documents(self, tenant: TenantState, doc: Document, top: int = 3) -> list[dict]:
        """Semantic near-duplicates (cosine >= near_dup_cosine) are reported as a warning but still
        indexed: MinHash catches copies; embeddings catch paraphrased re-posts."""
        ids, mat = self._doc_matrix(tenant)
        if mat is None or doc.embedding is None:
            return []
        sims = mat @ doc.embedding
        order = np.argsort(-sims)[:top]
        return [{"document_id": ids[i], "title": tenant.documents[ids[i]].title, "cosine": float(sims[i])}
                for i in order if sims[i] >= self.cfg.scoring.near_dup_cosine and ids[i] != doc.id]

    def _doc_matrix(self, tenant: TenantState):
        if tenant._doc_matrix is None:
            ids = [d.id for d in tenant.documents.values() if d.embedding is not None and d.duplicate_of is None]
            mat = np.vstack([tenant.documents[i].embedding for i in ids]) if ids else None
            tenant._doc_matrix = (ids, mat)
        return tenant._doc_matrix

    # ------------------------------------------------------------ delete
    def _remove_document_from_ram(self, tenant: TenantState, doc_id: str, keep_events: bool = False) -> Document | None:
        doc = tenant.documents.pop(doc_id, None)
        if doc is None:
            return None
        for cid in doc.chunk_ids:
            tenant.index.remove_chunk(cid)
            tenant.chunks.pop(cid, None)
        if doc.external_id and tenant.external_ids.get(doc.external_id) == doc_id:
            del tenant.external_ids[doc.external_id]
        if doc.duplicate_of is None:
            tenant.dedup_index.unregister(doc_id, doc.content_hash)
        for sid in [s for s, v in tenant.sentences.items() if v.document_id == doc_id]:
            tenant.sentences.pop(sid, None)
        tenant._doc_matrix = None
        for seen in tenant.user_seen.values():
            for k in seen.values():
                k.discard(doc_id)
        tenant.engagement.pop(doc_id, None)
        return doc

    def delete_document(self, tenant_id: str, doc_id: str) -> dict:
        """Delete a document everywhere (Postgres cascade + indexes). If it was the canonical copy of
        near-duplicates, one of them is promoted (re-ingested from its stored text) so content is not lost."""
        tenant = self.get_tenant(tenant_id)
        with tenant.lock:
            doc = tenant.documents.get(doc_id)
            if doc is None:
                return {"deleted": False}
            dups = [d for d in tenant.documents.values() if d.duplicate_of == doc_id]
            self._remove_document_from_ram(tenant, doc_id)
            if self.store is not None:
                self.store.delete_document(tenant_id, doc_id)
            promoted = None
            for d in dups:
                full = self.store.document_full(tenant_id, d.id) if self.store is not None else None
                text = full["text"] if full else d.text
                tenant.documents.pop(d.id, None)
                if promoted is None:
                    try:
                        res = self.ingest_document(tenant_id, text, doc_id=d.id, title=d.title, created_at=d.created_at,
                                                   author_user_id=d.author_user_id, metadata={k: v for k, v in d.metadata.items() if k != "ingested_at"})
                        promoted = res.document.id
                    except IngestError:
                        pass
                else:  # re-link remaining duplicates to the promoted copy
                    d.duplicate_of = promoted
                    tenant.documents[d.id] = d
                    if self.store is not None:
                        self.store.save_duplicate(d)
            return {"deleted": True, "promoted_duplicate": promoted}

    # ============================================================== topics
    def refit_topics(self, tenant_id: str) -> dict:
        """Offline job (tab 8): refit on all sentences, keep ids stable by centroid matching, re-assign
        every unit, learn the outlier floors, persist, and rebuild profiles from the event log."""
        tenant = self.get_tenant(tenant_id)
        t0 = time.perf_counter()
        status = {"state": "running", "started": time.time()}
        self._refit_status[tenant_id] = status
        try:
            sent_ids, texts, embs, toks = self._all_sentences(tenant)
            if len(sent_ids) < 20:
                status.update(state="done", topics=0, note="not enough sentences to fit topics")
                return {"topics": 0, "clusters": 0}
            with tenant.lock:
                clusters = tenant.topic_model.fit(texts, embs)
            # re-assign everything
            model = tenant.topic_model
            assigned = model.soft_weights_batch(embs)
            sent_w = {sid: (w, k) for sid, (w, k) in zip(sent_ids, assigned)}
            tok_by = dict(zip(sent_ids, toks))
            chunk_rows, doc_rows, sent_rows = [], [], [(sid, w, k) for sid, (w, k) in sent_w.items()]
            chunks_by_doc: dict[str, list[Chunk]] = {}
            with tenant.lock:
                for ch in tenant.chunks.values():
                    kids = [i for i in ch.sentence_ids if i in sent_w]
                    ch.topic_weights = rollup_weighted_average([sent_w[i][0] for i in kids], [tok_by[i] for i in kids]) if kids else {}
                    ch.topic_confidence = float(np.mean([sent_w[i][1] for i in kids])) if kids else 0.0
                    chunk_rows.append((ch.id, ch.topic_weights, ch.topic_confidence))
                    tenant.index.set_topics(ch.id, ch.topic_weights)
                    chunks_by_doc.setdefault(ch.document_id, []).append(ch)
                doc_kappas = []
                for doc_id, chs in chunks_by_doc.items():
                    doc = tenant.documents.get(doc_id)
                    if doc is None:
                        continue
                    cw = [c.topic_weights for c in chs]
                    cl = [c.token_count for c in chs]
                    doc.topic_weights = rollup_weighted_average(cw, cl)
                    doc.topic_coverage = topic_coverage(cw, self.cfg.topic.coverage_threshold)
                    doc.topic_confidence = float(np.average([c.topic_confidence for c in chs], weights=cl))
                    doc_kappas.append(doc.topic_confidence)
                if doc_kappas:
                    model.doc_kappa_floor = float(np.percentile(doc_kappas, max(0.5, self.cfg.topic.outlier_percentile / 2)))
                for doc_id, chs in chunks_by_doc.items():
                    doc = tenant.documents.get(doc_id)
                    if doc is None:
                        continue
                    doc.is_outlier = model.is_outlier_kappa(doc.topic_confidence, doc_level=True)
                    doc_rows.append((doc.id, doc.topic_weights, doc.topic_coverage, doc.topic_confidence, doc.is_outlier))
                tenant.index.reset_topic_postings()
            if self.store is not None:
                v = self.store.bump_topic_version(tenant_id)
                model.version = v
                rows = [{"topic_id": t.id, "label": t.label, "keywords": t.keywords, "centroid": t.centroid, "size": t.size,
                         "parent_id": t.parent_id, "level": 1} for t in model.topics.values()]
                rows += [{"topic_id": t.id, "label": t.label, "keywords": t.keywords, "centroid": t.centroid, "size": t.size,
                          "parent_id": None, "level": 2} for t in model.themes.values()]
                self.store.save_topics(tenant_id, rows, v)
                self.store.write_topic_assignments(tenant_id, sent_rows, chunk_rows, doc_rows)
                self.store.update_tenant_config(tenant_id, {"kappa_floor": model.kappa_floor, "doc_kappa_floor": model.doc_kappa_floor})
            else:
                for sid, (w, k) in sent_w.items():
                    s = tenant.sentences[sid]
                    s.topic_weights, s.topic_confidence = w, k
            self.rebuild_profiles(tenant_id)
            out = {"topics": len(model.topics), "themes": len(model.themes), "clusters": len(clusters),
                   "outlier_documents": sum(1 for d in tenant.documents.values() if d.is_outlier), "version": model.version,
                   "kappa_floor": round(model.kappa_floor, 4), "seconds": round(time.perf_counter() - t0, 1)}
            status.update(state="done", **out)
            return out
        except Exception as e:  # noqa: BLE001
            status.update(state="failed", error=str(e))
            raise

    def refit_status(self, tenant_id: str) -> dict:
        return self._refit_status.get(tenant_id, {"state": "idle"})

    def _all_sentences(self, tenant: TenantState):
        if self.store is None:
            ss = [s for s in tenant.sentences.values() if s.embedding is not None]
            return [s.id for s in ss], [s.text for s in ss], np.vstack([s.embedding for s in ss]) if ss else np.zeros((0, 1)), [s.token_count for s in ss]
        ids, texts, mats, toks = [], [], [], []
        for i, t, e, k in self.store.iter_sentences(tenant.tenant_id):
            ids += i; texts += t; mats.append(e); toks += k
        return ids, texts, (np.vstack(mats) if mats else np.zeros((0, 1))), toks

    def refresh_rollups(self, tenant_id: str) -> None:  # kept for API compatibility
        self.refit_topics(tenant_id)

    # ================================================================ query
    def _normalize_query(self, q: str) -> str:
        q = " ".join((q or "").split())
        if not q:
            raise ValueError("Query is empty.")
        return q[:500]

    def search(
        self, tenant_id: str, query_text: str, user_id: str | None = None, profile_name: str = "search",
        top_k: int | None = None, topic_filter: set[str] | None = None, metadata_filter: dict | None = None,
        rerank: bool | None = None, log: bool = False,
    ) -> list[dict]:
        return self.search_full(tenant_id, query_text, user_id, profile_name, top_k, topic_filter, metadata_filter, rerank, log)["results"]

    def search_full(
        self, tenant_id: str, query_text: str, user_id: str | None = None, profile_name: str = "search",
        top_k: int | None = None, topic_filter: set[str] | None = None, metadata_filter: dict | None = None,
        rerank: bool | None = None, log: bool = False, return_candidates: bool = False,
    ) -> dict:
        t_start = time.perf_counter()
        q = self._normalize_query(query_text)
        tenant = self.get_tenant(tenant_id)
        top_k = top_k or self.cfg.index.final_top_k
        timings: dict[str, float] = {}
        if not tenant.chunks:
            return {"results": [], "timings": {}, "query_topics": [], "reranked": False}

        t0 = time.perf_counter()
        qe = self.embedder.embed_queries([q])[0]
        qw, q_kappa = tenant.topic_model.soft_weights(qe)
        timings["embed_query"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        with tenant.lock:
            hits = tenant.index.search(q, qe, topic_filter, metadata_filter)
        timings["retrieve"] = time.perf_counter() - t0
        icfg = self.cfg.index
        fused = reciprocal_rank_fusion([hits["dense"], hits["lexical"]], k=icfg.rrf_k,
                                       weights=[icfg.rrf_dense_weight, icfg.rrf_lexical_weight])
        fused = fused[: icfg.rerank_top_k]
        use_rr = (icfg.use_reranker if rerank is None else rerank) and self.reranker is not None
        if use_rr:
            fused = fused[: icfg.reranker_top_n]

        dense_scores = dict(hits["dense"])
        lexical_scores = dict(hits["lexical"])
        cands = []
        profile = tenant.users.profiles.get(user_id) if user_id else None
        now = now_epoch()
        half = self.cfg.scoring.freshness_half_life_days_search * 86400
        for cid, _ in fused:
            ch = tenant.chunks.get(cid)
            if ch is None:
                continue
            doc = tenant.documents.get(ch.document_id)
            entry = {
                "chunk_id": cid, "document_id": ch.document_id,
                "semantic": dense_scores.get(cid, float(np.dot(qe, ch.embedding))),
                "lexical": lexical_scores.get(cid, tenant.index.lexical.score(q, cid)),
                "freshness": freshness_score(max(0.0, now - (doc.created_at or now)), half) if doc else 0.5,
                "topic_weights": ch.topic_weights, "topic_confidence": ch.topic_confidence,
            }
            if profile is not None:
                entry["user"] = profile.score(ch.embedding, ch.topic_weights, self.cfg.personalization)
            cands.append(entry)

        if use_rr and cands:
            t0 = time.perf_counter()
            scores = self.reranker.score(q, [tenant.chunks[c["chunk_id"]].embed_text for c in cands])
            for c, s in zip(cands, scores):
                c["rerank"] = s
            timings["rerank"] = time.perf_counter() - t0

        vectors = build_score_vectors(cands, qw, self.cfg.scoring, icfg.normalization)
        name = profile_name
        if name == "search" and profile is not None and profile.interests:
            pass  # caller chooses "personal_search" explicitly
        if use_rr and f"{name}_rerank" in DEFAULT_BLEND_PROFILES:
            name = f"{name}_rerank"
        blend = DEFAULT_BLEND_PROFILES.get(name, DEFAULT_BLEND_PROFILES["search"])
        ranked = blend_and_rank(vectors, blend)

        emb_by = {c["chunk_id"]: tenant.chunks[c["chunk_id"]].embedding for c in cands}
        lam = self.cfg.scoring.mmr_lambda_search
        diversified = mmr_diversify(ranked, emb_by, lam, top_k * 3)
        sv_by = {sv.chunk_id: sv for sv, _ in diversified}
        grouped = group_chunks_to_documents([(sv.chunk_id, sc) for sv, sc in diversified], tenant.index.chunk_document, beta=icfg.doc_score_beta)[:top_k]

        results = self._format_results(tenant, grouped, sv_by, qe)
        timings["total"] = time.perf_counter() - t_start
        if log and self.store is not None:
            try:
                self.store.log_search(tenant_id, user_id, q, name, len(results), timings["total"] * 1000)
            except Exception:  # noqa: BLE001 - logging must never break a search
                pass
        conf = self._query_confidence(q, cands, q_kappa, bool(use_rr))
        out = {"results": results, "confidence": conf, "timings": {k: round(v * 1000, 1) for k, v in timings.items()},
               "query_topics": [{"topic_id": t, "label": tenant.topic_model.label_of(t), "weight": w} for t, w in sorted(qw.items(), key=lambda x: -x[1])],
               "query_confidence": q_kappa, "reranked": bool(use_rr), "profile": name}
        if return_candidates:  # raw per-candidate features, for offline blend-weight tuning (scripts/tune_blend.py)
            out["_candidates"], out["_query_weights"], out["_chunk_document"] = cands, qw, dict(tenant.index.chunk_document)
        return out

    def _query_confidence(self, q: str, cands: list[dict], kappa: float, reranked: bool) -> dict:
        """Does the corpus actually contain something about this query? Off-domain queries (sourdough, symbols,
        stop-words) used to return confident-looking junk (docs/05, issue 'robustness #1'). Signals: best cosine
        of any candidate, best cross-encoder probability, and the query's topic kappa; thresholds are calibrated
        on in-domain vs off-domain probe queries (scripts/calibrate_confidence.py)."""
        c = self.cfg.confidence
        top_sem = max((x["semantic"] for x in cands), default=0.0)
        top_rr = max((x.get("rerank", 0.0) for x in cands), default=0.0) if reranked else None
        ok = top_sem >= c.min_top_cosine and (top_rr is None or top_rr >= c.min_top_rerank or top_sem >= c.strong_cosine)
        reason = "no close match in this library" if not ok else ""
        if query_looks_foreign(q):  # MiniLM is English-only: a Spanish query gets cosine ~0.5 with unrelated text
            ok, reason = False, "query does not look English; this library is English-only"
        return {"level": "ok" if ok else "low", "reason": reason, "top_cosine": round(float(top_sem), 3),
                "top_rerank": None if top_rr is None else round(float(top_rr), 3), "topic_kappa": round(float(kappa), 3)}

    def _format_results(self, tenant: TenantState, grouped, sv_by, qe=None) -> list[dict]:
        best_chunks = [g[2] for g in grouped]
        sent_map = self._sentences_of(tenant, best_chunks) if qe is not None else {}
        out = []
        for doc_id, score, cid in grouped:
            ch, doc = tenant.chunks.get(cid), tenant.documents.get(doc_id)
            ev_sentence = ""
            sents = sent_map.get(cid)
            if sents and qe is not None:
                sims = [float(np.dot(qe, s["embedding"])) for s in sents]
                ev_sentence = sents[int(np.argmax(sims))]["text"]
            sv = sv_by.get(cid)
            out.append({
                "document_id": doc_id, "chunk_id": cid, "score": float(score), "title": doc.title if doc else "",
                "evidence": ch.text if ch else "", "evidence_sentence": ev_sentence, "section": ch.section if ch else "",
                "scores": {k: round(v, 4) for k, v in sv.scores.items() if not k.startswith("topic:") and k != "redundancy"} if sv else {},
                "topic_weights": ch.topic_weights if ch else {},
                "topics": self._topic_labels(tenant, ch.topic_weights if ch else {}),
                "metadata": self._public_metadata(doc), "created_at": doc.created_at if doc else 0.0,
                "is_outlier": bool(doc and doc.is_outlier),
            })
        return out

    def _sentences_of(self, tenant: TenantState, chunk_ids: list[str]) -> dict[str, list[dict]]:
        if self.store is not None:
            return self.store.sentences_for_chunks(chunk_ids)
        out = {}
        for cid in chunk_ids:
            ch = tenant.chunks.get(cid)
            if ch:
                out[cid] = [{"id": s, "text": tenant.sentences[s].text, "embedding": tenant.sentences[s].embedding} for s in ch.sentence_ids if s in tenant.sentences]
        return out

    @staticmethod
    def _public_metadata(doc: Document | None) -> dict:
        if doc is None:
            return {}
        return {k: v for k, v in doc.metadata.items() if not k.startswith("_")}

    @staticmethod
    def _topic_labels(tenant: TenantState, weights: dict[str, float], n: int = 3) -> list[dict]:
        top = sorted(weights.items(), key=lambda x: -x[1])[:n]
        return [{"topic_id": t, "label": tenant.topic_model.label_of(t), "weight": round(w, 3)} for t, w in top]

    # ------------------------------------------------------------- engagement
    def _track_seen(self, tenant: TenantState, user_id: str, doc_id: str | None, event_type: str) -> None:
        if not doc_id:
            return
        seen = tenant.seen(user_id)
        if event_type in HIDE_EVENTS:
            seen["hidden"].add(doc_id)
        elif event_type in POSITIVE_EVENTS:
            seen["saved"].add(doc_id)
            seen["viewed"].add(doc_id)
        elif event_type in VIEW_EVENTS:
            seen["viewed"].add(doc_id)

    def quality(self, tenant: TenantState, doc_id: str) -> float:
        """Bayesian-smoothed engagement rate (tab 7 'quality / popularity'); 0.5-ish prior for unseen docs."""
        c = tenant.engagement.get(doc_id, {})
        pos = c.get("save", 0) + c.get("like", 0) + c.get("share", 0) + 0.5 * c.get("long_dwell", 0)
        views = sum(c.values())
        all_pos = sum(v.get("save", 0) + v.get("like", 0) + v.get("share", 0) + 0.5 * v.get("long_dwell", 0) for v in tenant.engagement.values())
        all_views = sum(sum(v.values()) for v in tenant.engagement.values())
        avg = (all_pos / all_views) if all_views else 0.3
        return bayesian_smoothed_rate(pos, views, min(max(avg, 0.02), 0.98), self.cfg.scoring.quality_prior_pseudo_count)

    def record_event(self, tenant_id: str, user_id: str, event_type: str, document_id: str | None, now: float | None = None,
                     query: str | None = None, persist: bool = True) -> None:
        tenant = self.get_tenant(tenant_id)
        now = now or now_epoch()
        profile = tenant.users.get_or_create(user_id)
        if event_type == "search_query" and query:
            qe = self.embedder.embed_queries([query])[0]
            qw, _ = tenant.topic_model.soft_weights(qe)
            profile.apply_event(event_type, qe, qw, now, self.cfg.personalization)
        else:
            doc = tenant.documents.get(document_id) if document_id else None
            if doc is None or doc.embedding is None:
                return
            profile.apply_event(event_type, doc.embedding, doc.topic_weights, now, self.cfg.personalization)
            tenant.engagement.setdefault(document_id, {}).setdefault(event_type, 0)
            tenant.engagement[document_id][event_type] += 1
            self._track_seen(tenant, user_id, document_id, event_type)
        if persist:
            if self.store is not None:
                self.store.append_event(tenant_id, user_id, document_id, event_type, ts=now, query=query)
                self.store.save_profile(profile)
            else:
                tenant.event_log.append((user_id, document_id, event_type, now, query))

    def rebuild_profiles(self, tenant_id: str) -> int:
        """Profiles are DERIVED data: replay the append-only event log against the current
        embeddings/topics (needed after a topic refit changes topic ids; also how a profile is
        recovered after any corruption). Returns the number of profiles rebuilt."""
        tenant = self.get_tenant(tenant_id)
        events = ([{"user_id": e["user_id"], "document_id": e["document_id"], "event_type": e["event_type"], "ts": e["ts"].timestamp(), "query": e["query"]}
                   for e in self.store.load_events(tenant_id)] if self.store is not None
                  else [{"user_id": u, "document_id": d, "event_type": t, "ts": ts, "query": q} for u, d, t, ts, q in tenant.event_log])
        tenant.users.profiles = {}
        tenant.engagement, tenant.user_seen = {}, {}
        for e in events:
            self.record_event(tenant_id, e["user_id"], e["event_type"], e["document_id"], now=e["ts"], query=e["query"], persist=False)
        if self.store is not None:
            for p in tenant.users.profiles.values():
                self.store.save_profile(p)
        return len(tenant.users.profiles)

    def delete_user(self, tenant_id: str, user_id: str) -> None:
        tenant = self.get_tenant(tenant_id)
        tenant.users.delete_user(user_id)
        tenant.user_seen.pop(user_id, None)
        if self.store is not None:
            self.store.delete_user_data(tenant_id, user_id)
        self.rebuild_profiles(tenant_id)  # engagement counts exclude the deleted user's events

    # ================================================================== feed
    def feed(self, tenant_id: str, user_id: str, top_k: int = 10) -> dict:
        """Tab 5 "Recommendations / feed": no query. Each of the user's interest vectors is itself a query
        to the dense index (fused with RRF across interests, weighted by interest mass). Rules found by
        testing: (1) never show documents the user hid or authored; (2) already-saved items are excluded
        and already-viewed ones demoted; (3) one exploration slot in ten comes from outside the user's top
        topics (tab 5: anti-filter-bubble); (4) no topic takes more than 40% of the slots (tab 7 quota).
        Cold start (no interests) falls back to engagement quality x freshness, spread over topics."""
        tenant = self.get_tenant(tenant_id)
        profile = tenant.users.profiles.get(user_id) or UserProfile(user_id=user_id, tenant_id=tenant_id)
        seen = tenant.seen(user_id)
        now = now_epoch()
        sc = self.cfg.scoring
        half = sc.freshness_half_life_days_feed * 86400

        def eligible(doc: Document | None) -> bool:
            # outliers ("about nothing this library covers") are searchable but never recommended: the demo's sourdough
            # note was shown to four users in their feed (cold-start pool and the exploration slot) before this rule
            return bool(doc and doc.duplicate_of is None and not doc.is_outlier and doc.id not in seen["hidden"]
                        and doc.id not in seen["saved"] and doc.author_user_id != user_id)

        if not profile.interests:
            docs = [d for d in tenant.documents.values() if eligible(d) and d.chunk_ids]
            scored = [(self.quality(tenant, d.id) * 0.5 + freshness_score(max(0.0, now - d.created_at), half) * 0.5, d) for d in docs]
            scored.sort(key=lambda x: -x[0])
            picked, per_theme = [], {}
            for s, d in scored:  # spread over themes so a cold-start feed isn't one subject
                theme = next(iter(sorted(tenant.topic_model.parent_weights(d.topic_weights).items(), key=lambda x: -x[1])), (None,))[0]
                if per_theme.get(theme, 0) >= max(1, int(top_k * sc.topic_quota_max_share)):
                    continue
                per_theme[theme] = per_theme.get(theme, 0) + 1
                picked.append((d, s))
                if len(picked) >= top_k:
                    break
            res = []
            for d, s in picked:
                ch = tenant.chunks.get(d.chunk_ids[0])
                res.append({"document_id": d.id, "chunk_id": ch.id if ch else "", "score": float(s), "title": d.title,
                            "evidence": ch.text if ch else d.text[:300], "evidence_sentence": "", "section": ch.section if ch else "",
                            "scores": {"quality": round(self.quality(tenant, d.id), 3)}, "topic_weights": d.topic_weights,
                            "topics": self._topic_labels(tenant, d.topic_weights), "metadata": self._public_metadata(d),
                            "created_at": d.created_at, "is_outlier": d.is_outlier, "reason": "Popular & recent (no history yet)"})
            return {"results": res, "cold_start": True}

        total_mass = sum(i.mass for i in profile.interests) or 1.0
        lists, weights = [], []
        with tenant.lock:
            for interest in profile.interests:
                lists.append(tenant.index.dense.search(interest.vector, self.cfg.index.dense_top_k))
                weights.append(interest.mass / total_mass)
        fused = reciprocal_rank_fusion(lists, k=self.cfg.index.rrf_k, weights=weights)[: self.cfg.index.rerank_top_k * 3]

        cands = []
        for cid, _s in fused:
            ch = tenant.chunks.get(cid)
            doc = tenant.documents.get(ch.document_id) if ch else None
            if not eligible(doc):
                continue
            cands.append({
                "chunk_id": cid, "document_id": ch.document_id,
                "user": profile.score(ch.embedding, ch.topic_weights, self.cfg.personalization),
                "freshness": freshness_score(max(0.0, now - doc.created_at), half),
                "quality": self.quality(tenant, doc.id), "topic_weights": ch.topic_weights, "topic_confidence": ch.topic_confidence,
            })
        total_aff = sum(profile.topic_affinity.values()) or 1.0
        pseudo_q = {k: v / total_aff for k, v in profile.topic_affinity.items()}
        vectors = build_score_vectors(cands, pseudo_q, sc, self.cfg.index.normalization)
        ranked = blend_and_rank(vectors, DEFAULT_BLEND_PROFILES["feed"])
        ranked = [(sv, s * (self.cfg.personalization.seen_penalty if sv.document_id in seen["viewed"] else 1.0)) for sv, s in ranked]
        ranked.sort(key=lambda x: -x[1])

        emb_by = {c["chunk_id"]: tenant.chunks[c["chunk_id"]].embedding for c in cands}
        diversified = mmr_diversify(ranked, emb_by, sc.mmr_lambda_feed, top_k * 3)
        sv_by = {sv.chunk_id: sv for sv, _ in diversified}
        grouped_all = group_chunks_to_documents([(sv.chunk_id, s) for sv, s in diversified], tenant.index.chunk_document, beta=self.cfg.index.doc_score_beta)
        doc_dom = {}
        for doc_id, _s, _c in grouped_all:
            d = tenant.documents.get(doc_id)
            doc_dom[doc_id] = max(d.topic_weights, key=d.topic_weights.get) if d and d.topic_weights else None
        keep = apply_doc_topic_quota([(g[0], g[1]) for g in grouped_all], doc_dom, sc.topic_quota_max_share, top_k)
        by_doc = {g[0]: g for g in grouped_all}
        grouped = [by_doc[d] for d, _ in keep]
        results = self._format_results(tenant, grouped, sv_by, None)

        # exploration slot(s): epsilon of the slots come from outside the user's top-3 topics
        n_explore = int(round(self.cfg.personalization.exploration_epsilon * top_k))
        if n_explore > 0 and len(results) >= top_k:
            top_topics = {t for t, _ in sorted(profile.topic_affinity.items(), key=lambda x: -x[1])[:3]}
            have = {r["document_id"] for r in results}
            pool = [d for d in tenant.documents.values() if eligible(d) and d.chunk_ids and d.id not in have
                    and not (top_topics & set(sorted(d.topic_weights, key=d.topic_weights.get, reverse=True)[:2]))]
            pool.sort(key=lambda d: -(self.quality(tenant, d.id) * 0.5 + freshness_score(max(0.0, now - d.created_at), half) * 0.5))
            # always taking pool[0] showed the single newest document to every user; choose among the best 15 with a
            # per-user, per-day seed (stable within a day, different across users)
            import random
            rnd = random.Random(f"{user_id}:{int(now // 86400)}")
            top_pool = pool[:15]
            rnd.shuffle(top_pool)
            for d in top_pool[:n_explore]:
                ch = tenant.chunks.get(d.chunk_ids[0])
                results[-1] = {  # replace the lowest-ranked slot
                    "document_id": d.id, "chunk_id": ch.id if ch else "", "score": 0.0, "title": d.title,
                    "evidence": ch.text if ch else d.text[:300], "evidence_sentence": "", "section": ch.section if ch else "",
                    "scores": {"quality": round(self.quality(tenant, d.id), 3)}, "topic_weights": d.topic_weights,
                    "topics": self._topic_labels(tenant, d.topic_weights), "metadata": self._public_metadata(d),
                    "created_at": d.created_at, "is_outlier": d.is_outlier, "reason": "Explore: outside your usual topics"}
                break
        for r in results:
            r.setdefault("reason", "Matches your interests")
        return {"results": results, "cold_start": False}

    # ============================================================ organisation
    def topic_groups(self, tenant_id: str) -> dict[str, list[str]]:
        tenant = self.get_tenant(tenant_id)
        docs = [d for d in tenant.documents.values() if d.duplicate_of is None]
        groups = topic_group_membership({d.id: d.topic_weights for d in docs}, {d.id: d.topic_coverage for d in docs}, self.cfg.clustering)
        return {k: sorted(v) for k, v in groups.items()}

    def topic_overview(self, tenant_id: str) -> list[dict]:
        """Themes -> topics -> sizes, for the browse UI."""
        tenant = self.get_tenant(tenant_id)
        model = tenant.topic_model
        groups = self.topic_groups(tenant_id)
        out = []
        for th in sorted(model.themes.values(), key=lambda t: -t.size):
            kids = [t for t in model.topics.values() if t.parent_id == th.id]
            doc_ids: set[str] = set()
            for k in kids:
                doc_ids |= set(groups.get(k.id, []))
            out.append({"theme_id": th.id, "label": th.label, "keywords": th.keywords, "n_documents": len(doc_ids),
                        "topics": [{"topic_id": k.id, "label": k.label, "keywords": k.keywords, "n_documents": len(groups.get(k.id, []))}
                                   for k in sorted(kids, key=lambda k: -len(groups.get(k.id, [])))]})
        if not out and model.topics:  # no theme level
            out = [{"theme_id": None, "label": "All topics", "keywords": [], "n_documents": len(tenant.documents),
                    "topics": [{"topic_id": k.id, "label": k.label, "keywords": k.keywords, "n_documents": len(groups.get(k.id, []))} for k in model.topics.values()]}]
        return out

    def topic_documents(self, tenant_id: str, topic_id: str, limit: int = 20) -> list[dict]:
        """Topic page (blend profile 'topic_page'): documents ranked by topic weight x confidence x quality/freshness."""
        tenant = self.get_tenant(tenant_id)
        model = tenant.topic_model
        is_theme = topic_id in model.themes
        now, half = now_epoch(), 90 * 86400
        scored = []
        for d in tenant.documents.values():
            if d.duplicate_of is not None:
                continue
            w = sum(w for t, w in d.topic_weights.items() if model.hierarchy_parent.get(t) == topic_id) if is_theme else d.topic_weights.get(topic_id, 0.0)
            if w <= 0.05:
                continue
            prof = DEFAULT_BLEND_PROFILES["topic_page"]
            s = prof["topic:k"] * w * max(d.topic_confidence, 0.3) + prof["freshness"] * freshness_score(max(0.0, now - d.created_at), half) + prof["quality"] * self.quality(tenant, d.id)
            scored.append((s, w, d))
        scored.sort(key=lambda x: -x[0])
        return [{"document_id": d.id, "title": d.title, "weight": round(w, 3), "score": round(s, 4), "topics": self._topic_labels(tenant, d.topic_weights),
                 "metadata": self._public_metadata(d), "created_at": d.created_at, "preview": d.text[:240]} for s, w, d in scored[:limit]]

    def related_documents(self, tenant_id: str, document_id: str, top_k: int = 8) -> list[dict]:
        """rel(D,D') = mu*cos + (1-mu)*(1 - JS) over the top cosine candidates (tab 6); near-duplicates (cos >= 0.95) excluded."""
        tenant = self.get_tenant(tenant_id)
        target = tenant.documents.get(document_id)
        if target is None or target.embedding is None:
            return []
        ids, mat = self._doc_matrix(tenant)
        if mat is None:
            return []
        cos = mat @ target.embedding
        cfg = self.cfg.clustering
        results = []
        for i in np.argsort(-cos)[: top_k * 6]:
            did = ids[i]
            if did == document_id or cos[i] >= cfg.near_duplicate_cosine:
                continue
            d = tenant.documents[did]
            rel = cfg.related_mu * float(cos[i]) + (1 - cfg.related_mu) * (1 - jensen_shannon_distance(target.topic_weights, d.topic_weights))
            results.append({"document_id": did, "title": d.title, "relevance": round(rel, 4), "cosine": round(float(cos[i]), 4),
                            "topics": self._topic_labels(tenant, d.topic_weights, 2), "metadata": self._public_metadata(d)})
        results.sort(key=lambda r: -r["relevance"])
        return results[:top_k]

    def document_detail(self, tenant_id: str, doc_id: str) -> dict | None:
        tenant = self.get_tenant(tenant_id)
        doc = tenant.documents.get(doc_id)
        if doc is None:
            return None
        full = self.store.document_full(tenant_id, doc_id) if self.store is not None else None
        text = full["text"] if full else doc.text
        chunks = [tenant.chunks[c] for c in doc.chunk_ids if c in tenant.chunks]
        return {
            "document_id": doc.id, "title": doc.title, "text": text, "created_at": doc.created_at, "author_user_id": doc.author_user_id,
            "metadata": self._public_metadata(doc), "duplicate_of": doc.duplicate_of, "is_outlier": doc.is_outlier,
            "topic_confidence": round(doc.topic_confidence, 3), "n_tokens": doc.n_tokens, "n_sentences": doc.n_sentences,
            "topics": self._topic_labels(tenant, doc.topic_weights, 5),
            "n_effective_topics": round(effective_num_topics(doc.topic_weights), 2),
            "chunks": [{"chunk_id": c.id, "section": c.section, "token_count": c.token_count, "preview": c.text[:160],
                        "topics": self._topic_labels(tenant, c.topic_weights, 2)} for c in chunks],
            "engagement": tenant.engagement.get(doc_id, {}), "quality": round(self.quality(tenant, doc_id), 3),
        }

    def user_overview(self, tenant_id: str, user_id: str) -> dict:
        tenant = self.get_tenant(tenant_id)
        p = tenant.users.profiles.get(user_id)
        seen = tenant.seen(user_id)
        aff = sorted(p.topic_affinity.items(), key=lambda x: -x[1])[:6] if p else []
        return {"user_id": user_id, "n_interests": len(p.interests) if p else 0, "total_positive_mass": round(p.total_positive_mass, 2) if p else 0.0,
                "top_topics": [{"topic_id": t, "label": tenant.topic_model.label_of(t), "affinity": round(a, 2)} for t, a in aff],
                "viewed": len(seen["viewed"]), "saved": len(seen["saved"]), "hidden": len(seen["hidden"])}

    def tenant_stats(self, tenant_id: str) -> dict:
        tenant = self.get_tenant(tenant_id)
        docs = list(tenant.documents.values())
        active = [d for d in docs if d.duplicate_of is None]
        out = {
            "documents": len(active), "duplicates_linked": len(docs) - len(active), "chunks": len(tenant.chunks),
            "sentences": sum(d.n_sentences for d in active), "tokens": sum(d.n_tokens for d in active),
            "topics": len(tenant.topic_model.topics), "themes": len(tenant.topic_model.themes),
            "topic_version": tenant.topic_model.version, "outlier_documents": sum(1 for d in active if d.is_outlier),
            "users_with_profiles": len(tenant.users.profiles), "events": sum(sum(v.values()) for v in tenant.engagement.values()),
            "dense_backend": self.cfg.index.dense_backend, "embedding_model": self.cfg.embedding.model_name,
            "reranker": self.cfg.index.reranker_model if self.cfg.index.use_reranker else None,
        }
        if self.store is not None:
            out["search"] = self.store.search_stats(tenant_id)
            out["storage"] = self.store.storage_report(tenant_id)
        return out
