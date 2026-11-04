"""Tab 8: data flow glue. One `TenantState` per tenant (own index, topic
model, user store, dedup index -- nothing shared across tenants). The
`System` class is the single entry point the API layer talks to.

Writes here are synchronous for simplicity (no real queue/worker split);
the spec's async/nearline distinction (tab 8) is approximated by exposing
`ingest_document` as the one call that does chunk+embed+topic+index in one
pass, so a caller *could* put it behind a queue without changing the
pipeline itself.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np

from .chunking import process_document
from .clustering import (
    jensen_shannon_distance,
    related_documents,
    topic_cooccurrence_npmi,
    topic_graph_edge_weight,
    topic_group_membership,
)
from .config import DEFAULT_BLEND_PROFILES, SystemConfig
from .dedup import DedupIndex
from .embeddings import Embedder
from .index import TenantIndex, group_chunks_to_documents, reciprocal_rank_fusion
from .models import Chunk, Document, Sentence
from .personalization import TenantUserStore, now_epoch
from .scoring import (
    ScoreVector,
    apply_topic_quota,
    blend_and_rank,
    build_score_vectors,
    freshness_score,
    mmr_diversify,
)
from .topics import TopicModel, effective_num_topics, rollup_embedding, rollup_weighted_average, topic_coverage


@dataclass
class TenantState:
    tenant_id: str
    cfg: SystemConfig
    dedup_index: DedupIndex = field(default_factory=DedupIndex)
    topic_model: TopicModel = None
    index: TenantIndex = None
    users: TenantUserStore = None
    documents: dict[str, Document] = field(default_factory=dict)
    chunks: dict[str, Chunk] = field(default_factory=dict)
    sentences: dict[str, Sentence] = field(default_factory=dict)

    def __post_init__(self):
        self.topic_model = self.topic_model or TopicModel(tenant_id=self.tenant_id, cfg=self.cfg.topic)
        self.index = self.index or TenantIndex(self.tenant_id, self.cfg.embedding.dimension, self.cfg.index)
        self.users = self.users or TenantUserStore(tenant_id=self.tenant_id)


class System:
    """Multi-tenant entry point. One embedder is shared across tenants
    (it has no tenant-specific state), everything else is per-tenant."""

    def __init__(self, cfg: SystemConfig | None = None, embedder: Embedder | None = None):
        self.cfg = cfg or SystemConfig()
        self.embedder = embedder or Embedder(self.cfg.embedding)
        self.tenants: dict[str, TenantState] = {}

    def get_tenant(self, tenant_id: str) -> TenantState:
        if tenant_id not in self.tenants:
            self.tenants[tenant_id] = TenantState(tenant_id=tenant_id, cfg=self.cfg)
        return self.tenants[tenant_id]

    # ---- ingestion (write path, tab 8) --------------------------------

    def ingest_document(
        self, tenant_id: str, text: str, doc_id: str | None = None, metadata: dict | None = None
    ) -> Document:
        tenant = self.get_tenant(tenant_id)
        doc_id = doc_id or f"{tenant_id}-doc-{uuid.uuid4().hex[:12]}"

        result = process_document(
            doc_id=doc_id,
            tenant_id=tenant_id,
            raw_text=text,
            embed_fn=self.embedder.embed_passages,
            cfg=self.cfg.chunking,
            dedup_index=tenant.dedup_index,
            metadata=metadata,
        )
        tenant.documents[doc_id] = result.document
        if result.document.duplicate_of is not None:
            return result.document  # not re-embedded/re-indexed, per tab 8

        if not result.chunks:
            return result.document

        chunk_embeddings = self.embedder.embed_passages([c.text for c in result.chunks])
        for chunk, emb in zip(result.chunks, chunk_embeddings):
            chunk.embedding = emb

        for sentence in result.sentences:
            tenant.sentences[sentence.id] = sentence
        for chunk in result.chunks:
            tenant.chunks[chunk.id] = chunk

        self._assign_topics_to_new_units(tenant, result.sentences, result.chunks, result.document)

        for chunk in result.chunks:
            tenant.index.add_chunk(
                chunk_id=chunk.id,
                document_id=doc_id,
                text=chunk.text,
                embedding=chunk.embedding,
                topic_weights=chunk.topic_weights,
                metadata=metadata or {},
            )

        if tenant.index.needs_compaction:
            pass  # compaction would run as a background job (tab 8); no-op here

        return result.document

    def _assign_topics_to_new_units(self, tenant: TenantState, sentences, chunks, document) -> None:
        model = tenant.topic_model
        for sentence in sentences:
            if sentence.embedding is not None:
                weights, kappa = model.soft_weights(sentence.embedding)
                sentence.topic_weights = weights
                sentence.topic_confidence = kappa

        sent_by_id = {s.id: s for s in sentences}
        for chunk in chunks:
            child_weights = [sent_by_id[sid].topic_weights for sid in chunk.sentence_ids if sid in sent_by_id]
            child_lengths = [sent_by_id[sid].token_count for sid in chunk.sentence_ids if sid in sent_by_id]
            chunk.topic_weights = rollup_weighted_average(child_weights, child_lengths) if child_weights else {}
            confidences = [sent_by_id[sid].topic_confidence for sid in chunk.sentence_ids if sid in sent_by_id]
            chunk.topic_confidence = float(np.mean(confidences)) if confidences else 0.0

        chunk_weights = [c.topic_weights for c in chunks]
        chunk_lengths = [c.token_count for c in chunks]
        document.topic_weights = rollup_weighted_average(chunk_weights, chunk_lengths) if chunk_weights else {}
        document.topic_coverage = topic_coverage(chunk_weights, self.cfg.topic.coverage_threshold)
        document.embedding = rollup_embedding([c.embedding for c in chunks], chunk_lengths)

    # ---- topic refit (offline batch, tab 8) ---------------------------

    def refit_topics(self, tenant_id: str) -> dict:
        tenant = self.get_tenant(tenant_id)
        sentences = list(tenant.sentences.values())
        if not sentences:
            return {"topics": 0}
        embeddings = np.array([s.embedding for s in sentences if s.embedding is not None])
        texts = [s.text for s in sentences if s.embedding is not None]
        clusters = tenant.topic_model.fit(texts, embeddings)
        self.refresh_rollups(tenant_id)
        return {"topics": len(tenant.topic_model.topics), "clusters": len(clusters)}

    def refresh_rollups(self, tenant_id: str) -> None:
        tenant = self.get_tenant(tenant_id)
        model = tenant.topic_model
        for sentence in tenant.sentences.values():
            if sentence.embedding is not None:
                weights, kappa = model.soft_weights(sentence.embedding)
                sentence.topic_weights = weights
                sentence.topic_confidence = kappa

        chunks_by_doc: dict[str, list[Chunk]] = {}
        for chunk in tenant.chunks.values():
            child_weights = [
                tenant.sentences[sid].topic_weights for sid in chunk.sentence_ids if sid in tenant.sentences
            ]
            child_lengths = [
                tenant.sentences[sid].token_count for sid in chunk.sentence_ids if sid in tenant.sentences
            ]
            chunk.topic_weights = rollup_weighted_average(child_weights, child_lengths) if child_weights else {}
            confidences = [
                tenant.sentences[sid].topic_confidence for sid in chunk.sentence_ids if sid in tenant.sentences
            ]
            chunk.topic_confidence = float(np.mean(confidences)) if confidences else 0.0
            tenant.index.chunk_topics[chunk.id] = chunk.topic_weights
            chunks_by_doc.setdefault(chunk.document_id, []).append(chunk)

        for doc_id, chunks in chunks_by_doc.items():
            doc = tenant.documents.get(doc_id)
            if doc is None:
                continue
            chunk_weights = [c.topic_weights for c in chunks]
            chunk_lengths = [c.token_count for c in chunks]
            doc.topic_weights = rollup_weighted_average(chunk_weights, chunk_lengths) if chunk_weights else {}
            doc.topic_coverage = topic_coverage(chunk_weights, self.cfg.topic.coverage_threshold)

    # ---- query path (tab 4) -------------------------------------------

    def search(
        self,
        tenant_id: str,
        query_text: str,
        user_id: str | None = None,
        profile_name: str = "search",
        top_k: int | None = None,
        topic_filter: set[str] | None = None,
        metadata_filter: dict | None = None,
    ) -> list[dict]:
        tenant = self.get_tenant(tenant_id)
        top_k = top_k or self.cfg.index.final_top_k
        query_embedding = self.embedder.embed_queries([query_text])[0]
        query_weights, _kappa = tenant.topic_model.soft_weights(query_embedding)

        hits = tenant.index.search(query_text, query_embedding, topic_filter, metadata_filter)
        fused = reciprocal_rank_fusion([hits["dense"], hits["lexical"]], k=self.cfg.index.rrf_k)
        fused = fused[: self.cfg.index.rerank_top_k]

        dense_scores = dict(hits["dense"])
        candidates = []
        for chunk_id, _rrf_score in fused:
            chunk = tenant.chunks.get(chunk_id)
            if chunk is None:
                continue
            semantic = dense_scores.get(chunk_id, float(np.dot(query_embedding, chunk.embedding)))
            lexical = tenant.index.lexical.score(
                [t.lower() for t in query_text.split()], chunk_id
            )
            entry = {
                "chunk_id": chunk_id,
                "document_id": chunk.document_id,
                "semantic": semantic,
                "lexical": lexical,
                "topic_weights": chunk.topic_weights,
                "topic_confidence": chunk.topic_confidence,
            }
            if user_id:
                profile = tenant.users.get_or_create(user_id)
                entry["user"] = profile.score(chunk.embedding, chunk.topic_weights, self.cfg.personalization)
            candidates.append(entry)

        vectors = build_score_vectors(candidates, query_weights, self.cfg.scoring)
        blend_profile = DEFAULT_BLEND_PROFILES.get(profile_name, DEFAULT_BLEND_PROFILES["search"])
        ranked = blend_and_rank(vectors, blend_profile)

        embeddings_by_chunk = {c["chunk_id"]: tenant.chunks[c["chunk_id"]].embedding for c in candidates}
        lam = self.cfg.scoring.mmr_lambda_search if profile_name != "feed" else self.cfg.scoring.mmr_lambda_feed
        diversified = mmr_diversify(ranked, embeddings_by_chunk, lam, top_k)

        grouped = group_chunks_to_documents(
            [(sv.chunk_id, score) for sv, score in diversified],
            tenant.index.chunk_document,
            beta=self.cfg.index.doc_score_beta,
        )

        results = []
        for doc_id, score, best_chunk_id in grouped:
            chunk = tenant.chunks.get(best_chunk_id)
            doc = tenant.documents.get(doc_id)
            results.append(
                {
                    "document_id": doc_id,
                    "chunk_id": best_chunk_id,
                    "score": score,
                    "evidence": chunk.text if chunk else "",
                    "topic_weights": chunk.topic_weights if chunk else {},
                    "metadata": doc.metadata if doc else {},
                }
            )
        return results

    def feed(self, tenant_id: str, user_id: str, top_k: int = 10) -> dict:
        """Tab 5's "Recommendations / feed" row: no query text at all --
        each of the user's own interest vectors is itself a query to the
        dense index (fused with RRF across interests), rather than a query
        embedding. This is also where tab 5's point about personalisation
        applies: the feed for user A can and does surface documents
        authored by any other user in the SAME tenant (that's the whole
        point of a feed), but the dense index, topic model and user store
        it draws from are all tenant-scoped, so it can never cross into a
        different tenant.

        A user with no interests yet falls back to the tenant's most
        recently ingested documents -- a stand-in for the spec's
        popularity fallback (tab 5 "Cold start"), since this demo doesn't
        track a per-document engagement counter to rank by.
        """
        tenant = self.get_tenant(tenant_id)
        profile = tenant.users.get_or_create(user_id)

        if not profile.interests:
            docs = [d for d in tenant.documents.values() if d.duplicate_of is None]
            docs.sort(key=lambda d: d.metadata.get("created_at", 0), reverse=True)
            results = []
            for d in docs[:top_k]:
                chunk = tenant.chunks.get(d.chunk_ids[0]) if d.chunk_ids else None
                results.append(
                    {
                        "document_id": d.id,
                        "chunk_id": chunk.id if chunk else "",
                        "score": 0.0,
                        "evidence": chunk.text if chunk else d.text[:200],
                        "topic_weights": d.topic_weights,
                        "metadata": d.metadata,
                    }
                )
            return {"results": results, "cold_start": True}

        total_mass = sum(i.mass for i in profile.interests) or 1.0
        ranked_lists, weights = [], []
        for interest in profile.interests:
            ranked_lists.append(tenant.index.dense.search(interest.vector, self.cfg.index.dense_top_k))
            weights.append(interest.mass / total_mass)
        fused = reciprocal_rank_fusion(ranked_lists, k=self.cfg.index.rrf_k, weights=weights)
        fused = fused[: self.cfg.index.rerank_top_k]

        now = now_epoch()
        candidates = []
        for chunk_id, _score in fused:
            chunk = tenant.chunks.get(chunk_id)
            if chunk is None:
                continue
            doc = tenant.documents.get(chunk.document_id)
            age_seconds = max(0.0, now - doc.metadata.get("created_at", now)) if doc else 0.0
            candidates.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": chunk.document_id,
                    "user": profile.score(chunk.embedding, chunk.topic_weights, self.cfg.personalization),
                    "freshness": freshness_score(age_seconds, 30 * 86400),
                    "quality": 0.5,  # no per-document engagement counter tracked in this demo
                    "topic_weights": chunk.topic_weights,
                    "topic_confidence": chunk.topic_confidence,
                }
            )

        # No single query exists for a feed; the user's own topic affinity
        # (normalised) stands in as the "query" distribution so topic_match
        # still rewards items matching what this user actually cares about.
        total_affinity = sum(profile.topic_affinity.values()) or 1.0
        pseudo_query_weights = {k: v / total_affinity for k, v in profile.topic_affinity.items()}

        vectors = build_score_vectors(candidates, pseudo_query_weights, self.cfg.scoring)
        ranked = blend_and_rank(vectors, DEFAULT_BLEND_PROFILES["feed"])

        embeddings_by_chunk = {c["chunk_id"]: tenant.chunks[c["chunk_id"]].embedding for c in candidates}
        diversified = mmr_diversify(ranked, embeddings_by_chunk, self.cfg.scoring.mmr_lambda_feed, top_k)

        grouped = group_chunks_to_documents(
            [(sv.chunk_id, score) for sv, score in diversified],
            tenant.index.chunk_document,
            beta=self.cfg.index.doc_score_beta,
        )

        results = []
        for doc_id, score, best_chunk_id in grouped:
            chunk = tenant.chunks.get(best_chunk_id)
            doc = tenant.documents.get(doc_id)
            results.append(
                {
                    "document_id": doc_id,
                    "chunk_id": best_chunk_id,
                    "score": score,
                    "evidence": chunk.text if chunk else "",
                    "topic_weights": chunk.topic_weights if chunk else {},
                    "metadata": doc.metadata if doc else {},
                }
            )
        return {"results": results, "cold_start": False}

    # ---- personalization events ---------------------------------------

    def record_event(
        self, tenant_id: str, user_id: str, event_type: str, document_id: str, now: float | None = None
    ) -> None:
        tenant = self.get_tenant(tenant_id)
        doc = tenant.documents.get(document_id)
        if doc is None or doc.embedding is None:
            return
        profile = tenant.users.get_or_create(user_id)
        profile.apply_event(event_type, doc.embedding, doc.topic_weights, now or now_epoch(), self.cfg.personalization)

    def delete_user(self, tenant_id: str, user_id: str) -> None:
        self.get_tenant(tenant_id).users.delete_user(user_id)

    # ---- organisation (tab 6) ------------------------------------------

    def topic_groups(self, tenant_id: str) -> dict[str, list[str]]:
        tenant = self.get_tenant(tenant_id)
        weights = {d.id: d.topic_weights for d in tenant.documents.values() if d.duplicate_of is None}
        coverage = {d.id: d.topic_coverage for d in tenant.documents.values() if d.duplicate_of is None}
        groups = topic_group_membership(weights, coverage, self.cfg.clustering)
        return {k: sorted(v) for k, v in groups.items()}

    def related_documents(self, tenant_id: str, document_id: str, top_k: int = 10) -> list[dict]:
        tenant = self.get_tenant(tenant_id)
        target = tenant.documents.get(document_id)
        if target is None or target.embedding is None:
            return []
        candidates = [
            (d.id, d.embedding, d.topic_weights)
            for d in tenant.documents.values()
            if d.id != document_id and d.embedding is not None and d.duplicate_of is None
        ]
        results = related_documents(
            document_id, target.embedding, target.topic_weights, candidates, self.cfg.clustering, top_k
        )
        return [{"document_id": doc_id, "relevance": rel} for doc_id, rel in results]

    # ---- tenant-scoped user directory -----------------------------------

    def tenant_users(self, tenant_id: str) -> list[dict]:
        """Every user who has either authored a document or has an event
        history in this tenant, with enough summary stats for a dashboard
        user-switcher. Purely a read over this one tenant's own state."""
        tenant = self.get_tenant(tenant_id)
        authored_counts: dict[str, int] = {}
        display_names: dict[str, str] = {}
        for doc in tenant.documents.values():
            author = doc.metadata.get("author_user_id")
            if author:
                authored_counts[author] = authored_counts.get(author, 0) + 1
                if "author_display_name" in doc.metadata:
                    display_names[author] = doc.metadata["author_display_name"]

        user_ids = set(authored_counts) | set(tenant.users.profiles.keys())
        out = []
        for user_id in sorted(user_ids):
            profile = tenant.users.profiles.get(user_id)
            out.append(
                {
                    "user_id": user_id,
                    "display_name": display_names.get(user_id, user_id),
                    "authored_document_count": authored_counts.get(user_id, 0),
                    "interest_count": len(profile.interests) if profile else 0,
                    "topic_affinity_count": len(profile.topic_affinity) if profile else 0,
                    "total_positive_mass": profile.total_positive_mass if profile else 0.0,
                }
            )
        return out
