"""Tab 7: named score vector, blend profiles, MMR diversification.

Every candidate gets several independent [0,1] scores; a blend profile
(tenant-configurable) turns the vector into one order (tab 7 math).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DEFAULT_BLEND_PROFILES, ScoringConfig


def min_max_normalize(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    vals = list(values.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def bayesian_smoothed_rate(likes: float, views: float, tenant_avg_rate: float, pseudo_count: float) -> float:
    """Shrinks a raw engagement rate toward the tenant average (tab 7 math)."""
    alpha0 = tenant_avg_rate * pseudo_count
    beta0 = (1 - tenant_avg_rate) * pseudo_count
    return (likes + alpha0) / (views + alpha0 + beta0)


@dataclass
class ScoreVector:
    chunk_id: str
    document_id: str
    scores: dict[str, float] = field(default_factory=dict)

    def blend(self, profile: dict[str, float]) -> float:
        return sum(profile.get(dim, 0.0) * self.scores.get(dim, 0.0) for dim in profile)


def topic_match(query_weights: dict[str, float], item_weights: dict[str, float]) -> float:
    return sum(query_weights.get(k, 0.0) * item_weights.get(k, 0.0) for k in query_weights)


def topic_cover(query_weights: dict[str, float], item_weights: dict[str, float], threshold: float = 0.2) -> float:
    return sum(w for k, w in query_weights.items() if item_weights.get(k, 0.0) >= threshold)


def freshness_score(age_seconds: float, half_life_seconds: float) -> float:
    if half_life_seconds <= 0:
        return 1.0
    return 2.0 ** (-age_seconds / half_life_seconds)


def build_score_vectors(
    candidates: list[dict],
    query_weights: dict[str, float],
    cfg: ScoringConfig,
    normalization: str = "abs",
) -> list[ScoreVector]:
    """`candidates` entries carry raw per-dimension numbers (already computed
    by the index/personalization/topic layers); this normalises them within
    the candidate set and assembles the named vector.

    normalization="abs"   (default): *absolute* where the signal already has a meaningful scale --
                            semantic = clip(cos, 0, 1), rerank = cross-encoder probability as-is, lexical = BM25 / max(BM25);
                            freshness / user / quality stay relative (min-max). A weak candidate set is therefore NOT
                            stretched to look strong (docs/05, issue #R1).
    normalization="minmax": every dimension min-max scaled within the candidate set (relative; the first version).
    normalization="spec"  : tab 7 literal -- semantic (cos+1)/2, lexical / max(BM25), rerank as-is.
    The three are compared in the evaluation (docs/05_core_ai_findings.md)."""
    raw_by_dim: dict[str, dict[str, float]] = {}
    for dim in ("semantic", "lexical", "rerank", "user", "freshness", "quality"):
        raw_by_dim[dim] = {c["chunk_id"]: c.get(dim, 0.0) for c in candidates if dim in c}

    normalized_by_dim: dict[str, dict[str, float]] = {}
    for dim, vals in raw_by_dim.items():
        if not vals:
            continue
        if normalization == "abs" and dim == "semantic":
            normalized_by_dim[dim] = {k: min(1.0, max(0.0, v)) for k, v in vals.items()}
        elif normalization == "abs" and dim == "rerank":
            normalized_by_dim[dim] = dict(vals)
        elif normalization == "abs" and dim == "lexical":
            mx = max(vals.values()) or 1.0
            normalized_by_dim[dim] = {k: v / mx for k, v in vals.items()}
        elif normalization == "spec" and dim == "semantic":
            normalized_by_dim[dim] = {k: (v + 1.0) / 2.0 for k, v in vals.items()}
        elif normalization == "spec" and dim == "lexical":
            mx = max(vals.values()) or 1.0
            normalized_by_dim[dim] = {k: v / mx for k, v in vals.items()}
        elif dim in ("rerank", "freshness", "quality") and normalization == "spec":
            normalized_by_dim[dim] = dict(vals)
        else:
            normalized_by_dim[dim] = min_max_normalize(vals)

    vectors = []
    for c in candidates:
        cid = c["chunk_id"]
        sv = ScoreVector(chunk_id=cid, document_id=c["document_id"])
        for dim, normalized in normalized_by_dim.items():
            if cid in normalized:
                sv.scores[dim] = normalized[cid]
        item_weights = c.get("topic_weights", {})
        sv.scores["topic_match"] = topic_match(query_weights, item_weights)
        for topic_id in query_weights:
            sv.scores[f"topic:{topic_id}"] = item_weights.get(topic_id, 0.0) * c.get("topic_confidence", 1.0)
        sv.scores["redundancy"] = 0.0
        vectors.append(sv)
    return vectors


def blend_and_rank(vectors: list[ScoreVector], profile: dict[str, float]) -> list[tuple[ScoreVector, float]]:
    scored = [(v, v.blend(profile)) for v in vectors]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def mmr_diversify(
    scored: list[tuple[ScoreVector, float]],
    embeddings: dict[str, np.ndarray],
    lam: float,
    top_k: int,
) -> list[tuple[ScoreVector, float]]:
    """Maximal Marginal Relevance re-ordering (tab 7 math)."""
    remaining = list(scored)
    selected: list[tuple[ScoreVector, float]] = []
    while remaining and len(selected) < top_k:
        best_idx, best_val = None, -float("inf")
        for i, (sv, final_score) in enumerate(remaining):
            emb = embeddings.get(sv.chunk_id)
            max_sim = 0.0
            if emb is not None and selected:
                max_sim = max(
                    float(np.dot(emb, embeddings[s.chunk_id]))
                    for s, _ in selected
                    if embeddings.get(s.chunk_id) is not None
                )
            val = (1 - lam) * final_score - lam * max_sim
            if val > best_val:
                best_idx, best_val = i, val
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
    return selected


def apply_topic_quota(
    ranked: list[tuple[ScoreVector, float]],
    item_topic: dict[str, str],  # chunk_id -> dominant topic_id
    max_share: float,
    top_n: int = 10,
) -> list[tuple[ScoreVector, float]]:
    """No single topic takes more than `max_share` of the first `top_n` slots,
    unless there just aren't enough alternatives (tab 7)."""
    result: list[tuple[ScoreVector, float]] = []
    topic_counts: dict[str, int] = {}
    deferred: list[tuple[ScoreVector, float]] = []
    cap = max(1, int(max_share * top_n))

    for sv, score in ranked:
        topic = item_topic.get(sv.chunk_id)
        if topic is None or topic_counts.get(topic, 0) < cap or len(result) >= top_n:
            result.append((sv, score))
            if topic:
                topic_counts[topic] = topic_counts.get(topic, 0) + 1
        else:
            deferred.append((sv, score))
        if len(result) >= top_n:
            break

    if len(result) < top_n:
        result.extend(deferred[: top_n - len(result)])
    return result


def apply_doc_topic_quota(
    ranked_docs: list[tuple[str, float]],
    doc_topic: dict[str, str | None],
    max_share: float,
    top_k: int,
) -> list[tuple[str, float]]:
    """Document-level quota (tab 7): no dominant topic takes more than ceil(max_share * top_k) of the
    top_k documents. The first version applied the cap to chunks with a cap of 0.4 * 3k, which never
    bound (measured max topic share 0.9 for three personas). Overflow documents are only used if there
    are not enough alternatives."""
    import math

    cap = max(1, math.ceil(max_share * top_k))
    counts: dict[str, int] = {}
    kept: list[tuple[str, float]] = []
    deferred: list[tuple[str, float]] = []
    for d, s in ranked_docs:
        t = doc_topic.get(d)
        if t is None or counts.get(t, 0) < cap:
            kept.append((d, s))
            if t is not None:
                counts[t] = counts.get(t, 0) + 1
        else:
            deferred.append((d, s))
        if len(kept) >= top_k:
            break
    if len(kept) < top_k:
        kept.extend(deferred[: top_k - len(kept)])
    return kept
