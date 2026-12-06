"""Tunable parameters, matching the names and starting values in the design spec.

Every parameter here is named exactly as in the spec's "Parameters and
starting values" tables so the two stay easy to cross-reference.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChunkingConfig:
    """Tab 1."""

    b_max: int = 180  # max chunk tokens (regex tokens ~ 1.3 wordpieces each -> stays under the
                      # encoder's 256-wordpiece window; 256 silently truncated chunk tails)
    b_min: int = 48  # min chunk tokens
    target_fraction: float = 0.65  # prefer a paragraph-boundary cut once a chunk reaches this share of b_max
    contextual_header: bool = True  # prepend "Title — Section" to the text that is embedded/indexed
    min_tokens: int = 5  # shorter input is rejected (nothing to embed)
    max_chars: int = 400_000  # longer input is truncated with a warning
    lam: float = 1.0  # lambda: semantic dip sensitivity
    overlap_sentences: int = 1
    minhash_threshold: float = 0.9
    minhash_num_hashes: int = 128
    shingle_size: int = 5  # word 5-grams
    short_text_max_tokens: int = 128  # below this, doc == single chunk


@dataclass
class EmbeddingConfig:
    """Tab 2."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384
    # Prefixes are looked up per model in embeddings.MODEL_REGISTRY. (The original code
    # applied E5-style "query: "/"passage: " prefixes to MiniLM, which was never trained
    # with them -- see docs/05_core_ai_findings.md, issue #1.)
    query_prefix: str | None = None
    passage_prefix: str | None = None
    batch_size: int = 64
    query_cache_size: int = 2048
    quantize_int8_above: int = 1_000_000  # vectors; tab 2 int8 default above ~1M


@dataclass
class TopicConfig:
    """Tab 3."""

    umap_n_neighbors: int = 15
    umap_n_components: int = 5
    min_cluster_size: int = 15
    top_m_topics: int = 5  # keep best m centroid similarities before softmax
    tau: float = 0.05  # softmax temperature (0.1 gave near-flat weights; see docs/05)
    theta: float = 0.08  # weight floor before renormalising
    outlier_percentile: float = 3.0  # kappa floor = this percentile of in-domain kappas at fit time
    coverage_threshold: float = 0.25  # chunk weight to count toward doc coverage
    stable_id_match_threshold: float = 0.8
    hierarchy_levels: int = 2


@dataclass
class IndexConfig:
    """Tab 4."""

    hnsw_m: int = 16
    hnsw_ef_construction: int = 150
    hnsw_ef_search: int = 128
    dense_top_k: int = 200
    lexical_top_k: int = 200
    rrf_k: int = 60
    rerank_top_k: int = 100
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    final_top_k: int = 10
    doc_score_beta: float = 0.1  # second-best-chunk bonus weight
    dense_backend: str = "hnsw"  # hnsw | brute | pgvector
    rrf_dense_weight: float = 1.0
    rrf_lexical_weight: float = 1.0
    use_reranker: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_top_n: int = 30  # cross-encoder scores only the best N fused candidates (15/25/40 differ by <0.01 in quality, cost is linear)
    normalization: str = "abs"  # abs | minmax | spec  (see scoring.build_score_vectors)


@dataclass
class PersonalizationConfig:
    """Tab 5."""

    max_interests: int = 6  # K
    interest_half_life_days: float = 30.0
    session_half_life_minutes: float = 30.0
    new_interest_threshold: float = 0.5  # delta
    cold_start_n0: float = 5.0
    seen_penalty: float = 0.5  # multiplier for documents the user already viewed/clicked
    alpha_interest: float = 0.5
    beta_affinity: float = 0.35
    gamma_session: float = 0.15
    exploration_epsilon: float = 0.1


@dataclass
class ClusteringConfig:
    """Tab 6."""

    theta_w: float = 0.2  # weight threshold for topic-group membership
    theta_c: float = 0.3  # coverage threshold for topic-group membership
    multi_topic_neff_threshold: float = 1.8
    npmi_doc_weight_threshold: float = 0.15
    leiden_eta: float = 0.6  # co-occurrence vs centroid-similarity blend
    related_mu: float = 0.7
    near_duplicate_cosine: float = 0.95


@dataclass
class ScoringConfig:
    """Tab 7."""

    mmr_lambda_search: float = 0.3
    mmr_lambda_feed: float = 0.5
    topic_quota_max_share: float = 0.4
    quality_prior_pseudo_count: float = 20.0
    freshness_half_life_days_search: float = 180.0
    freshness_half_life_days_feed: float = 30.0
    near_dup_cosine: float = 0.95  # semantic near-duplicate *warning* threshold at ingest


DEFAULT_BLEND_PROFILES: dict[str, dict[str, float]] = {
    "search": {"semantic": 0.55, "lexical": 0.25, "topic_match": 0.10, "user": 0.10},
    "personal_search": {"semantic": 0.45, "lexical": 0.20, "topic_match": 0.10, "user": 0.25},
    # with the cross-encoder available the "rerank" dimension replaces most of "semantic"
    # weights tuned offline on held-out queries (scripts/tune_blend.py, docs/05): topic overlap and semantic similarity
    # carry more than the keyword/cross-encoder signals, which over-reward lexical coincidences
    "search_rerank": {"semantic": 0.35, "rerank": 0.25, "lexical": 0.05, "topic_match": 0.25, "freshness": 0.05, "user": 0.05},
    "personal_search_rerank": {"semantic": 0.30, "rerank": 0.20, "lexical": 0.05, "topic_match": 0.15, "freshness": 0.05, "user": 0.25},
    "feed": {"topic_match": 0.10, "user": 0.50, "freshness": 0.20, "quality": 0.20},
    "topic_page": {"user": 0.10, "freshness": 0.15, "quality": 0.15, "topic:k": 0.60},
}


@dataclass
class ConfidenceConfig:
    # calibrated by scripts/calibrate_confidence.py: 104 in-domain vs 22 off-domain probes (docs/05)
    min_top_cosine: float = 0.39
    min_top_rerank: float = 0.0
    strong_cosine: float = 0.50


@dataclass
class SystemConfig:
    chunking: ChunkingConfig = None
    embedding: EmbeddingConfig = None
    topic: TopicConfig = None
    index: IndexConfig = None
    personalization: PersonalizationConfig = None
    clustering: ClusteringConfig = None
    scoring: ScoringConfig = None
    confidence: ConfidenceConfig = None

    def __post_init__(self):
        self.chunking = self.chunking or ChunkingConfig()
        self.embedding = self.embedding or EmbeddingConfig()
        self.topic = self.topic or TopicConfig()
        self.index = self.index or IndexConfig()
        self.personalization = self.personalization or PersonalizationConfig()
        self.clustering = self.clustering or ClusteringConfig()
        self.scoring = self.scoring or ScoringConfig()
        self.confidence = self.confidence or ConfidenceConfig()
