"""Tunable parameters, matching the names and starting values in the design spec.

Every parameter here is named exactly as in the spec's "Parameters and
starting values" tables so the two stay easy to cross-reference.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChunkingConfig:
    """Tab 1."""

    b_max: int = 256  # max chunk tokens
    b_min: int = 48  # min chunk tokens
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
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    quantize_int8_above: int = 1_000_000  # vectors; tab 2 int8 default above ~1M


@dataclass
class TopicConfig:
    """Tab 3."""

    umap_n_neighbors: int = 15
    umap_n_components: int = 5
    min_cluster_size: int = 15
    top_m_topics: int = 5  # keep best m centroid similarities before softmax
    tau: float = 0.1  # softmax temperature
    theta: float = 0.08  # weight floor before renormalising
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


@dataclass
class PersonalizationConfig:
    """Tab 5."""

    max_interests: int = 6  # K
    interest_half_life_days: float = 30.0
    session_half_life_minutes: float = 30.0
    new_interest_threshold: float = 0.5  # delta
    cold_start_n0: float = 5.0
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


DEFAULT_BLEND_PROFILES: dict[str, dict[str, float]] = {
    "search": {"semantic": 0.55, "lexical": 0.25, "topic_match": 0.10, "user": 0.10},
    "personal_search": {"semantic": 0.45, "lexical": 0.20, "topic_match": 0.10, "user": 0.25},
    "feed": {"topic_match": 0.10, "user": 0.50, "freshness": 0.20, "quality": 0.20},
    "topic_page": {"user": 0.10, "freshness": 0.15, "quality": 0.15, "topic:k": 0.60},
}


@dataclass
class SystemConfig:
    chunking: ChunkingConfig = None
    embedding: EmbeddingConfig = None
    topic: TopicConfig = None
    index: IndexConfig = None
    personalization: PersonalizationConfig = None
    clustering: ClusteringConfig = None
    scoring: ScoringConfig = None

    def __post_init__(self):
        self.chunking = self.chunking or ChunkingConfig()
        self.embedding = self.embedding or EmbeddingConfig()
        self.topic = self.topic or TopicConfig()
        self.index = self.index or IndexConfig()
        self.personalization = self.personalization or PersonalizationConfig()
        self.clustering = self.clustering or ClusteringConfig()
        self.scoring = self.scoring or ScoringConfig()
