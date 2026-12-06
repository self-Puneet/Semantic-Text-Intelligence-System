"""Shared data model: the document -> chunk -> sentence unit hierarchy.

Every unit carries a tenant_id because topics, indexes and user profiles
are never shared across tenants (design spec, tab 8).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Sentence:
    id: str
    tenant_id: str
    document_id: str
    chunk_id: Optional[str]
    text: str
    order: int  # position within the document
    token_count: int = 0
    embedding: Optional[np.ndarray] = None  # unit-normalised, shape (d,)
    topic_weights: dict[str, float] = field(default_factory=dict)  # topic_id -> weight
    topic_confidence: float = 0.0  # kappa


@dataclass
class Chunk:
    id: str
    tenant_id: str
    document_id: str
    text: str
    order: int
    sentence_ids: list[str] = field(default_factory=list)
    token_count: int = 0
    section: str = ""  # heading path this chunk lives under ("" = document preamble)
    embed_text: str = ""  # what the encoder actually saw (contextual header + text)
    text_hash: str = ""
    embedding: Optional[np.ndarray] = None
    sparse_terms: dict[str, float] = field(default_factory=dict)  # BM25-ready term freqs
    topic_weights: dict[str, float] = field(default_factory=dict)
    topic_confidence: float = 0.0


@dataclass
class Document:
    id: str
    tenant_id: str
    text: str
    raw_text: str
    title: str = ""
    content_hash: str = ""
    minhash: Optional[np.ndarray] = None  # 128 x uint32 MinHash signature (near-duplicate detection)
    duplicate_score: float = 0.0
    language: str = "en"
    created_at: float = 0.0  # epoch seconds: publication/content time (drives freshness)
    author_user_id: str | None = None
    external_id: str | None = None
    topic_confidence: float = 0.0
    is_outlier: bool = False
    n_sentences: int = 0
    n_tokens: int = 0
    status: str = "active"
    duplicate_of: Optional[str] = None  # set if near-duplicate of another doc
    chunk_ids: list[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None
    topic_weights: dict[str, float] = field(default_factory=dict)
    topic_coverage: dict[str, float] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)  # source, category, timestamp, etc.


@dataclass
class ChunkingResult:
    document: Document
    sentences: list[Sentence]
    chunks: list[Chunk]
    warnings: list[str] = field(default_factory=list)


class IngestError(ValueError):
    """Input rejected before any compute is spent. `code` is machine-readable
    (empty | too_short | unsupported_language | invalid), the API maps it to HTTP 422."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
