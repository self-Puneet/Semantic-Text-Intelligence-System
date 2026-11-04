"""Pydantic request/response models for the API.

Uses `Optional[X]` rather than `X | None`: pydantic evaluates annotations
at runtime to build validators, and PEP 604's `|` union syntax only works
there on Python 3.10+ (the rest of this codebase uses `from __future__
import annotations` + `X | None` freely since those are plain dataclasses,
never evaluated at runtime).
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    tenant_id: str
    text: str
    doc_id: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


class IngestResponse(BaseModel):
    document_id: str
    tenant_id: str
    is_duplicate: bool
    duplicate_of: Optional[str] = None
    chunk_count: int
    token_count: int


class SearchRequest(BaseModel):
    tenant_id: str
    query: str
    user_id: Optional[str] = None
    profile: str = "search"
    top_k: int = 10
    topic_filter: Optional[list[str]] = None


class SearchResultItem(BaseModel):
    document_id: str
    chunk_id: str
    score: float
    evidence: str
    topic_weights: dict[str, float]
    metadata: dict


class SearchResponse(BaseModel):
    tenant_id: str
    query: str
    results: list[SearchResultItem]


class EventRequest(BaseModel):
    tenant_id: str
    user_id: str
    event_type: str
    document_id: str


class RefitResponse(BaseModel):
    tenant_id: str
    topics: int
    clusters: int


class TopicGroupsResponse(BaseModel):
    tenant_id: str
    groups: dict[str, list[str]]


class RelatedDocumentsResponse(BaseModel):
    tenant_id: str
    document_id: str
    related: list[dict]


class TenantSummary(BaseModel):
    tenant_id: str
    document_count: int
    chunk_count: int
    topic_count: int
    user_count: int


class DocumentSummary(BaseModel):
    document_id: str
    tenant_id: str
    token_count: int
    chunk_count: int
    is_duplicate: bool
    duplicate_of: Optional[str]
    topic_weights: dict[str, float]
    metadata: dict
    preview: str


class TenantUserSummary(BaseModel):
    user_id: str
    display_name: str
    authored_document_count: int
    interest_count: int
    topic_affinity_count: int
    total_positive_mass: float


class FeedResultItem(BaseModel):
    document_id: str
    chunk_id: str
    score: float
    evidence: str
    topic_weights: dict[str, float]
    metadata: dict


class FeedResponse(BaseModel):
    tenant_id: str
    user_id: str
    cold_start: bool
    results: list[FeedResultItem]
