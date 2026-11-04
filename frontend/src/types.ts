// Mirrors api/schemas.py and the few raw-dict endpoints in api/main.py.

export interface HealthResponse {
  status: string;
  startup: {
    skipped?: boolean;
    source?: "cached" | "built";
    tenants?: Record<string, number>;
    seconds?: number;
  };
}

export interface TenantSummary {
  tenant_id: string;
  document_count: number;
  chunk_count: number;
  topic_count: number;
  user_count: number;
}

export interface TenantUserSummary {
  user_id: string;
  display_name: string;
  authored_document_count: number;
  interest_count: number;
  topic_affinity_count: number;
  total_positive_mass: number;
}

export interface DocumentMetadata {
  author_user_id?: string;
  author_display_name?: string;
  persona?: string;
  source?: string;
  category?: string;
  created_at?: number;
  [key: string]: unknown;
}

export interface DocumentSummary {
  document_id: string;
  tenant_id: string;
  token_count: number;
  chunk_count: number;
  is_duplicate: boolean;
  duplicate_of: string | null;
  topic_weights: Record<string, number>;
  metadata: DocumentMetadata;
  preview: string;
}

export interface SearchResultItem {
  document_id: string;
  chunk_id: string;
  score: number;
  evidence: string;
  topic_weights: Record<string, number>;
  metadata: DocumentMetadata;
}

export interface SearchResponse {
  tenant_id: string;
  query: string;
  results: SearchResultItem[];
}

export interface FeedResponse {
  tenant_id: string;
  user_id: string;
  cold_start: boolean;
  results: SearchResultItem[];
}

export interface IngestResponse {
  document_id: string;
  tenant_id: string;
  is_duplicate: boolean;
  duplicate_of: string | null;
  chunk_count: number;
  token_count: number;
}

export interface RefitResponse {
  tenant_id: string;
  topics: number;
  clusters: number;
}

export interface Topic {
  topic_id: string;
  label: string;
  keywords: string[];
  size: number;
}

export interface TopicGroupsResponse {
  tenant_id: string;
  groups: Record<string, string[]>;
}

export interface UserProfile {
  user_id: string;
  tenant_id: string;
  interests: { mass: number; last_update: number }[];
  topic_affinity: Record<string, number>;
  followed_topics: string[];
  total_positive_mass: number;
}

export const EVENT_TYPES = [
  "save",
  "like",
  "click",
  "long_dwell",
  "hide",
  "not_interested",
] as const;
export type EventType = (typeof EVENT_TYPES)[number];

export const SEARCH_PROFILES = ["search", "personal_search", "feed", "topic_page"] as const;
export type SearchProfile = (typeof SEARCH_PROFILES)[number];
