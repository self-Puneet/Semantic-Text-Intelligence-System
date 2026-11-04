import type {
  DocumentSummary,
  EventType,
  FeedResponse,
  HealthResponse,
  IngestResponse,
  RefitResponse,
  SearchProfile,
  SearchResponse,
  TenantSummary,
  TenantUserSummary,
  Topic,
  TopicGroupsResponse,
  UserProfile,
} from "./types";

// Relative URLs throughout: in dev, vite.config.ts proxies these paths to
// the backend on :8000; in production the built app is served by FastAPI
// itself from the same origin, so no base URL is ever needed.
class ApiError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text();
    throw new ApiError(`${res.status} ${res.statusText}: ${body}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  listTenants: () => request<TenantSummary[]>("/tenants"),

  listUsers: (tenantId: string) =>
    request<TenantUserSummary[]>(`/tenants/${encodeURIComponent(tenantId)}/users`),

  listDocuments: (tenantId: string, opts?: { authorUserId?: string; limit?: number }) => {
    const params = new URLSearchParams({ limit: String(opts?.limit ?? 100) });
    if (opts?.authorUserId) params.set("author_user_id", opts.authorUserId);
    return request<DocumentSummary[]>(
      `/tenants/${encodeURIComponent(tenantId)}/documents?${params.toString()}`,
    );
  },

  getFeed: (tenantId: string, userId: string, topK = 10) =>
    request<FeedResponse>(
      `/tenants/${encodeURIComponent(tenantId)}/feed?user_id=${encodeURIComponent(userId)}&top_k=${topK}`,
    ),

  search: (params: {
    tenantId: string;
    query: string;
    userId?: string | null;
    profile?: SearchProfile;
    topK?: number;
    topicFilter?: string[];
  }) =>
    request<SearchResponse>("/search", {
      method: "POST",
      body: JSON.stringify({
        tenant_id: params.tenantId,
        query: params.query,
        user_id: params.userId || null,
        profile: params.profile ?? "search",
        top_k: params.topK ?? 10,
        topic_filter: params.topicFilter?.length ? params.topicFilter : null,
      }),
    }),

  ingest: (tenantId: string, text: string, docId?: string, metadata?: Record<string, unknown>) =>
    request<IngestResponse>("/ingest", {
      method: "POST",
      body: JSON.stringify({ tenant_id: tenantId, text, doc_id: docId, metadata: metadata ?? {} }),
    }),

  refitTopics: (tenantId: string) =>
    request<RefitResponse>(`/tenants/${encodeURIComponent(tenantId)}/refit`, { method: "POST" }),

  recordEvent: (tenantId: string, userId: string, eventType: EventType, documentId: string) =>
    request<{ status: string }>("/events", {
      method: "POST",
      body: JSON.stringify({
        tenant_id: tenantId,
        user_id: userId,
        event_type: eventType,
        document_id: documentId,
      }),
    }),

  getProfile: (tenantId: string, userId: string) =>
    request<UserProfile>(
      `/tenants/${encodeURIComponent(tenantId)}/users/${encodeURIComponent(userId)}/profile`,
    ),

  deleteUser: (tenantId: string, userId: string) =>
    request<{ status: string }>(
      `/tenants/${encodeURIComponent(tenantId)}/users/${encodeURIComponent(userId)}`,
      { method: "DELETE" },
    ),

  listTopics: (tenantId: string) => request<Topic[]>(`/tenants/${encodeURIComponent(tenantId)}/topics`),

  topicGroups: (tenantId: string) =>
    request<TopicGroupsResponse>(`/tenants/${encodeURIComponent(tenantId)}/topic-groups`),
};

export { ApiError };
