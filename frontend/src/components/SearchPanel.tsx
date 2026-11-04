import { useState } from "react";
import { api, ApiError } from "../api";
import { SEARCH_PROFILES, type SearchProfile, type SearchResultItem } from "../types";
import ResultCard from "./ResultCard";
import { Button, Card, Chip, EmptyState, Input, Select, Spinner } from "./ui";

export default function SearchPanel({
  tenant,
  user,
  onPickDocument,
}: {
  tenant: string;
  user: string | null;
  onPickDocument: (docId: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [profile, setProfile] = useState<SearchProfile>("search");
  const [userIdOverride, setUserIdOverride] = useState("");
  const [results, setResults] = useState<SearchResultItem[] | null>(null);
  const [topics, setTopics] = useState<{ id: string; label: string }[]>([]);
  const [activeTopics, setActiveTopics] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Topic chips come from the tenant's current topic set, loaded lazily the
  // first time this panel is used so the chips are available to filter on.
  async function ensureTopics() {
    if (topics.length) return;
    try {
      const list = await api.listTopics(tenant);
      setTopics(list.map((t) => ({ id: t.topic_id, label: t.label || t.topic_id })));
    } catch {
      /* topics are optional UI sugar; ignore failures */
    }
  }

  function toggleTopic(id: string) {
    setActiveTopics((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  async function runSearch() {
    setLoading(true);
    setError(null);
    try {
      const resp = await api.search({
        tenantId: tenant,
        query,
        userId: userIdOverride || user,
        profile,
        topicFilter: [...activeTopics],
      });
      setResults(resp.results);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Search failed");
    } finally {
      setLoading(false);
    }
  }

  const maxScore = results?.length ? Math.max(...results.map((r) => r.score), 1e-9) : 1;
  const effectiveUserId = userIdOverride || user || "";

  return (
    <Card title="Search">
      <div className="space-y-2">
        <div className="flex gap-2">
          <Input
            placeholder="query text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && runSearch()}
            onFocus={ensureTopics}
          />
          <Select value={profile} onChange={(e) => setProfile(e.target.value as SearchProfile)}>
            {SEARCH_PROFILES.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </Select>
        </div>
        <div className="flex gap-2">
          <Input
            placeholder="user id (optional, for personalization)"
            value={effectiveUserId}
            onChange={(e) => setUserIdOverride(e.target.value)}
          />
          <Button onClick={runSearch} disabled={loading}>
            {loading ? <Spinner /> : "Search"}
          </Button>
        </div>

        {topics.length > 0 && (
          <div className="flex max-h-16 flex-wrap gap-1.5 overflow-y-auto scroll-thin rounded-lg border border-stone-200 p-2">
            {topics.map((t) => (
              <Chip key={t.id} active={activeTopics.has(t.id)} onClick={() => toggleTopic(t.id)}>
                {t.label}
              </Chip>
            ))}
          </div>
        )}
      </div>

      <div className="mt-3 max-h-[420px] space-y-2 overflow-y-auto scroll-thin pr-1">
        {error ? (
          <EmptyState>{error}</EmptyState>
        ) : results === null ? (
          <EmptyState>Run a search to see results.</EmptyState>
        ) : results.length === 0 ? (
          <EmptyState>No results.</EmptyState>
        ) : (
          results.map((r) => (
            <ResultCard
              key={r.chunk_id}
              result={r}
              maxScore={maxScore}
              onClick={() => onPickDocument(r.document_id)}
            />
          ))
        )}
      </div>
    </Card>
  );
}
