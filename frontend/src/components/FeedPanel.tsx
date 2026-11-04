import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "../api";
import type { FeedResponse } from "../types";
import ResultCard from "./ResultCard";
import { Badge, Button, Card, EmptyState, Spinner } from "./ui";

export default function FeedPanel({
  tenant,
  user,
  refreshToken,
  onPickDocument,
}: {
  tenant: string;
  user: string | null;
  refreshToken: number;
  onPickDocument: (docId: string) => void;
}) {
  const [feed, setFeed] = useState<FeedResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    if (!user) {
      setFeed(null);
      return;
    }
    setLoading(true);
    setError(null);
    api
      .getFeed(tenant, user)
      .then(setFeed)
      .catch((e) => setError(e instanceof ApiError ? e.message : "Feed failed"))
      .finally(() => setLoading(false));
  }, [tenant, user]);

  useEffect(() => {
    load();
  }, [load, refreshToken]);

  const maxScore = feed?.results.length ? Math.max(...feed.results.map((r) => r.score), 1e-9) : 1;

  return (
    <Card
      title="Feed"
      aside={
        <div className="flex items-center gap-2">
          {feed && (
            <span className="text-[11px] normal-case text-stone-500">for {feed.user_id}</span>
          )}
          <Button variant="secondary" size="sm" onClick={load} disabled={!user}>
            Refresh
          </Button>
        </div>
      }
    >
      <p className="mb-3 text-xs text-stone-500">
        Shows content from <em>any</em> user in this tenant, ranked for whoever is selected on the left —
        that's the point of a feed. Never crosses into another tenant.
      </p>

      {!user ? (
        <EmptyState>Select a user on the left to see their personalized feed.</EmptyState>
      ) : loading ? (
        <div className="flex items-center gap-2 py-3 text-sm text-stone-500">
          <Spinner /> Loading feed…
        </div>
      ) : error ? (
        <EmptyState>{error}</EmptyState>
      ) : !feed || feed.results.length === 0 ? (
        <EmptyState>No feed items yet.</EmptyState>
      ) : (
        <div className="max-h-[420px] space-y-2 overflow-y-auto scroll-thin pr-1">
          {feed.cold_start && (
            <Badge variant="warn" className="mb-1">
              cold start — showing recent items
            </Badge>
          )}
          {feed.results.map((r) => (
            <ResultCard
              key={r.chunk_id}
              result={r}
              maxScore={maxScore}
              onClick={() => onPickDocument(r.document_id)}
            />
          ))}
        </div>
      )}
    </Card>
  );
}
