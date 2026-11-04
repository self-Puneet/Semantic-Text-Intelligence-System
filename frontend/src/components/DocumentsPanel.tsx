import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "../api";
import type { DocumentSummary } from "../types";
import { Badge, Button, Card, EmptyState, Spinner } from "./ui";

export default function DocumentsPanel({
  tenant,
  selectedUser,
  onlySelectedAuthor,
  onToggleOnlySelectedAuthor,
  onMutated,
  refreshToken,
  onPickDocument,
}: {
  tenant: string;
  selectedUser: string | null;
  onlySelectedAuthor: boolean;
  onToggleOnlySelectedAuthor: (v: boolean) => void;
  onMutated: () => void;
  refreshToken: number;
  onPickDocument: (docId: string) => void;
}) {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refitting, setRefitting] = useState(false);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    api
      .listDocuments(tenant, {
        authorUserId: onlySelectedAuthor && selectedUser ? selectedUser : undefined,
      })
      .then(setDocs)
      .catch((e) => setError(e instanceof ApiError ? e.message : "Failed to load documents"))
      .finally(() => setLoading(false));
  }, [tenant, onlySelectedAuthor, selectedUser]);

  useEffect(() => {
    load();
  }, [load, refreshToken]);

  async function refit() {
    setRefitting(true);
    try {
      await api.refitTopics(tenant);
      onMutated();
    } finally {
      setRefitting(false);
    }
  }

  return (
    <Card title="Documents in tenant">
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <Button variant="secondary" size="sm" onClick={load}>
          Refresh
        </Button>
        <Button variant="secondary" size="sm" onClick={refit} disabled={refitting}>
          {refitting ? "Refitting…" : "Refit topics"}
        </Button>
        <label className="flex items-center gap-1.5 text-xs text-stone-500">
          <input
            type="checkbox"
            checked={onlySelectedAuthor}
            onChange={(e) => onToggleOnlySelectedAuthor(e.target.checked)}
            disabled={!selectedUser}
            className="accent-brand-600"
          />
          only selected user's uploads
        </label>
      </div>

      <div className="max-h-[420px] space-y-1 overflow-y-auto scroll-thin pr-1">
        {loading ? (
          <div className="flex items-center gap-2 py-3 text-sm text-stone-500">
            <Spinner /> Loading…
          </div>
        ) : error ? (
          <EmptyState>{error}</EmptyState>
        ) : docs.length === 0 ? (
          <EmptyState>No documents yet.</EmptyState>
        ) : (
          docs.map((d) => (
            <button
              key={d.document_id}
              onClick={() => onPickDocument(d.document_id)}
              className="block w-full rounded-lg border border-transparent px-2 py-1.5 text-left transition-colors hover:border-stone-200 hover:bg-stone-100"
            >
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <span className="font-mono text-stone-700">{d.document_id}</span>
                {d.is_duplicate && <Badge variant="danger">dup of {d.duplicate_of}</Badge>}
                {d.metadata.author_display_name && (
                  <Badge variant="author">{d.metadata.author_display_name}</Badge>
                )}
                <Badge variant="muted">{d.token_count} tok</Badge>
              </div>
              <p className="mt-0.5 line-clamp-1 text-xs text-stone-500">{d.preview}</p>
            </button>
          ))
        )}
      </div>
    </Card>
  );
}
