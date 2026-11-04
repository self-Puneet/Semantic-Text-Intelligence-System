import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError } from "../api";
import MarketingNav from "../components/MarketingNav";
import ResultCard from "../components/ResultCard";
import { Badge, Button, Card, EmptyState, Input, Select, Spinner, Textarea } from "../components/ui";
import type { FeedResponse, IngestResponse, SearchResultItem, TenantSummary, TenantUserSummary } from "../types";

const SAMPLE_DOC = `Three weeks into using this as my daily driver, battery life is the standout: a full workday of
mixed video calls and writing without reaching for the charger. The keyboard feels a notch shinier
than the last generation, and the trackpad's palm rejection finally seems solved. My one complaint
is the fan ramps up fast under any sustained compile job.`;

export default function DemoPage() {
  const [tenants, setTenants] = useState<TenantSummary[]>([]);
  const [tenantId, setTenantId] = useState("");
  const [users, setUsers] = useState<TenantUserSummary[]>([]);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  const [authorName, setAuthorName] = useState("Demo Uploader");
  const [docText, setDocText] = useState(SAMPLE_DOC);
  const [ingesting, setIngesting] = useState(false);
  const [ingestError, setIngestError] = useState<string | null>(null);
  const [ingested, setIngested] = useState<IngestResponse | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [feedUserIds, setFeedUserIds] = useState<string[]>([]);
  const [feeds, setFeeds] = useState<Record<string, FeedResponse | "loading" | "error">>({});

  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SearchResultItem[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listTenants()
      .then((data) => {
        setTenants(data);
        setApiOnline(true);
        if (data.length) setTenantId(data[0].tenant_id);
      })
      .catch(() => setApiOnline(false));
  }, []);

  useEffect(() => {
    if (!tenantId) return;
    api
      .listUsers(tenantId)
      .then((data) => {
        setUsers(data);
        setFeedUserIds(data.slice(0, 3).map((u) => u.user_id));
      })
      .catch(() => setUsers([]));
    setIngested(null);
    setFeeds({});
    setSearchResults(null);
  }, [tenantId]);

  function onFileChosen(file: File) {
    const reader = new FileReader();
    reader.onload = () => setDocText(String(reader.result ?? ""));
    reader.readAsText(file);
  }

  async function runIngest() {
    if (!tenantId || !docText.trim()) {
      setIngestError("Pick a tenant and provide some document text.");
      return;
    }
    setIngesting(true);
    setIngestError(null);
    try {
      const resp = await api.ingest(tenantId, docText, undefined, {
        author_display_name: authorName || "Demo Uploader",
        source: "demo-upload",
      });
      setIngested(resp);
      await loadFeeds(resp.document_id);
    } catch (e) {
      setIngestError(e instanceof ApiError ? e.message : "Upload failed");
    } finally {
      setIngesting(false);
    }
  }

  async function loadFeeds(justUploadedId?: string) {
    const ids = feedUserIds.length ? feedUserIds : users.slice(0, 3).map((u) => u.user_id);
    if (!ids.length) return;
    setFeeds(Object.fromEntries(ids.map((id) => [id, "loading" as const])));
    for (const uid of ids) {
      try {
        const feed = await api.getFeed(tenantId, uid, 8);
        setFeeds((prev) => ({ ...prev, [uid]: feed }));
      } catch {
        setFeeds((prev) => ({ ...prev, [uid]: "error" as const }));
      }
    }
    if (justUploadedId) void justUploadedId; // highlighting reads ingested.document_id directly
  }

  async function runSearch() {
    if (!tenantId || !query.trim()) return;
    setSearching(true);
    setSearchError(null);
    try {
      const resp = await api.search({ tenantId, query, topK: 10 });
      setSearchResults(resp.results);
    } catch (e) {
      setSearchError(e instanceof ApiError ? e.message : "Search failed");
    } finally {
      setSearching(false);
    }
  }

  function toggleFeedUser(id: string) {
    setFeedUserIds((prev) => {
      const next = prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id];
      return next.slice(0, 4);
    });
  }

  return (
    <div className="min-h-screen bg-stone-50 text-stone-900">
      <MarketingNav />

      <div className="mx-auto max-w-[1280px] px-8 py-16 sm:px-16">
        <Link to="/" className="text-[13px] text-stone-500 hover:text-stone-800">
          &larr; Back to overview
        </Link>

        <h1 className="mb-2.5 mt-5 text-3xl font-semibold tracking-tight text-stone-900 sm:text-4xl">
          Upload one document, watch it travel
        </h1>
        <p className="mb-10 max-w-2xl text-[15px] leading-relaxed text-stone-600">
          This walks the real pipeline end to end: ingest a document, see it reach other readers'
          personalized feeds without any manual tagging, then find it again through search — all
          against this project's live API and demo dataset.
        </p>

        {apiOnline === false ? (
          <div className="rounded-lg border border-red-200 bg-red-50 p-6 text-sm text-red-700">
            Backend offline — start it with <code className="font-mono">./run.sh</code> to run this demo.
          </div>
        ) : (
          <div className="space-y-8">
            <div className="flex items-center gap-2">
              <span className="text-xs text-stone-500">Tenant</span>
              <Select value={tenantId} onChange={(e) => setTenantId(e.target.value)}>
                {tenants.map((t) => (
                  <option key={t.tenant_id} value={t.tenant_id}>
                    {t.tenant_id}
                  </option>
                ))}
              </Select>
            </div>

            {/* Step 1 — upload */}
            <Card title="Step 1 · Upload a document">
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_280px]">
                <Textarea
                  className="min-h-40"
                  value={docText}
                  onChange={(e) => setDocText(e.target.value)}
                  placeholder="Paste a review, post or article — or upload a .txt file"
                />
                <div className="space-y-2">
                  <div className="text-xs text-stone-500">Author display name</div>
                  <Input value={authorName} onChange={(e) => setAuthorName(e.target.value)} />
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".txt,.md"
                    className="hidden"
                    onChange={(e) => e.target.files?.[0] && onFileChosen(e.target.files[0])}
                  />
                  <Button
                    variant="secondary"
                    className="w-full"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Upload .txt file
                  </Button>
                  <Button className="w-full" onClick={runIngest} disabled={ingesting}>
                    {ingesting ? <Spinner /> : "Ingest document"}
                  </Button>
                </div>
              </div>
              {ingestError && <p className="mt-3 text-xs text-red-600">{ingestError}</p>}
              {ingested && (
                <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg border border-brand-100 bg-brand-50 px-3 py-2 text-xs text-brand-800">
                  <Badge>{ingested.document_id}</Badge>
                  <span>
                    {ingested.is_duplicate
                      ? `duplicate of ${ingested.duplicate_of} — not re-indexed`
                      : `chunked into ${ingested.chunk_count} piece(s), ${ingested.token_count} tokens, topic-tagged and indexed`}
                  </span>
                </div>
              )}
            </Card>

            {/* Step 2 — feeds */}
            <Card
              title="Step 2 · See it land in readers' feeds"
              aside={
                <Button variant="secondary" size="sm" onClick={() => loadFeeds()} disabled={!tenantId}>
                  Refresh feeds
                </Button>
              }
            >
              <p className="mb-3 text-xs text-stone-500">
                No tags were assigned by hand — these readers are ranked purely from their own past
                save/click/view history against the topics this document was just placed into.
              </p>
              <div className="mb-3 flex flex-wrap gap-1.5">
                {users.map((u) => (
                  <button
                    key={u.user_id}
                    onClick={() => toggleFeedUser(u.user_id)}
                    className={`rounded-full border px-2.5 py-1 text-[11px] transition-colors ${
                      feedUserIds.includes(u.user_id)
                        ? "border-clay-400 bg-clay-50 text-clay-800"
                        : "border-stone-300 text-stone-500 hover:border-stone-400 hover:text-stone-800"
                    }`}
                  >
                    {u.display_name}
                  </button>
                ))}
              </div>

              {feedUserIds.length === 0 ? (
                <EmptyState>Pick up to four readers above to compare their feeds.</EmptyState>
              ) : (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  {feedUserIds.map((uid) => {
                    const feed = feeds[uid];
                    const displayName = users.find((u) => u.user_id === uid)?.display_name ?? uid;
                    const hasNewDoc =
                      ingested &&
                      feed &&
                      feed !== "loading" &&
                      feed !== "error" &&
                      feed.results.some((r) => r.document_id === ingested.document_id);
                    return (
                      <div key={uid} className="rounded-lg border border-stone-200 bg-stone-50 p-3">
                        <div className="mb-2 flex items-center justify-between gap-1">
                          <span className="text-xs font-semibold text-stone-800">{displayName}</span>
                          {hasNewDoc && <Badge variant="author">new doc in feed</Badge>}
                        </div>
                        {feed === "loading" || feed === undefined ? (
                          <div className="flex items-center gap-2 py-4 text-xs text-stone-400">
                            <Spinner /> loading…
                          </div>
                        ) : feed === "error" ? (
                          <p className="text-xs text-red-600">failed to load</p>
                        ) : feed.results.length === 0 ? (
                          <p className="text-xs text-stone-400">no feed items yet</p>
                        ) : (
                          <div className="max-h-64 space-y-1.5 overflow-y-auto scroll-thin pr-1">
                            {feed.results.slice(0, 6).map((r) => (
                              <div
                                key={r.chunk_id}
                                className={`rounded-md border px-2 py-1.5 text-[11px] leading-snug ${
                                  ingested && r.document_id === ingested.document_id
                                    ? "border-clay-400 bg-clay-50 text-clay-900"
                                    : "border-stone-200 bg-white text-stone-600"
                                }`}
                              >
                                {r.evidence.slice(0, 90)}
                                {r.evidence.length > 90 ? "…" : ""}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </Card>

            {/* Step 3 — search */}
            <Card title="Step 3 · Search for a new kind of content">
              <p className="mb-3 text-xs text-stone-500">
                Try a query close to what you just uploaded, or something entirely different already in
                the dataset — hybrid search finds both exact phrasing and loose paraphrases.
              </p>
              <div className="flex gap-2">
                <Input
                  placeholder="e.g. battery life complaints"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && runSearch()}
                />
                <Button onClick={runSearch} disabled={searching}>
                  {searching ? <Spinner /> : "Search"}
                </Button>
              </div>
              <div className="mt-3 max-h-[380px] space-y-2 overflow-y-auto scroll-thin pr-1">
                {searchError ? (
                  <EmptyState>{searchError}</EmptyState>
                ) : searchResults === null ? (
                  <EmptyState>Run a search to see hybrid-ranked results from this tenant.</EmptyState>
                ) : searchResults.length === 0 ? (
                  <EmptyState>No results.</EmptyState>
                ) : (
                  searchResults.map((r) => (
                    <ResultCard
                      key={r.chunk_id}
                      result={r}
                      maxScore={Math.max(...searchResults.map((x) => x.score), 1e-9)}
                    />
                  ))
                )}
              </div>
            </Card>
          </div>
        )}
      </div>
    </div>
  );
}
