import { useEffect, useRef, useState } from "react";
import { get, post, call, ApiError, type User } from "../api";
import { Btn, Card, Chip, Empty, Spinner } from "../ui";

type Outcome = {
  status: "accepted" | "updated" | "duplicate" | "rejected"; title?: string; message?: string; code?: string; document_id?: string;
  duplicate_of?: string; duplicate_score?: number; n_chunks?: number; n_tokens?: number; seconds?: number; expect?: string;
  topics?: { topic_id: string; label: string; weight: number }[]; is_outlier?: boolean; warnings?: string[];
  timings?: Record<string, number>;
};
type Sample = { id: string; kind: string; title: string; expect: string; preview: string; chars: number; ingested: boolean; document_id: string | null };

const KIND: Record<string, string> = {
  fresh_in_domain: "New in-domain paper", cross_field: "Cross-field paper", long_article: "Long sectioned article", exact_duplicate: "Exact duplicate",
  near_duplicate: "Near-duplicate repost", short_note: "Short note", outlier: "Off-topic content", messy_html: "Messy HTML", non_english: "Non-English",
  too_short: "Too short", empty: "Empty",
};
const ORDER = ["cross_field", "fresh_in_domain", "long_article", "short_note", "messy_html", "exact_duplicate", "near_duplicate", "outlier", "non_english", "too_short", "empty"];

function OutcomeCard({ o, onSearch, onOpen }: { o: Outcome; onSearch: (q: string) => void; onOpen: (id: string) => void }) {
  const tone = o.status === "rejected" ? "red" : o.status === "duplicate" ? "amber" : "brand";
  const label = { accepted: "Accepted & indexed", updated: "Updated", duplicate: "Duplicate — linked, not re-indexed", rejected: "Rejected" }[o.status];
  return (
    <Card className="space-y-2 p-4">
      <div className="flex items-center gap-2"><Chip tone={tone as any}>{label}</Chip><span className="text-sm font-medium">{o.title}</span></div>
      {o.message && <p className="text-sm text-stone-700">{o.message}</p>}
      {o.status === "duplicate" && <p className="text-sm text-stone-700">Estimated similarity {(o.duplicate_score ?? 0).toFixed(2)} to an existing document, so it was linked instead of polluting search with a second copy.</p>}
      {(o.status === "accepted" || o.status === "updated") && (
        <>
          <p className="text-sm text-stone-600">{o.n_chunks} chunks · {o.n_tokens} tokens · {o.seconds}s end-to-end</p>
          <div className="flex flex-wrap gap-1.5">
            {o.topics?.map((t) => <Chip key={t.topic_id} tone="brand">{t.label} · {Math.round(t.weight * 100)}%</Chip>)}
            {o.is_outlier && <Chip tone="amber">outside known topics — kept in the outlier pool</Chip>}
          </div>
          <div className="flex gap-2 pt-1">
            {o.document_id && <Btn kind="ghost" onClick={() => onOpen(o.document_id!)}>Open</Btn>}
            {o.title && <Btn kind="ghost" onClick={() => onSearch(o.title!)}>Search for it</Btn>}
          </div>
        </>
      )}
      {o.warnings && o.warnings.length > 0 && <ul className="list-disc pl-5 text-xs text-stone-500">{o.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>}
      {o.expect && <p className="border-t border-stone-100 pt-2 text-xs text-stone-500"><b>Expected:</b> {o.expect}</p>}
    </Card>
  );
}

export default function AddContent({ user, onSearch, onOpen }: { user: User; onSearch: (q: string) => void; onOpen: (id: string) => void }) {
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [samples, setSamples] = useState<Sample[] | null>(null);
  const [running, setRunning] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);

  const loadSamples = () => get("/demo/samples").then((d) => setSamples(d.items));
  useEffect(() => { loadSamples(); }, []);

  async function submit() {
    setBusy(true);
    setOutcome(null);
    try {
      const f = file.current?.files?.[0];
      let r: Outcome;
      if (f && !text.trim()) {
        const fd = new FormData();
        fd.append("file", f);
        fd.append("title", title);
        r = await call("/documents/upload", { method: "POST", body: fd });
      } else {
        r = await post("/documents", { title, text });
      }
      setOutcome(r);
      setText(""); setTitle(""); if (file.current) file.current.value = "";
    } catch (e: any) {
      setOutcome({ status: "rejected", message: e instanceof ApiError ? e.message : String(e), title: title || "Your document" });
    } finally { setBusy(false); }
  }

  async function ingestSample(s: Sample) {
    setRunning(s.id);
    setOutcome(null);
    try { setOutcome(await post(`/demo/samples/${s.id}/ingest`)); await loadSamples(); }
    catch (e: any) { setOutcome({ status: "rejected", message: e.message, title: s.title }); }
    finally { setRunning(null); }
  }

  const pending = (samples ?? []).filter((s) => !s.ingested).sort((a, b) => ORDER.indexOf(a.kind) - ORDER.indexOf(b.kind));
  // show a few of each kind so the list stays short
  const seen: Record<string, number> = {};
  const shown = pending.filter((s) => (seen[s.kind] = (seen[s.kind] || 0) + 1) <= (s.kind === "fresh_in_domain" ? 4 : s.kind === "long_article" ? 3 : s.kind === "cross_field" ? 3 : 1));

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="space-y-4">
        <Card className="space-y-3 p-4">
          <h2 className="font-semibold">Add your own text</h2>
          <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Title (optional)"
            className="w-full rounded-lg border border-stone-300 px-3 py-2 text-sm outline-none focus:border-brand-500" />
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={8} placeholder="Paste text, markdown or HTML…"
            className="w-full rounded-lg border border-stone-300 px-3 py-2 text-sm outline-none focus:border-brand-500" />
          <div className="flex items-center gap-3">
            <input ref={file} type="file" accept=".txt,.md,.html,.htm" className="text-xs text-stone-500" />
            <div className="flex-1" />
            <Btn onClick={submit} disabled={busy || (!text.trim() && !file.current?.files?.length)}>{busy ? "Processing…" : "Ingest"}</Btn>
          </div>
          <p className="text-xs text-stone-400">Cleaned → de-duplicated → split into chunks &amp; sentences → embedded → assigned soft topics → stored in PostgreSQL → searchable immediately.</p>
        </Card>
        {busy && <Spinner label="Embedding and indexing…" />}
        {outcome && <OutcomeCard o={outcome} onSearch={onSearch} onOpen={onOpen} />}
      </div>

      <div className="space-y-3">
        <div>
          <h2 className="font-semibold">Demo samples <span className="font-normal text-stone-400">— not yet in the system</span></h2>
          <p className="text-xs text-stone-500">Ready-made inputs, each exercising a different case. Click one to ingest it live, then search for it.{user.role !== "admin" && " (Admins can also remove them again.)"}</p>
        </div>
        {!samples && <Spinner />}
        {samples && shown.length === 0 && <Empty>All samples have been ingested.</Empty>}
        {shown.map((s) => (
          <Card key={s.id} className="p-3">
            <div className="flex items-start gap-2">
              <div className="min-w-0 flex-1">
                <Chip tone={["exact_duplicate", "near_duplicate", "outlier"].includes(s.kind) ? "amber" : ["non_english", "too_short", "empty"].includes(s.kind) ? "red" : "brand"}>{KIND[s.kind] ?? s.kind}</Chip>
                <div className="mt-1 truncate text-sm font-medium">{s.title}</div>
                <p className="mt-0.5 line-clamp-2 text-xs text-stone-500">{s.preview || "(blank)"}</p>
              </div>
              <Btn kind="ghost" disabled={running !== null} onClick={() => ingestSample(s)}>{running === s.id ? "…" : "Ingest"}</Btn>
            </div>
          </Card>
        ))}
        {samples && samples.some((s) => s.ingested) && (
          <p className="text-xs text-stone-400">{samples.filter((s) => s.ingested).length} sample(s) already ingested this session.</p>
        )}
      </div>
    </div>
  );
}
