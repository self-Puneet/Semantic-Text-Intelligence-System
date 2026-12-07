import { useEffect, useState } from "react";
import { get, type User } from "../api";
import { Chip, Empty, ErrorBox, Spinner, Toggle } from "../ui";
import ResultCard, { type Result } from "./ResultCard";

const EXAMPLES = ["quantum error correction", "how do language models handle long documents", "robot grasping with vision", "causal inference for treatment effects", "adversarial attacks on image classifiers"];

type Resp = {
  results: Result[]; timings: Record<string, number>; reranked: boolean; personalized: boolean;
  query_topics: { topic_id: string; label: string; weight: number }[];
  confidence?: { level: "ok" | "low"; top_cosine: number };
};

export default function Search({ user, initialQuery, onOpen }: { user: User; initialQuery: string; onOpen: (id: string) => void }) {
  const [q, setQ] = useState(initialQuery);
  const [personalize, setPersonalize] = useState(true);
  const [rerank, setRerank] = useState(true);
  const [data, setData] = useState<Resp | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [asked, setAsked] = useState("");

  async function run(query = q, p = personalize, rr = rerank) {
    if (!query.trim()) return;
    setBusy(true);
    setErr("");
    try {
      setData(await get(`/search?q=${encodeURIComponent(query)}&top_k=10&personalize=${p}&rerank=${rr}`));
      setAsked(query);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => { if (initialQuery) run(initialQuery); /* eslint-disable-next-line */ }, [initialQuery]);

  return (
    <div className="space-y-4">
      <form onSubmit={(e) => { e.preventDefault(); run(); }} className="flex gap-2">
        <input value={q} onChange={(e) => setQ(e.target.value)} autoFocus placeholder="Search by meaning — a topic, a question, a sentence…"
          className="flex-1 rounded-xl border border-stone-300 bg-white px-4 py-2.5 text-base shadow-sm outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-100" />
        <button disabled={busy || !q.trim()} className="rounded-xl bg-brand-600 px-5 text-sm font-medium text-white hover:bg-brand-700 disabled:bg-stone-300">Search</button>
      </form>
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <Toggle on={personalize} set={(v) => { setPersonalize(v); if (asked) run(asked, v, rerank); }} label={`Personalize for ${user.display_name.split(" ")[0]}`}
          hint="Blend in this user's interest profile (built from their history)" />
        <Toggle on={rerank} set={(v) => { setRerank(v); if (asked) run(asked, personalize, v); }} label="Precision re-ranking"
          hint="Re-score the best candidates with a cross-encoder (slower, more accurate)" />
      </div>

      {err && <ErrorBox>{err}</ErrorBox>}
      {busy && <Spinner label="Searching…" />}

      {!busy && !data && (
        <Empty>
          <p className="mb-3">Try a search — it matches meaning, not just keywords.</p>
          <div className="flex flex-wrap justify-center gap-2">
            {EXAMPLES.map((e) => <button key={e} onClick={() => { setQ(e); run(e); }} className="rounded-full bg-white px-3 py-1 text-xs ring-1 ring-stone-300 hover:bg-brand-50">{e}</button>)}
          </div>
        </Empty>
      )}

      {!busy && data && (
        <>
          <div className="flex flex-wrap items-center gap-2 text-xs text-stone-500">
            <span>{data.results.length} results for “{asked}”</span>
            {data.confidence?.level !== "low" && data.query_topics.slice(0, 3).map((t) => <Chip key={t.topic_id} tone="brand">understood as: {t.label} ({Math.round(t.weight * 100)}%)</Chip>)}
            {data.personalized && <Chip tone="clay">personalized</Chip>}
            <span className="ml-auto tabular-nums">
              {Math.round(data.timings.total)} ms (embed {Math.round(data.timings.embed_query)} · retrieve {Math.round(data.timings.retrieve)}
              {data.timings.rerank ? ` · rerank ${Math.round(data.timings.rerank)}` : ""})
            </span>
          </div>
          {data.confidence?.level === "low" && data.results.length > 0 && (
            <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
              <b>Weak match.</b> Nothing in this library is closely about “{asked}” (best similarity {data.confidence.top_cosine.toFixed(2)}).
              The results below are only the nearest items — try other words, or add content on this subject.
            </div>
          )}
          {data.results.length === 0 && <Empty>No matches. Try different words — or add content from the “Add content” tab.</Empty>}
          <div className="space-y-3">
            {data.results.map((r, i) => <ResultCard key={r.document_id} r={r} rank={i + 1} query={asked} onOpen={onOpen} />)}
          </div>
        </>
      )}
    </div>
  );
}
