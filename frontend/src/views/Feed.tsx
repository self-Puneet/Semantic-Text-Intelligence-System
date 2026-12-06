import { useEffect, useState } from "react";
import { del, get } from "../api";
import { Btn, Card, Chip, Empty, Spinner } from "../ui";
import ResultCard, { type Result } from "./ResultCard";

type Profile = { n_interests: number; top_topics: { topic_id: string; label: string; affinity: number }[]; viewed: number; saved: number; hidden: number };

export default function Feed({ onOpen }: { onOpen: (id: string) => void }) {
  const [data, setData] = useState<{ results: Result[]; cold_start: boolean; profile: Profile } | null>(null);
  const [busy, setBusy] = useState(true);
  const load = () => { setBusy(true); get("/feed?top_k=10").then(setData).finally(() => setBusy(false)); };
  useEffect(load, []);

  if (busy && !data) return <Spinner label="Building your feed…" />;
  if (!data) return null;
  const p = data.profile;

  return (
    <div className="space-y-4">
      <Card className="flex flex-wrap items-center gap-3 p-4">
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold">{data.cold_start ? "New here — showing what's fresh and well-regarded" : "Your interests"}</div>
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            {p.top_topics.length === 0 && <span className="text-xs text-stone-500">No history yet. Like, save or open a few items and this feed adapts immediately.</span>}
            {p.top_topics.slice(0, 5).map((t) => <Chip key={t.topic_id} tone="brand">{t.label}</Chip>)}
          </div>
        </div>
        <div className="flex gap-4 text-center text-xs text-stone-500">
          <div><div className="text-lg font-semibold text-stone-800">{p.n_interests}</div>interest vectors</div>
          <div><div className="text-lg font-semibold text-stone-800">{p.viewed}</div>viewed</div>
          <div><div className="text-lg font-semibold text-stone-800">{p.saved}</div>saved</div>
        </div>
        <Btn kind="ghost" onClick={load}>Refresh</Btn>
        <Btn kind="danger" title="Delete this account's interaction history and profile" onClick={async () => { if (confirm("Delete your history and reset personalization?")) { await del("/me/history"); load(); } }}>Forget me</Btn>
      </Card>
      {data.results.length === 0 ? <Empty>Nothing to recommend yet.</Empty> : (
        <div className="space-y-3">
          {data.results.map((r, i) => <ResultCard key={r.document_id} r={r} rank={i + 1} onOpen={onOpen} onEvent={() => { /* feed updates on refresh so the list does not jump */ }} />)}
        </div>
      )}
      <p className="text-center text-xs text-stone-400">Like or save items, then press Refresh — the feed re-ranks from your updated profile.</p>
    </div>
  );
}
