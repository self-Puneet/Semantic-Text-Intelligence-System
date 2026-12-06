import { useState } from "react";
import { post } from "../api";
import { Bar, Card, Chip, fmtDate } from "../ui";

export type Result = {
  document_id: string; title: string; score: number; evidence: string; evidence_sentence: string; section: string;
  scores: Record<string, number>; topics: { topic_id: string; label: string; weight: number }[]; created_at: number;
  is_outlier: boolean; reason?: string; metadata: Record<string, any>;
};

const SCORE_HELP: Record<string, string> = {
  semantic: "Embedding similarity (meaning)", lexical: "BM25 keyword match", rerank: "Cross-encoder relevance judgement",
  freshness: "Recency (exponential decay)", topic_match: "Overlap of query topics and document topics", user: "Fit with your interest profile",
  quality: "Smoothed engagement rate",
};

function highlight(text: string, q: string) {
  const words = q.toLowerCase().split(/\W+/).filter((w) => w.length > 2);
  if (!words.length) return text;
  const re = new RegExp(`(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  return text.split(re).map((p, i) => (i % 2 ? <mark key={i} className="rounded bg-amber-100 px-0.5 text-inherit">{p}</mark> : p));
}

export default function ResultCard({ r, rank, query, onOpen, onEvent }: {
  r: Result; rank?: number; query?: string; onOpen: (id: string) => void; onEvent?: () => void;
}) {
  const [why, setWhy] = useState(false);
  const [state, setState] = useState<string>("");
  const snippet = r.evidence_sentence || r.evidence.slice(0, 260);

  async function act(type: string, label: string) {
    await post("/events", { document_id: r.document_id, event_type: type });
    setState(label);
    onEvent?.();
  }

  return (
    <Card className={`p-4 transition-opacity ${state === "Hidden" ? "opacity-40" : ""}`}>
      <div className="flex items-start gap-3">
        {rank && <div className="mt-0.5 w-5 shrink-0 text-right text-sm font-semibold text-stone-300">{rank}</div>}
        <div className="min-w-0 flex-1">
          <button onClick={() => { post("/events", { document_id: r.document_id, event_type: "click" }).catch(() => {}); onOpen(r.document_id); }}
            className="text-left text-base font-semibold leading-snug text-stone-900 hover:text-brand-700">{r.title || "Untitled"}</button>
          <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-stone-500">
            {r.metadata?.source && <Chip>{r.metadata.source}</Chip>}
            {r.section && <Chip>§ {r.section}</Chip>}
            {r.topics.slice(0, 2).map((t) => <Chip key={t.topic_id} tone="brand">{t.label}</Chip>)}
            {r.is_outlier && <Chip tone="amber">outside known topics</Chip>}
            <span>{fmtDate(r.created_at)}</span>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-stone-700">{highlight(snippet, query || "")}</p>
          {r.reason && <p className="mt-1 text-xs italic text-clay-700">{r.reason}</p>}
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button onClick={() => act("like", "Liked")} className={`rounded-md px-2 py-1 text-xs ring-1 ring-stone-200 hover:bg-stone-50 ${state === "Liked" ? "bg-brand-50 text-brand-700" : ""}`}>👍 Like</button>
            <button onClick={() => act("save", "Saved")} className={`rounded-md px-2 py-1 text-xs ring-1 ring-stone-200 hover:bg-stone-50 ${state === "Saved" ? "bg-brand-50 text-brand-700" : ""}`}>🔖 Save</button>
            <button onClick={() => act("hide", "Hidden")} className="rounded-md px-2 py-1 text-xs ring-1 ring-stone-200 hover:bg-stone-50">🚫 Hide</button>
            {state && state !== "Hidden" && <span className="text-xs text-brand-700">{state} — your profile updated</span>}
            {state === "Hidden" && <span className="text-xs text-stone-500">Hidden — won't be shown again</span>}
            <button onClick={() => setWhy(!why)} className="ml-auto text-xs text-stone-500 underline-offset-2 hover:underline">
              {why ? "Hide" : "Why this result?"}
            </button>
          </div>
          {why && (
            <div className="mt-3 space-y-1 rounded-lg bg-stone-50 p-3">
              {Object.entries(r.scores).map(([k, v]) => <Bar key={k} label={k.replace("_", " ")} value={v} hint={SCORE_HELP[k]} />)}
              <p className="pt-1 text-[11px] text-stone-400">Final score {r.score.toFixed(3)} = weighted blend of these signals (each normalised 0–1 within this result set).</p>
            </div>
          )}
        </div>
      </div>
    </Card>
  );
}
