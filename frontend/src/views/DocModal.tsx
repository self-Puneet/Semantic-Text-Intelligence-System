import { useEffect, useState } from "react";
import { del, get, post, type User } from "../api";
import { Btn, Chip, Spinner, fmtDate } from "../ui";

type Doc = {
  document_id: string; title: string; text: string; created_at: number; is_outlier: boolean; topic_confidence: number;
  n_tokens: number; n_sentences: number; metadata: Record<string, any>; duplicate_of: string | null;
  topics: { topic_id: string; label: string; weight: number }[]; n_effective_topics: number;
  chunks: { chunk_id: string; section: string; token_count: number; preview: string }[];
  related: { document_id: string; title: string; relevance: number }[]; quality: number;
};

export default function DocModal({ id, user, onClose, onOpen }: { id: string; user: User; onClose: () => void; onOpen: (id: string) => void }) {
  const [d, setD] = useState<Doc | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    setD(null);
    get(`/documents/${id}`).then(setD).catch((e) => setErr(e.message));
    post("/events", { document_id: id, event_type: "view" }).catch(() => {});
    const t = setTimeout(() => post("/events", { document_id: id, event_type: "long_dwell" }).catch(() => {}), 15000);
    return () => clearTimeout(t);
  }, [id]);

  return (
    <div className="fixed inset-0 z-30 flex justify-end bg-stone-900/30" onClick={onClose}>
      <aside className="scroll-thin h-full w-full max-w-2xl overflow-y-auto bg-white p-6 shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-3 flex justify-end"><button onClick={onClose} className="text-sm text-stone-500 hover:text-stone-800">Close ✕</button></div>
        {err && <p className="text-sm text-red-600">{err}</p>}
        {!d && !err && <Spinner />}
        {d && (
          <div className="space-y-5">
            <div>
              <h2 className="text-xl font-semibold leading-snug">{d.title}</h2>
              <div className="mt-2 flex flex-wrap gap-1.5 text-xs text-stone-500">
                {d.metadata.source && <Chip>{d.metadata.source}</Chip>}
                <span>{fmtDate(d.created_at)}</span>
                <span>· {d.chunks.length} chunks · {d.n_sentences} sentences · {d.n_tokens} tokens</span>
              </div>
            </div>
            <section>
              <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-stone-400">Topics (soft — one document can belong to several)</h3>
              <div className="flex flex-wrap gap-1.5">
                {d.topics.map((t) => <Chip key={t.topic_id} tone="brand">{t.label} · {Math.round(t.weight * 100)}%</Chip>)}
                {d.is_outlier && <Chip tone="amber">outside known topics</Chip>}
              </div>
              <p className="mt-1 text-xs text-stone-400">≈ {d.n_effective_topics} effective topics · confidence {d.topic_confidence}</p>
            </section>
            <section className="whitespace-pre-line text-sm leading-relaxed text-stone-800">{d.text}</section>
            {d.related.length > 0 && (
              <section>
                <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-stone-400">Related documents</h3>
                <ul className="space-y-1">
                  {d.related.map((r) => (
                    <li key={r.document_id}><button onClick={() => onOpen(r.document_id)} className="text-left text-sm text-brand-700 hover:underline">{r.title}</button>
                      <span className="ml-2 text-xs text-stone-400">{r.relevance.toFixed(2)}</span></li>
                  ))}
                </ul>
              </section>
            )}
            {user.role === "admin" && (
              <Btn kind="danger" onClick={async () => { if (confirm("Delete this document everywhere (database + indexes)?")) { await del(`/documents/${d.document_id}`); onClose(); } }}>Delete document</Btn>
            )}
          </div>
        )}
      </aside>
    </div>
  );
}
