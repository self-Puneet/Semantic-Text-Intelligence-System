import { useEffect, useState } from "react";
import { get } from "../api";
import { Card, Chip, Empty, Spinner } from "../ui";

type Topic = { topic_id: string; label: string; keywords: string[]; n_documents: number };
type Theme = { theme_id: string | null; label: string; keywords: string[]; n_documents: number; topics: Topic[] };
type Item = { document_id: string; title: string; weight: number; preview: string };

export default function Topics({ onOpen }: { onOpen: (id: string) => void }) {
  const [themes, setThemes] = useState<Theme[] | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [sel, setSel] = useState<Topic | null>(null);
  const [items, setItems] = useState<Item[] | null>(null);
  useEffect(() => { get("/topics").then((d) => { setThemes(d.themes); setOpen(d.themes[0]?.theme_id ?? null); }); }, []);

  async function pick(t: Topic) {
    setSel(t); setItems(null);
    setItems((await get(`/topics/${t.topic_id}/documents?limit=12`)).items);
  }
  if (!themes) return <Spinner />;
  if (!themes.length) return <Empty>No topics yet — an admin needs to run “Refit topics” on the Insights tab.</Empty>;

  return (
    <div className="grid gap-5 md:grid-cols-5">
      <div className="space-y-2 md:col-span-2">
        <p className="text-xs text-stone-500">Topics are discovered automatically from the text (no labels), grouped into themes. A document can belong to several.</p>
        {themes.map((th) => (
          <Card key={th.theme_id ?? "all"} className="overflow-hidden">
            <button onClick={() => setOpen(open === th.theme_id ? null : th.theme_id)} className="flex w-full items-center justify-between px-3 py-2.5 text-left hover:bg-stone-50">
              <span><span className="text-sm font-semibold">{th.label}</span><span className="ml-2 text-xs text-stone-400">{th.n_documents} docs</span></span>
              <span className="text-stone-400">{open === th.theme_id ? "−" : "+"}</span>
            </button>
            {open === th.theme_id && (
              <ul className="border-t border-stone-100">
                {th.topics.map((t) => (
                  <li key={t.topic_id}>
                    <button onClick={() => pick(t)} className={`flex w-full items-center justify-between px-3 py-1.5 text-left text-sm hover:bg-brand-50 ${sel?.topic_id === t.topic_id ? "bg-brand-50 text-brand-700" : "text-stone-700"}`}>
                      <span className="truncate">{t.label}</span><span className="ml-2 shrink-0 text-xs text-stone-400">{t.n_documents}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        ))}
      </div>
      <div className="md:col-span-3">
        {!sel && <Empty>Pick a topic to see its best documents.</Empty>}
        {sel && (
          <div className="space-y-3">
            <div><h2 className="text-lg font-semibold">{sel.label}</h2>
              <div className="mt-1 flex flex-wrap gap-1">{sel.keywords.map((k) => <Chip key={k}>{k}</Chip>)}</div></div>
            {!items && <Spinner />}
            {items?.map((d) => (
              <Card key={d.document_id} className="p-3">
                <button onClick={() => onOpen(d.document_id)} className="text-left text-sm font-semibold hover:text-brand-700">{d.title}</button>
                <p className="mt-1 line-clamp-2 text-xs text-stone-500">{d.preview}</p>
                <div className="mt-1 text-xs text-stone-400">topic weight {Math.round(d.weight * 100)}%</div>
              </Card>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
