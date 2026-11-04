import { useState } from "react";
import { api, ApiError } from "../api";
import { Button, Input, Textarea } from "./ui";

export default function IngestDrawer({
  defaultTenantId,
  onIngested,
}: {
  defaultTenantId: string;
  onIngested: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [tenantId, setTenantId] = useState(defaultTenantId);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ text: string; ok: boolean } | null>(null);

  async function submit() {
    const tid = (tenantId || defaultTenantId).trim();
    if (!tid || !text.trim()) {
      setMessage({ text: "Tenant id and text are required.", ok: false });
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const resp = await api.ingest(tid, text);
      setMessage({
        text: resp.is_duplicate
          ? `Duplicate of ${resp.duplicate_of} — not re-indexed`
          : `Ingested ${resp.document_id} — ${resp.chunk_count} chunk(s), ${resp.token_count} tokens`,
        ok: true,
      });
      setText("");
      onIngested();
    } catch (e) {
      setMessage({ text: e instanceof ApiError ? e.message : "Ingest failed", ok: false });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rounded-xl border border-stone-200 bg-white">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between px-4 py-2.5 text-left text-xs font-medium uppercase tracking-wide text-stone-500 hover:text-stone-800"
      >
        Advanced: ingest a document
        <span className="text-stone-400">{open ? "−" : "+"}</span>
      </button>
      {open && (
        <div className="space-y-2 border-t border-stone-200 p-3">
          <Input
            placeholder={`tenant id (e.g. ${defaultTenantId || "newsdesk"})`}
            value={tenantId}
            onChange={(e) => setTenantId(e.target.value)}
          />
          <Textarea
            placeholder="Paste any text — a tweet, a review, a whole article…"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
          <Button className="w-full" onClick={submit} disabled={busy}>
            {busy ? "Ingesting…" : "Ingest document"}
          </Button>
          {message && (
            <p className={`text-xs ${message.ok ? "text-brand-700" : "text-red-600"}`}>{message.text}</p>
          )}
        </div>
      )}
    </div>
  );
}
