import { Link } from "react-router-dom";
import type { HealthResponse } from "../types";
import { Button } from "./ui";

export default function Header({
  health,
  apiOnline,
  onReconnect,
}: {
  health: HealthResponse | null;
  apiOnline: boolean | null;
  onReconnect: () => void;
}) {
  const statusLabel = (() => {
    if (apiOnline === null) return "checking API…";
    if (apiOnline === false) return "offline — start the backend (./run.sh)";
    const s = health?.startup;
    if (!s || s.skipped) return "connected · no demo data loaded";
    if (!s.tenants) return "connected";
    const parts = Object.entries(s.tenants).map(([t, n]) => `${t}: ${n}`);
    return `connected · ${parts.join(", ")}`;
  })();

  return (
    <header className="border-b border-stone-200 bg-white px-5 py-4">
      <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Link to="/" className="text-xs text-stone-500 hover:text-stone-800">
              &larr; yourapp.com
            </Link>
          </div>
          <h1 className="text-base font-semibold text-stone-900">Semantic Text Intelligence</h1>
          <p className="text-xs text-stone-500">
            Multi-tenant dashboard ·{" "}
            <span className={apiOnline === false ? "text-red-600" : "text-stone-600"}>{statusLabel}</span>
          </p>
        </div>
        <Button variant="secondary" size="sm" onClick={onReconnect}>
          Reconnect
        </Button>
      </div>
    </header>
  );
}
