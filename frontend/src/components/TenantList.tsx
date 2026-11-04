import type { TenantSummary } from "../types";
import { Card, EmptyState } from "./ui";

export default function TenantList({
  tenants,
  selected,
  onSelect,
}: {
  tenants: TenantSummary[];
  selected: string | null;
  onSelect: (tenantId: string) => void;
}) {
  return (
    <Card title="Tenants">
      {tenants.length === 0 ? (
        <EmptyState>No tenants yet — ingest a document below.</EmptyState>
      ) : (
        <ul className="space-y-1">
          {tenants.map((t) => (
            <li key={t.tenant_id}>
              <button
                onClick={() => onSelect(t.tenant_id)}
                className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-sm transition-colors ${
                  selected === t.tenant_id
                    ? "bg-brand-50 text-brand-800"
                    : "text-stone-700 hover:bg-stone-100"
                }`}
              >
                <span className="font-medium">{t.tenant_id}</span>
                <span className="text-[11px] text-stone-500">
                  {t.document_count} docs · {t.user_count} users
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
