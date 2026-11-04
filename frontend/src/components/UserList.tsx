import type { TenantUserSummary } from "../types";
import { Card, EmptyState } from "./ui";

export default function UserList({
  users,
  selected,
  onSelect,
  tenant,
}: {
  users: TenantUserSummary[];
  selected: string | null;
  onSelect: (userId: string) => void;
  tenant: string | null;
}) {
  return (
    <Card title="Users in this tenant">
      {!tenant ? (
        <EmptyState>Select a tenant.</EmptyState>
      ) : users.length === 0 ? (
        <EmptyState>No users yet.</EmptyState>
      ) : (
        <ul className="max-h-[420px] space-y-1 overflow-y-auto scroll-thin">
          {users.map((u) => (
            <li key={u.user_id}>
              <button
                onClick={() => onSelect(u.user_id)}
                className={`w-full rounded-lg px-2.5 py-1.5 text-left transition-colors ${
                  selected === u.user_id
                    ? "bg-clay-50 outline outline-1 outline-clay-400"
                    : "hover:bg-stone-100"
                }`}
              >
                <div className="text-xs font-medium text-stone-900">{u.display_name}</div>
                <div className="text-[10.5px] text-stone-500">
                  {u.authored_document_count} uploads · {u.interest_count} interests
                </div>
              </button>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
