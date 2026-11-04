import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type { DocumentSummary, TenantSummary, TenantUserSummary, Topic } from "../types";
import { Card, EmptyState, Spinner } from "./ui";

const LENGTH_BUCKETS = [
  { key: "tiny", label: "Tiny (<32 tok)", max: 32, color: "#8bbfae" },
  { key: "short", label: "Short (<128 tok)", max: 128, color: "#35816a" },
  { key: "medium", label: "Medium (<512 tok)", max: 512, color: "#e49f69" },
  { key: "long", label: "Long (>=512 tok)", max: Infinity, color: "#b86228" },
];

const TOOLTIP_STYLE = {
  background: "#ffffff",
  border: "1px solid #e7e5e4",
  borderRadius: 8,
  fontSize: 12,
  color: "#292524",
};

function StatTile({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-xl border border-stone-200 bg-white px-4 py-3">
      <div className="text-2xl font-semibold tabular-nums text-stone-900">{value.toLocaleString()}</div>
      <div className="mt-0.5 text-xs text-stone-500">{label}</div>
    </div>
  );
}

export default function OverviewPanel({
  tenant,
  summary,
  users,
}: {
  tenant: string;
  summary: TenantSummary | null;
  users: TenantUserSummary[];
}) {
  const [docs, setDocs] = useState<DocumentSummary[] | null>(null);
  const [topics, setTopics] = useState<Topic[] | null>(null);

  useEffect(() => {
    setDocs(null);
    setTopics(null);
    api
      .listDocuments(tenant, { limit: 300 })
      .then(setDocs)
      .catch(() => setDocs([]));
    api
      .listTopics(tenant)
      .then(setTopics)
      .catch(() => setTopics([]));
  }, [tenant]);

  const lengthHistogram = useMemo(() => {
    if (!docs) return [];
    const counts = LENGTH_BUCKETS.map((b) => ({ ...b, count: 0 }));
    for (const d of docs) {
      const bucket = counts.find((b) => d.token_count < b.max) ?? counts[counts.length - 1];
      bucket.count += 1;
    }
    return counts;
  }, [docs]);

  const topUsers = useMemo(
    () =>
      [...users]
        .sort((a, b) => b.authored_document_count - a.authored_document_count)
        .slice(0, 8)
        .map((u) => ({ name: u.display_name.replace(/ Reader| Shopper| Buyer/, ""), uploads: u.authored_document_count })),
    [users],
  );

  const topTopics = useMemo(
    () =>
      topics
        ? [...topics]
            .sort((a, b) => b.size - a.size)
            .slice(0, 8)
            .map((t) => ({ name: t.label || t.topic_id, size: t.size }))
        : [],
    [topics],
  );

  const engagement = useMemo(
    () =>
      [...users]
        .sort((a, b) => b.total_positive_mass - a.total_positive_mass)
        .slice(0, 8)
        .map((u) => ({
          name: u.display_name.replace(/ Reader| Shopper| Buyer/, ""),
          signal: Math.round(u.total_positive_mass * 10) / 10,
        })),
    [users],
  );

  const totalDocsSampled = docs?.length ?? 0;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatTile label="Documents" value={summary?.document_count ?? 0} />
        <StatTile label="Chunks" value={summary?.chunk_count ?? 0} />
        <StatTile label="Topics" value={summary?.topic_count ?? 0} />
        <StatTile label="Users" value={summary?.user_count ?? 0} />
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <Card title="Document length mix" aside={<span className="text-[11px] normal-case text-stone-500">sample of {totalDocsSampled}</span>}>
          {!docs ? (
            <div className="flex h-56 items-center justify-center text-stone-400">
              <Spinner />
            </div>
          ) : docs.length === 0 ? (
            <EmptyState>No documents yet.</EmptyState>
          ) : (
            <div className="flex items-center gap-4">
              <ResponsiveContainer width="55%" height={200}>
                <PieChart>
                  <Pie
                    data={lengthHistogram}
                    dataKey="count"
                    nameKey="label"
                    innerRadius={50}
                    outerRadius={85}
                    paddingAngle={2}
                  >
                    {lengthHistogram.map((b) => (
                      <Cell key={b.key} fill={b.color} stroke="none" />
                    ))}
                  </Pie>
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                </PieChart>
              </ResponsiveContainer>
              <div className="space-y-2 text-xs">
                {lengthHistogram.map((b) => (
                  <div key={b.key} className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ background: b.color }} />
                    <span className="text-stone-500">{b.label}</span>
                    <span className="ml-auto font-medium text-stone-800">{b.count}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </Card>

        <Card title="Uploads by user" aside={<span className="text-[11px] normal-case text-stone-500">top 8</span>}>
          {users.length === 0 ? (
            <EmptyState>No users yet.</EmptyState>
          ) : (
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={topUsers} layout="vertical" margin={{ left: 8, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e7e5e4" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#a8a29e", fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={110}
                  tick={{ fill: "#57534e", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "#f5f5f4" }} />
                <Bar dataKey="uploads" fill="#266a56" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <Card title="Largest topics" aside={<span className="text-[11px] normal-case text-stone-500">by sentence count</span>}>
          {!topics ? (
            <div className="flex h-56 items-center justify-center text-stone-400">
              <Spinner />
            </div>
          ) : topics.length === 0 ? (
            <EmptyState>No topics yet — refit topics from the Documents tab.</EmptyState>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={topTopics} margin={{ left: -16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e7e5e4" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: "#57534e", fontSize: 10 }}
                  axisLine={false}
                  tickLine={false}
                  interval={0}
                  angle={-20}
                  textAnchor="end"
                  height={50}
                />
                <YAxis tick={{ fill: "#a8a29e", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "#f5f5f4" }} />
                <Bar dataKey="size" fill="#35816a" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </Card>

        <Card title="User engagement" aside={<span className="text-[11px] normal-case text-stone-500">total positive signal</span>}>
          {users.length === 0 ? (
            <EmptyState>No users yet.</EmptyState>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={engagement} margin={{ left: -16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e7e5e4" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: "#57534e", fontSize: 10 }}
                  axisLine={false}
                  tickLine={false}
                  interval={0}
                  angle={-20}
                  textAnchor="end"
                  height={50}
                />
                <YAxis tick={{ fill: "#a8a29e", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: "#f5f5f4" }} />
                <Bar dataKey="signal" fill="#b86228" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </Card>
      </div>
    </div>
  );
}
