import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { Topic } from "../types";
import { Badge, Card, EmptyState, Spinner } from "./ui";

export default function TopicsPanel({ tenant, refreshToken }: { tenant: string; refreshToken: number }) {
  const [topics, setTopics] = useState<Topic[]>([]);
  const [groupSizes, setGroupSizes] = useState<Record<string, number>>({});
  const [loading, setLoading] = useState(false);

  const load = useCallback(() => {
    setLoading(true);
    Promise.all([api.listTopics(tenant), api.topicGroups(tenant)])
      .then(([topicList, groups]) => {
        setTopics(topicList);
        setGroupSizes(Object.fromEntries(Object.entries(groups.groups).map(([k, v]) => [k, v.length])));
      })
      .finally(() => setLoading(false));
  }, [tenant]);

  useEffect(() => {
    load();
  }, [load, refreshToken]);

  return (
    <Card title="Topics & groups">
      {loading ? (
        <div className="flex items-center gap-2 py-3 text-sm text-stone-500">
          <Spinner /> Loading…
        </div>
      ) : topics.length === 0 ? (
        <EmptyState>No topics yet — click "Refit topics" in the Documents panel.</EmptyState>
      ) : (
        <div className="max-h-[420px] space-y-2 overflow-y-auto scroll-thin pr-1">
          {topics.map((t) => (
            <div key={t.topic_id} className="rounded-lg border border-stone-200 bg-stone-50 p-2.5">
              <div className="flex items-center gap-2 text-[11px] text-stone-500">
                <Badge>{t.topic_id}</Badge>
                <span>{t.size} sentence(s)</span>
              </div>
              <p className="mt-1 text-sm text-stone-800">{t.label || t.keywords.join(", ")}</p>
              <p className="mt-0.5 text-[11px] text-stone-400">
                in group: {groupSizes[t.topic_id] ?? 0} doc(s)
              </p>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}
