import { useEffect, useState } from "react";
import { api, ApiError } from "../api";
import { EVENT_TYPES, type EventType, type UserProfile } from "../types";
import { Badge, Button, Card, EmptyState, Input, Select } from "./ui";

export default function EventsPanel({
  tenant,
  user,
  onSelectUser,
  onMutated,
  docId,
  onDocIdChange,
}: {
  tenant: string;
  user: string | null;
  onSelectUser: (userId: string) => void;
  onMutated: () => void;
  docId: string;
  onDocIdChange: (id: string) => void;
}) {
  const [userId, setUserId] = useState(user ?? "");
  const [eventType, setEventType] = useState<EventType>("save");
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    setUserId(user ?? "");
    if (user) loadProfile(user);
    else setProfile(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user, tenant]);

  async function loadProfile(uid: string) {
    if (!uid) return;
    try {
      setProfile(await api.getProfile(tenant, uid));
    } catch {
      setProfile(null);
    }
  }

  async function recordEvent() {
    if (!userId || !docId) {
      setMessage("User id and document id are both required.");
      return;
    }
    setMessage(null);
    try {
      await api.recordEvent(tenant, userId, eventType, docId);
      await loadProfile(userId);
      onMutated();
      if (userId !== user) onSelectUser(userId);
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : "Failed to record event");
    }
  }

  async function deleteUser() {
    if (!userId) return;
    await api.deleteUser(tenant, userId);
    setProfile(null);
    setMessage(`Deleted ${userId}.`);
    onMutated();
  }

  const sortedAffinity = profile
    ? Object.entries(profile.topic_affinity).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <Card title="Personalization — simulate events">
      <div className="space-y-2">
        <div className="flex gap-2">
          <Input placeholder="user id" value={userId} onChange={(e) => setUserId(e.target.value)} />
          <Select value={eventType} onChange={(e) => setEventType(e.target.value as EventType)}>
            {EVENT_TYPES.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </Select>
        </div>
        <div className="flex gap-2">
          <Input
            placeholder="document id (click a result or doc below)"
            value={docId}
            onChange={(e) => onDocIdChange(e.target.value)}
          />
          <Button onClick={recordEvent}>Record</Button>
        </div>
        <div className="flex gap-2">
          <Button variant="secondary" size="sm" onClick={() => loadProfile(userId)}>
            Load profile
          </Button>
          <Button variant="danger" size="sm" onClick={deleteUser}>
            Delete user
          </Button>
        </div>
        {message && <p className="text-xs text-stone-500">{message}</p>}
      </div>

      <div className="mt-3">
        {!profile ? (
          <EmptyState>Enter a user id and load their profile.</EmptyState>
        ) : (
          <>
            <div className="flex flex-wrap gap-2">
              <Badge>{profile.interests.length} interest vector(s)</Badge>
              <Badge>{Object.keys(profile.topic_affinity).length} topic affinities</Badge>
            </div>
            <p className="mt-1.5 text-xs text-stone-500">
              total positive signal: {profile.total_positive_mass.toFixed(2)}
            </p>
            {sortedAffinity.length > 0 && (
              <div className="mt-2 flex max-h-40 flex-wrap gap-1.5 overflow-y-auto scroll-thin pr-1">
                {sortedAffinity.map(([k, v]) => (
                  <span
                    key={k}
                    className="rounded-full border border-stone-300 px-2 py-0.5 text-[11px] text-stone-500"
                  >
                    {k}: {v.toFixed(2)}
                  </span>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </Card>
  );
}
