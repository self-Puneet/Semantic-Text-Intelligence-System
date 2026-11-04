import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import DocumentsPanel from "../components/DocumentsPanel";
import EventsPanel from "../components/EventsPanel";
import FeedPanel from "../components/FeedPanel";
import Header from "../components/Header";
import IngestDrawer from "../components/IngestDrawer";
import OverviewPanel from "../components/OverviewPanel";
import SearchPanel from "../components/SearchPanel";
import Tabs from "../components/Tabs";
import TenantList from "../components/TenantList";
import TopicsPanel from "../components/TopicsPanel";
import UserList from "../components/UserList";
import { Card } from "../components/ui";
import type { HealthResponse, TenantSummary, TenantUserSummary } from "../types";

const TABS = [
  { id: "overview", label: "Overview" } as const,
  { id: "feed", label: "Feed" } as const,
  { id: "search", label: "Search" } as const,
  { id: "personalization", label: "Personalization" } as const,
  { id: "documents", label: "Documents" } as const,
  { id: "topics", label: "Topics & groups" } as const,
];
type TabId = (typeof TABS)[number]["id"];

export default function DashboardPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  const [tenants, setTenants] = useState<TenantSummary[]>([]);
  const [selectedTenant, setSelectedTenant] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("overview");

  const [users, setUsers] = useState<TenantUserSummary[]>([]);
  const [selectedUser, setSelectedUser] = useState<string | null>(null);

  const [onlySelectedAuthor, setOnlySelectedAuthor] = useState(false);
  const [eventDocId, setEventDocId] = useState("");
  const [refreshToken, setRefreshToken] = useState(0);
  const bump = () => setRefreshToken((t) => t + 1);

  const refreshTenants = useCallback(async () => {
    try {
      const data = await api.listTenants();
      setTenants(data);
      setApiOnline(true);
    } catch {
      setApiOnline(false);
    }
  }, []);

  const refreshUsers = useCallback(async (tenantId: string) => {
    try {
      setUsers(await api.listUsers(tenantId));
    } catch {
      setUsers([]);
    }
  }, []);

  useEffect(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setApiOnline(true);
      })
      .catch(() => setApiOnline(false));
    refreshTenants();
  }, [refreshTenants]);

  useEffect(() => {
    if (selectedTenant) refreshUsers(selectedTenant);
  }, [selectedTenant, refreshToken, refreshUsers]);

  function selectTenant(tenantId: string) {
    setSelectedTenant(tenantId);
    setSelectedUser(null);
    setOnlySelectedAuthor(false);
    setActiveTab("overview");
  }

  function selectUser(userId: string) {
    setSelectedUser((current) => (current === userId ? null : userId));
    setOnlySelectedAuthor(false);
  }

  function pickDocument(docId: string) {
    setEventDocId(docId);
    setActiveTab("personalization");
  }

  const selectedTenantSummary = tenants.find((t) => t.tenant_id === selectedTenant) ?? null;
  const selectedUserSummary = users.find((u) => u.user_id === selectedUser) ?? null;

  function afterMutation() {
    bump();
    refreshTenants();
  }

  return (
    <div className="min-h-screen bg-stone-50">
      <Header health={health} apiOnline={apiOnline} onReconnect={refreshTenants} />

      <div className="mx-auto grid max-w-[1400px] grid-cols-1 gap-5 px-5 py-5 lg:grid-cols-[260px_1fr]">
        <aside className="space-y-5 lg:sticky lg:top-5 lg:self-start">
          <TenantList tenants={tenants} selected={selectedTenant} onSelect={selectTenant} />
          <UserList users={users} selected={selectedUser} onSelect={selectUser} tenant={selectedTenant} />
          <IngestDrawer defaultTenantId={selectedTenant ?? ""} onIngested={afterMutation} />
        </aside>

        <main>
          {!selectedTenant ? (
            <Card>
              <p className="text-sm text-stone-500">
                Pick a tenant on the left to explore its documents, users and feeds. Each tenant is a
                fully isolated platform customer — nothing here ever crosses between them.
              </p>
            </Card>
          ) : (
            <>
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-lg font-semibold text-stone-900">{selectedTenant}</h2>
                {selectedUser && (
                  <div className="flex items-center gap-2 rounded-full border border-clay-200 bg-clay-50 py-1 pl-3 pr-1 text-xs">
                    <span className="text-stone-500">
                      Viewing as{" "}
                      <span className="font-semibold text-clay-700">
                        {selectedUserSummary?.display_name ?? selectedUser}
                      </span>
                    </span>
                    <button
                      onClick={() => setSelectedUser(null)}
                      className="rounded-full px-2 py-0.5 text-stone-500 hover:bg-stone-200 hover:text-stone-800"
                    >
                      Clear
                    </button>
                  </div>
                )}
              </div>

              <Tabs tabs={TABS} active={activeTab} onChange={setActiveTab} />

              <div className="pt-5">
                {activeTab === "overview" && (
                  <OverviewPanel tenant={selectedTenant} summary={selectedTenantSummary} users={users} />
                )}
                {activeTab === "feed" && (
                  <FeedPanel
                    tenant={selectedTenant}
                    user={selectedUser}
                    refreshToken={refreshToken}
                    onPickDocument={pickDocument}
                  />
                )}
                {activeTab === "search" && (
                  <SearchPanel tenant={selectedTenant} user={selectedUser} onPickDocument={pickDocument} />
                )}
                {activeTab === "personalization" && (
                  <EventsPanel
                    tenant={selectedTenant}
                    user={selectedUser}
                    onSelectUser={(u) => setSelectedUser(u)}
                    onMutated={afterMutation}
                    docId={eventDocId}
                    onDocIdChange={setEventDocId}
                  />
                )}
                {activeTab === "documents" && (
                  <DocumentsPanel
                    tenant={selectedTenant}
                    selectedUser={selectedUser}
                    onlySelectedAuthor={onlySelectedAuthor}
                    onToggleOnlySelectedAuthor={setOnlySelectedAuthor}
                    onMutated={afterMutation}
                    refreshToken={refreshToken}
                    onPickDocument={pickDocument}
                  />
                )}
                {activeTab === "topics" && <TopicsPanel tenant={selectedTenant} refreshToken={refreshToken} />}
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
