import { useEffect, useState } from "react";
import { getSession, logout, setLogoutHandler, type User } from "./api";
import Login from "./views/Login";
import Search from "./views/Search";
import Feed from "./views/Feed";
import AddContent from "./views/AddContent";
import Topics from "./views/Topics";
import Insights from "./views/Insights";
import DocModal from "./views/DocModal";

const TABS = [
  { id: "search", label: "Search" },
  { id: "feed", label: "For you" },
  { id: "add", label: "Add content" },
  { id: "topics", label: "Topics" },
  { id: "insights", label: "Insights" },
] as const;
type Tab = (typeof TABS)[number]["id"];

export default function App() {
  const [user, setUser] = useState<User | null>(getSession()?.user ?? null);
  const [tab, setTab] = useState<Tab>("search");
  const [query, setQuery] = useState("");
  const [openDoc, setOpenDoc] = useState<string | null>(null);

  useEffect(() => setLogoutHandler(() => setUser(null)), []);

  if (!user) return <Login onLogin={setUser} />;

  const goSearch = (q: string) => {
    setQuery(q);
    setTab("search");
  };

  return (
    <div className="min-h-full">
      <header className="sticky top-0 z-20 border-b border-stone-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-5xl items-center gap-6 px-4 py-2.5">
          <div className="flex items-center gap-2 font-semibold text-stone-900">
            <span className="grid h-7 w-7 place-items-center rounded-lg bg-brand-600 text-white text-sm">S</span>
            <span className="hidden sm:inline">Semantic Text Intelligence</span>
          </div>
          <nav className="flex flex-1 gap-1">
            {TABS.map((t) => (
              <button key={t.id} onClick={() => setTab(t.id)}
                className={`rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${tab === t.id ? "bg-brand-50 text-brand-700" : "text-stone-600 hover:bg-stone-100"}`}>
                {t.label}
              </button>
            ))}
          </nav>
          <div className="flex items-center gap-3 text-sm">
            <div className="text-right leading-tight">
              <div className="font-medium text-stone-800">{user.display_name}</div>
              <div className="text-xs text-stone-500">{user.role === "admin" ? "Admin" : user.persona}</div>
            </div>
            <button onClick={async () => { await logout(); setUser(null); }}
              className="rounded-lg px-2 py-1 text-stone-500 ring-1 ring-stone-200 hover:bg-stone-50">Sign out</button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 py-6">
        {tab === "search" && <Search user={user} initialQuery={query} onOpen={setOpenDoc} />}
        {tab === "feed" && <Feed onOpen={setOpenDoc} />}
        {tab === "add" && <AddContent user={user} onSearch={goSearch} onOpen={setOpenDoc} />}
        {tab === "topics" && <Topics onOpen={setOpenDoc} />}
        {tab === "insights" && <Insights user={user} />}
      </main>
      {openDoc && <DocModal id={openDoc} user={user} onClose={() => setOpenDoc(null)} onOpen={setOpenDoc} />}
    </div>
  );
}
