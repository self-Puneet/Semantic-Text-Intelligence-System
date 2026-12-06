import { useEffect, useState } from "react";
import { get, login, type User } from "../api";
import { Chip, ErrorBox } from "../ui";

type Acc = { username: string; display_name: string; role: string; persona: string };

export default function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [demo, setDemo] = useState<{ password: string; accounts: Acc[] } | null>(null);

  useEffect(() => {
    get("/auth/demo-accounts").then((d) => d.enabled && setDemo(d)).catch(() => {});
  }, []);

  async function submit(u: string, p: string) {
    setBusy(true);
    setErr("");
    try {
      onLogin(await login(u, p));
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid min-h-full place-items-center px-4 py-10">
      <div className="w-full max-w-md">
        <div className="mb-6 text-center">
          <div className="mx-auto mb-3 grid h-12 w-12 place-items-center rounded-2xl bg-brand-600 text-xl font-bold text-white">S</div>
          <h1 className="text-2xl font-semibold">Semantic Text Intelligence</h1>
          <p className="mt-1 text-sm text-stone-500">Search, recommendations and topic discovery over your content.</p>
        </div>
        <form onSubmit={(e) => { e.preventDefault(); submit(username, password); }}
          className="space-y-3 rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
          <input autoFocus value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Username"
            className="w-full rounded-lg border border-stone-300 px-3 py-2 text-sm outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-100" />
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password"
            className="w-full rounded-lg border border-stone-300 px-3 py-2 text-sm outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-100" />
          {err && <ErrorBox>{err}</ErrorBox>}
          <button disabled={busy || !username || !password}
            className="w-full rounded-lg bg-brand-600 py-2 text-sm font-medium text-white hover:bg-brand-700 disabled:bg-stone-300">
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>

        {demo && (
          <div className="mt-5">
            <p className="mb-2 text-center text-xs font-medium uppercase tracking-wide text-stone-400">Demo accounts — click to sign in</p>
            <div className="grid grid-cols-2 gap-2">
              {demo.accounts.map((a) => (
                <button key={a.username} onClick={() => submit(a.username, demo.password)}
                  className="rounded-xl border border-stone-200 bg-white p-2.5 text-left text-sm hover:border-brand-300 hover:bg-brand-50/40">
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-medium">{a.display_name}</span>
                    {a.role === "admin" && <Chip tone="clay">admin</Chip>}
                  </div>
                  <div className="text-xs text-stone-500">{a.persona}</div>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
