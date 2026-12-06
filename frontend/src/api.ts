// Tiny API client: JWT in localStorage, one transparent refresh on 401.
export type User = { user_id: string; username: string; display_name: string; role: "admin" | "member"; persona?: string; tenant_id: string };
type Session = { access: string; refresh: string; user: User };

const KEY = "sti.session";
let session: Session | null = JSON.parse(localStorage.getItem(KEY) || "null");
let onLogout: () => void = () => {};

export const getSession = () => session;
export const setLogoutHandler = (f: () => void) => (onLogout = f);

function save(s: Session | null) {
  session = s;
  if (s) localStorage.setItem(KEY, JSON.stringify(s));
  else localStorage.removeItem(KEY);
}

export class ApiError extends Error {
  status: number;
  code?: string;
  constructor(status: number, message: string, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function raw(path: string, init: RequestInit = {}, token?: string) {
  const headers: Record<string, string> = { ...(init.headers as any) };
  if (!(init.body instanceof FormData) && init.body) headers["Content-Type"] = "application/json";
  if (token) headers["Authorization"] = `Bearer ${token}`;
  return fetch(`/api${path}`, { ...init, headers });
}

async function parse(r: Response) {
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(r.status, typeof body.detail === "string" ? body.detail : "Request failed", body.code);
  return body;
}

async function tryRefresh(): Promise<boolean> {
  if (!session) return false;
  const r = await raw("/auth/refresh", { method: "POST", body: JSON.stringify({ refresh_token: session.refresh }) });
  if (!r.ok) return false;
  const b = await r.json();
  save({ access: b.access_token, refresh: b.refresh_token, user: b.user });
  return true;
}

export async function call(path: string, init: RequestInit = {}) {
  let r = await raw(path, init, session?.access);
  if (r.status === 401 && session && (await tryRefresh())) r = await raw(path, init, session?.access);
  if (r.status === 401) {
    save(null);
    onLogout();
  }
  return parse(r);
}

export const get = (p: string) => call(p);
export const post = (p: string, body?: unknown) => call(p, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });
export const del = (p: string) => call(p, { method: "DELETE" });

export async function login(username: string, password: string): Promise<User> {
  const r = await raw("/auth/login", { method: "POST", body: JSON.stringify({ username, password }) });
  const b = await parse(r);
  save({ access: b.access_token, refresh: b.refresh_token, user: b.user });
  return b.user;
}

export async function logout() {
  if (session) await raw("/auth/logout", { method: "POST", body: JSON.stringify({ refresh_token: session.refresh }) }).catch(() => {});
  save(null);
}
