import { useState } from "react";
import { Link } from "react-router-dom";
import MarketingNav from "../components/MarketingNav";

const STEPS = [
  {
    n: 1,
    title: "Ingest",
    desc: "POST a document — a review, a post, an article, a PDF's text — with a tenant_id and optional author metadata.",
    code: "POST /ingest",
    codeColor: "text-brand-700",
  },
  {
    n: 2,
    title: "We do the work",
    desc: "Chunked, embedded, topic-tagged and indexed automatically — dense + lexical, ready to query in seconds.",
    code: "async, < 5s",
    codeColor: "text-clay-700",
  },
  {
    n: 3,
    title: "Query",
    desc: "Call /search for hybrid retrieval, or /feed for a no-query personalized feed for a given user.",
    code: "POST /search · GET /feed",
    codeColor: "text-brand-700",
  },
];

const SNIPPETS: Record<string, { label: string; code: string }> = {
  curl: {
    label: "curl",
    code: `curl -X POST https://api.yourapp.com/search \\
  -H "Content-Type: application/json" \\
  -d '{
    "tenant_id": "acme-corp",
    "query": "wireless keyboard battery life",
    "user_id": "u_42",
    "top_k": 10
  }'`,
  },
  js: {
    label: "JavaScript",
    code: `const res = await fetch("https://api.yourapp.com/search", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    tenant_id: "acme-corp",
    query: searchInput.value,
    user_id: currentUser.id,
    top_k: 10,
  }),
});
const { results } = await res.json();
renderResults(results);`,
  },
  python: {
    label: "Python",
    code: `import requests

res = requests.post(
    "https://api.yourapp.com/search",
    json={
        "tenant_id": "acme-corp",
        "query": query_text,
        "user_id": current_user.id,
        "top_k": 10,
    },
)
results = res.json()["results"]`,
  },
};

export default function IntegrationPage() {
  const [tab, setTab] = useState<keyof typeof SNIPPETS>("curl");

  return (
    <div className="min-h-screen bg-stone-50 text-stone-900">
      <MarketingNav />

      <div className="mx-auto max-w-[1280px] px-8 py-16 sm:px-16">
        <Link to="/" className="text-[13px] text-stone-500 hover:text-stone-800">
          &larr; Back to overview
        </Link>

        <h1 className="mb-2.5 mt-5 text-3xl font-semibold tracking-tight text-stone-900 sm:text-4xl">
          Integrate in three calls
        </h1>
        <p className="mb-14 max-w-2xl text-[15px] leading-relaxed text-stone-600">
          No pipeline to build. Send content once; query it forever. Every call is scoped to your
          tenant_id, so your customers' data never mixes with anyone else's.
        </p>

        {/* 3-step flow */}
        <div className="mb-14 flex flex-col gap-0 sm:flex-row sm:items-stretch">
          {STEPS.map((s, i) => (
            <div key={s.n} className="flex flex-1 items-stretch">
              <div
                className={`flex-1 border border-stone-200 bg-white p-6 ${
                  i === 0 ? "sm:rounded-l-lg" : i === STEPS.length - 1 ? "sm:rounded-r-lg sm:border-l-0" : "sm:border-l-0"
                }`}
              >
                <div className="mb-4 flex h-8 w-8 items-center justify-center rounded-lg bg-brand-50 text-[13px] font-bold text-brand-700">
                  {s.n}
                </div>
                <h3 className="mb-2 text-[15px] font-semibold text-stone-900">{s.title}</h3>
                <p className="mb-3 text-[13px] leading-relaxed text-stone-600">{s.desc}</p>
                <code className={`rounded bg-stone-100 px-2 py-1 font-mono text-[11.5px] ${s.codeColor}`}>
                  {s.code}
                </code>
              </div>
              {i < STEPS.length - 1 && (
                <div className="hidden items-center px-1 sm:flex">
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#d6d3d1" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                    <line x1="5" y1="12" x2="19" y2="12" />
                    <polyline points="12 5 19 12 12 19" />
                  </svg>
                </div>
              )}
            </div>
          ))}
        </div>

        {/* code tabs */}
        <h2 className="mb-4 text-lg font-semibold text-stone-900">Calling it from your app</h2>
        <div className="mb-10 overflow-hidden rounded-lg border border-stone-200 bg-stone-900">
          <div className="flex gap-1 border-b border-stone-700 px-2">
            {(Object.keys(SNIPPETS) as (keyof typeof SNIPPETS)[]).map((key) => (
              <button
                key={key}
                onClick={() => setTab(key)}
                className={`border-b-2 px-4 py-2.5 text-[13px] font-semibold transition-colors ${
                  tab === key ? "border-brand-500 text-stone-100" : "border-transparent text-stone-500 hover:text-stone-300"
                }`}
              >
                {SNIPPETS[key].label}
              </button>
            ))}
          </div>
          <pre className="overflow-x-auto whitespace-pre-wrap p-6 font-mono text-[13px] leading-relaxed text-stone-300">
            {SNIPPETS[tab].code}
          </pre>
        </div>

        {/* callout */}
        <div className="rounded-lg border border-stone-200 border-l-[3px] border-l-brand-600 bg-white p-6">
          <h3 className="mb-2 text-sm font-semibold text-stone-900">Multi-tenant by design, not by convention</h3>
          <p className="max-w-2xl text-[13px] leading-relaxed text-stone-600">
            Every call carries a <code className="font-mono text-brand-700">tenant_id</code>. Each tenant
            gets its own index, topic model and user-profile store — there is no code path that can read
            across tenants. One user's content can still appear in another user's feed, but only within
            the same tenant.
          </p>
        </div>

        <div className="mt-10 flex flex-wrap items-center justify-between gap-4 rounded-lg border border-stone-200 bg-white p-6">
          <div>
            <h3 className="mb-1 text-sm font-semibold text-stone-900">Want to see it running first?</h3>
            <p className="text-[13px] text-stone-600">
              Upload a document and watch it land in other readers' feeds, then search for it.
            </p>
          </div>
          <Link
            to="/demo"
            className="whitespace-nowrap rounded-lg bg-brand-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-brand-700"
          >
            Open the demo &rarr;
          </Link>
        </div>
      </div>
    </div>
  );
}
