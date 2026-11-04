import { Link } from "react-router-dom";
import MarketingNav from "../components/MarketingNav";

const FEATURES = [
  {
    title: "Hybrid search",
    color: "#266a56",
    desc: "Dense and lexical retrieval fused and reranked, so exact codes and loose phrasing both find the right result.",
    icon: (
      <>
        <circle cx="11" cy="11" r="7" />
        <line x1="21" y1="21" x2="16.65" y2="16.65" />
      </>
    ),
  },
  {
    title: "Topic discovery",
    color: "#35816a",
    desc: "Topics are found automatically from your own content — no taxonomy to maintain, soft multi-topic weights per document.",
    icon: (
      <>
        <path d="M12 2a10 10 0 1 0 10 10" />
        <path d="M12 2v10l7 3" />
      </>
    ),
  },
  {
    title: "Personalized feeds",
    color: "#b86228",
    desc: "Interest vectors built from save, click and view events power a no-query feed for every user, from day one.",
    icon: (
      <>
        <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
        <circle cx="12" cy="7" r="4" />
      </>
    ),
  },
  {
    title: "Multi-tenant isolation",
    color: "#964e20",
    desc: "Every index, topic model and user profile is scoped to a tenant_id — structurally, not by convention.",
    icon: (
      <>
        <rect x="3" y="3" width="7" height="7" rx="1" />
        <rect x="14" y="3" width="7" height="7" rx="1" />
        <rect x="3" y="14" width="7" height="7" rx="1" />
        <rect x="14" y="14" width="7" height="7" rx="1" />
      </>
    ),
  },
];

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-stone-50 text-stone-900">
      <MarketingNav />

      {/* Hero */}
      <div className="mx-auto flex max-w-[1280px] flex-wrap items-center gap-12 px-8 py-20 sm:px-16 sm:py-24">
        <div className="min-w-0 flex-1" style={{ flexBasis: 480 }}>
          <div className="mb-5 inline-block rounded border border-stone-200 bg-white px-3 py-1.5 text-xs font-semibold text-brand-700">
            FOR PRODUCT &amp; ENGINEERING TEAMS
          </div>
          <h1 className="mb-5 text-4xl font-semibold leading-[1.1] tracking-tight text-stone-900 sm:text-5xl">
            Search, topics and personalization — one API, dropped into your product
          </h1>
          <p className="mb-8 max-w-xl text-[17px] leading-relaxed text-stone-600">
            Send us your content. We chunk it, embed it, discover its topics and index it — then your
            app calls one endpoint for hybrid search, another for a personalized feed. No ML team
            required.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link
              to="/integration"
              className="rounded-lg bg-brand-600 px-5 py-3 text-sm font-semibold text-white hover:bg-brand-700"
            >
              View integration guide
            </Link>
            <Link
              to="/demo"
              className="rounded-lg border border-stone-300 bg-white px-5 py-3 text-sm font-semibold text-stone-800 hover:bg-stone-100"
            >
              Try the live demo
            </Link>
          </div>
        </div>

        <div className="min-w-0 flex-1 overflow-hidden rounded-lg border border-stone-200 bg-stone-900" style={{ flexBasis: 440 }}>
          <div className="flex items-center gap-2 border-b border-stone-700 px-4 py-3.5">
            <span className="h-2.5 w-2.5 rounded-full bg-stone-600" />
            <span className="h-2.5 w-2.5 rounded-full bg-stone-600" />
            <span className="h-2.5 w-2.5 rounded-full bg-stone-600" />
            <span className="ml-2 font-mono text-xs text-stone-400">ingest.sh</span>
          </div>
          <pre className="whitespace-pre-wrap p-5 font-mono text-[13px] leading-relaxed text-stone-300">
            {`curl -X POST https://api.yourapp.com/ingest \\
  -H "Content-Type: application/json" \\
  -d '{
    "tenant_id": "acme-corp",
    "text": "Full product manual, review, or post...",
    "metadata": { "author_user_id": "u_42" }
  }'

`}
            <span className="text-brand-400">&rarr; chunked, embedded, topic-tagged, indexed in &lt; 5s</span>
          </pre>
        </div>
      </div>

      {/* Features */}
      <div className="mx-auto max-w-[1280px] px-8 pb-24 sm:px-16">
        <h2 className="mb-2 text-2xl font-semibold text-stone-900">
          Everything the backend already does, now callable
        </h2>
        <p className="mb-9 text-sm text-stone-500">
          Built on chunking, embeddings, topic modelling, hybrid retrieval, personalization and
          scoring — each one an API call.
        </p>
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map((f) => (
            <div key={f.title} className="rounded-lg border border-stone-200 bg-white p-5">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={f.color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                {f.icon}
              </svg>
              <h3 className="mb-1.5 mt-3.5 text-[15px] font-semibold text-stone-900">{f.title}</h3>
              <p className="text-[13px] leading-relaxed text-stone-600">{f.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* CTA band */}
      <div className="mx-auto mb-24 max-w-[1280px] px-8 sm:px-16">
        <div className="flex flex-wrap items-center justify-between gap-6 rounded-lg border border-stone-200 bg-white p-10">
          <div className="max-w-xl">
            <h2 className="mb-2 text-xl font-semibold text-stone-900">Three calls to go live</h2>
            <p className="text-sm leading-relaxed text-stone-600">
              Ingest your content once. We handle chunking, embedding and indexing. Your app calls
              /search or /feed — that's the whole integration.
            </p>
          </div>
          <Link
            to="/integration"
            className="whitespace-nowrap rounded-lg bg-stone-900 px-5 py-3 text-sm font-bold text-white hover:bg-stone-800"
          >
            Walk through it &rarr;
          </Link>
        </div>
      </div>

      <div className="border-t border-stone-200 px-8 py-7 text-xs text-stone-400 sm:px-16">
        <div className="mx-auto flex max-w-[1280px] flex-wrap justify-between gap-2">
          <span>
            Semantic Text Intelligence — built on chunking, embeddings, topic modelling, retrieval,
            personalization and scoring.
          </span>
          <span>Docs &middot; API reference &middot; Status</span>
        </div>
      </div>
    </div>
  );
}
