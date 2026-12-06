import { useEffect, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { get, post, type User } from "../api";
import { Btn, Card, Spinner } from "../ui";

const COLORS = ["#266a56", "#b86228", "#2c6fbb", "#8e44ad", "#c0392b"];

function LogChart({ title, data, xKey, lines, xLabel, yLabel }: { title: string; data: any[]; xKey: string; lines: { key: string; name: string }[]; xLabel: string; yLabel: string }) {
  return (
    <Card className="p-3">
      <div className="mb-1 text-sm font-semibold">{title}</div>
      <div className="h-56">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ left: 0, right: 8, top: 4, bottom: 16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e7e5e4" />
            <XAxis dataKey={xKey} scale="log" type="number" domain={["dataMin", "dataMax"]} tick={{ fontSize: 11 }} label={{ value: xLabel, position: "insideBottom", offset: -8, fontSize: 11 }} />
            <YAxis scale="log" domain={["auto", "auto"]} allowDataOverflow tick={{ fontSize: 11 }} width={44} label={{ value: yLabel, angle: -90, position: "insideLeft", fontSize: 11 }} />
            <Tooltip />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            {lines.map((l, i) => <Line key={l.key} type="monotone" dataKey={l.key} name={l.name} stroke={COLORS[i % COLORS.length]} dot={{ r: 2 }} connectNulls />)}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}

const pct = (v?: number) => (v === undefined ? "–" : `${(v * 100).toFixed(1)}%`);

export default function Insights({ user }: { user: User }) {
  const [ov, setOv] = useState<any>(null);
  const [ev, setEv] = useState<any>(null);
  const [sc, setSc] = useState<any>(null);
  const load = () => get("/insights/overview").then(setOv);
  useEffect(() => {
    load();
    get("/insights/analysis/evaluation").then(setEv).catch(() => {});
    get("/insights/analysis/scaling").then(setSc).catch(() => {});
  }, []);
  if (!ov) return <Spinner />;
  const s = ov.stats;
  const tiles: [string, string | number][] = [
    ["Documents", s.documents], ["Chunks", s.chunks], ["Sentences", s.sentences], ["Topics", s.topics], ["Themes", s.themes],
    ["Duplicates linked", s.duplicates_linked], ["Outliers", s.outlier_documents], ["Users with profile", s.users_with_profiles],
  ];
  const ki = ev?.E1_E4_retrieval?.known_item;
  const tq = ev?.E3_topics;
  const pz = ev?.E6_personalization;
  const lat = ev?.E8_latency;

  const real = (sc?.real ?? []).map((r: any) => ({
    chunks: r.chunks, docs: r.n_docs, exact: r.exact.p50, hnsw: r.hnsw.p50, pgvector: r.pgvector.p50, bm25: r.bm25.p50,
    e2e: r.e2e_norerank.p50, e2e_rr: r.e2e_rerank.p50, ingest_s: r.ingest_seconds_total, pg_mb: r.pg.database_bytes / 2 ** 20,
  }));
  const synth = (sc?.synthetic?.sizes ?? []).map((r: any) => ({ size: r.size, exact: r.exact.p50, hnsw: r.hnsw.p50, build: r.hnsw_build_seconds }));
  const pgs = sc?.synthetic?.pg_synth ?? [];
  const synthJoined = synth.map((r: any) => ({ ...r, pgvector: pgs.find((p: any) => p.size === r.size)?.ef128?.p50 }));

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {tiles.map(([k, v]) => (
          <Card key={k} className="p-3"><div className="text-2xl font-semibold tabular-nums">{Number(v).toLocaleString()}</div><div className="text-xs text-stone-500">{k}</div></Card>
        ))}
      </div>
      <Card className="p-4 text-sm text-stone-600">
        <b>System:</b> {s.embedding_model} · dense backend {s.dense_backend} · reranker {s.reranker ?? "off"} · topic version {s.topic_version} · stored in PostgreSQL + pgvector
        {user.role === "admin" && (
          <div className="mt-3 flex items-center gap-3">
            <Btn kind="ghost" onClick={async () => { await post("/admin/refit"); setTimeout(load, 2000); }}>Refit topics</Btn>
            <span className="text-xs text-stone-400">Re-discovers topics from all content (runs in the background; takes ~1–2 min).</span>
          </div>
        )}
      </Card>

      {ki && (
        <section className="space-y-2">
          <h2 className="font-semibold">Search quality <span className="text-xs font-normal text-stone-400">— find-the-document tests on the live index</span></h2>
          <Card className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-stone-50 text-xs text-stone-500"><tr>
                <th className="p-2 text-left">Method</th><th>title→doc R@1</th><th>sentence→doc R@1</th><th>passage→article R@1</th><th>sentence MRR@10</th></tr></thead>
              <tbody>
                {Object.entries(ki).map(([m, r]: any) => (
                  <tr key={m} className="border-t border-stone-100 text-center">
                    <td className="p-2 text-left font-medium">{m}</td><td>{pct(r.title?.["recall@1"])}</td><td>{pct(r.abstract_sentence?.["recall@1"])}</td>
                    <td>{pct(r.wiki_passage?.["recall@1"])}</td><td>{r.abstract_sentence?.["mrr@10"]?.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        </section>
      )}

      {(tq || pz || lat) && (
        <div className="grid gap-3 sm:grid-cols-3">
          {tq && <Card className="p-4 text-sm"><div className="font-semibold">Topic discovery</div>
            <div className="mt-1 text-stone-600">NMI vs gold areas <b>{tq.leaf.NMI}</b> · purity <b>{pct(tq.leaf.purity)}</b></div>
            <div className="text-stone-600">cross-field docs span <b>{tq.mean_effective_topics.cross_listed_docs}</b> topics vs <b>{tq.mean_effective_topics.single_area_docs}</b> for single-field</div></Card>}
          {pz && <Card className="p-4 text-sm"><div className="font-semibold">Personalised feed (precision@10)</div>
            <div className="mt-1 text-stone-600">personalised <b>{pct(pz.feed.mean_precision)}</b> · popularity {pct(pz.feed.mean_popularity)} · random {pct(pz.feed.mean_random)}</div></Card>}
          {lat && <Card className="p-4 text-sm"><div className="font-semibold">Search latency</div>
            <div className="mt-1 text-stone-600">p50 <b>{lat.total?.p50} ms</b> · p95 <b>{lat.total?.p95} ms</b> (with cross-encoder re-rank)</div></Card>}
        </div>
      )}

      {sc && (
        <section className="space-y-3">
          <h2 className="font-semibold">Scaling curves <span className="text-xs font-normal text-stone-400">— measured as the index grows (log–log); see docs/04 for fits and extrapolation</span></h2>
          <div className="grid gap-3 md:grid-cols-2">
            <LogChart title="Query latency vs chunks (real data)" data={real} xKey="chunks" xLabel="chunks in index" yLabel="ms (p50)"
              lines={[{ key: "exact", name: "exact scan" }, { key: "hnsw", name: "HNSW" }, { key: "pgvector", name: "pgvector" }, { key: "bm25", name: "BM25" }]} />
            <LogChart title="End-to-end search latency" data={real} xKey="chunks" xLabel="chunks in index" yLabel="ms (p50)"
              lines={[{ key: "e2e", name: "no re-rank" }, { key: "e2e_rr", name: "with cross-encoder" }]} />
            <LogChart title="Ingest time (cumulative)" data={real} xKey="docs" xLabel="documents" yLabel="seconds" lines={[{ key: "ingest_s", name: "seconds" }]} />
            <LogChart title="PostgreSQL size" data={real} xKey="chunks" xLabel="chunks" yLabel="MB" lines={[{ key: "pg_mb", name: "database MB" }]} />
            {synthJoined.length > 0 && <LogChart title="Beyond real data: synthetic vectors up to 500k" data={synthJoined} xKey="size" xLabel="vectors" yLabel="ms (p50)"
              lines={[{ key: "exact", name: "exact scan" }, { key: "hnsw", name: "HNSW" }, { key: "pgvector", name: "pgvector" }]} />}
          </div>
          {sc.extrapolation?.length > 0 && (
            <Card className="overflow-x-auto">
              <div className="p-3 text-sm font-semibold">Projection from fitted curves</div>
              <table className="w-full text-xs">
                <thead className="bg-stone-50 text-stone-500"><tr><th className="p-2 text-left">Documents</th><th>Chunks</th><th>Postgres GB</th><th>Ingest h</th><th>Exact ms</th><th>HNSW ms</th><th>HNSW build min</th><th>RAM GB</th></tr></thead>
                <tbody>
                  {sc.extrapolation.map((r: any) => (
                    <tr key={r.docs} className="border-t border-stone-100 text-center">
                      <td className="p-2 text-left font-medium">{r.docs.toLocaleString()}</td><td>{r.chunks.toLocaleString()}</td><td>{r.postgres_gb}</td><td>{r.ingest_hours}</td>
                      <td>{r.exact_ms}</td><td>{r.hnsw_ms}</td><td>{r.hnsw_build_min}</td><td>{r.ram_total_gb_est}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          )}
        </section>
      )}
    </div>
  );
}
