import React, { useEffect, useMemo, useState } from "react";
import Chart from "./Chart.jsx";

const pct = (x) => (100 * x).toFixed(1) + "%";

export default function App() {
  const [series, setSeries] = useState(null);
  const [results, setResults] = useState(null);
  const [err, setErr] = useState(null);
  const [target, setTarget] = useState("cpu");
  const [ent, setEnt] = useState(null);
  const [provision, setProvision] = useState("");

  useEffect(() => {
    Promise.all([fetch("/v1/dashboard/series"), fetch("/v1/dashboard/results")])
      .then(async ([a, b]) => {
        if (!a.ok || !b.ok) throw new Error("API returned " + (a.ok ? b.status : a.status));
        setSeries(await a.json());
        setResults(await b.json());
      })
      .catch((e) => setErr(String(e)));
  }, []);

  const ents = useMemo(() => (series ? Object.entries(series[target]) : []), [series, target]);
  useEffect(() => { if (ents.length) setEnt(ents[0][0]); }, [target, series]); // eslint-disable-line
  if (err) return <main><h1>Capacity Planning</h1><p className="muted">Could not load data: {err}</p></main>;
  if (!series || !results) return <main><p className="muted">Loading…</p></main>;

  const T = results.targets[target];
  const cur = series[target][ent];
  const pts = cur?.points || [];
  const cap = provision ? Number(provision) : null;
  const misses = cap ? pts.filter((p) => p.actual > cap).length : null;
  const q = (k) => pts.reduce((m, p) => Math.max(m, p[k]), 0);
  const unit = target === "cpu" ? "cores" : "GB";

  return (
    <main>
      <h1>Capacity Planning</h1>
      <div className="muted">
        {results.meta.records_total.toLocaleString()} records · {results.meta.entities} entities · {results.meta.horizon_h}h-ahead ·
        held-out test window
      </div>
      <div className="cards">
        <div className="card"><span className="muted">MdAPE reduction vs last-run</span><b>{pct(T.headline.mdape_reduction_vs_last_run)}</b>
          <span className="muted">CI {pct(T.headline.mdape_reduction_ci95[0])}–{pct(T.headline.mdape_reduction_ci95[1])}</span></div>
        <div className="card"><span className="muted">p90 / p99 empirical coverage</span><b>{pct(T.full.cov_p90)} / {pct(T.full.cov_p99)}</b></div>
        <div className="card"><span className="muted">p99 idle capacity cut vs baseline</span><b>{pct(T.headline.p99_excess_capacity_reduction_vs_last_run)}</b></div>
      </div>
      <div className="row">
        <label>Resource <select value={target} onChange={(e) => setTarget(e.target.value)}><option value="cpu">CPU</option><option value="mem">Memory</option></select></label>
        <label>Entity <select value={ent || ""} onChange={(e) => setEnt(e.target.value)}>
          {ents.map(([id, v]) => <option key={id} value={id}>#{id} · {v.tier} · {v.region}</option>)}</select></label>
        <label>Provisioned ({unit}) <input type="number" min="0" value={provision} onChange={(e) => setProvision(e.target.value)} style={{ width: 90 }} /></label>
        {cap && <span>{misses} of {pts.length} hours would exceed it → <b style={{ color: misses ? "var(--bad)" : "var(--ok)" }}>{pct(misses / pts.length)} out-of-stock</b></span>}
      </div>
      <div className="chart"><Chart points={pts} capacity={cap} /></div>
      <div className="legend muted">
        <span><i className="sw" style={{ background: "var(--actual)" }} />actual</span>
        <span><i className="sw" style={{ background: "var(--pred)" }} />forecast</span>
        <span><i className="sw" style={{ background: "var(--band90)", height: 10 }} />p90 buffer</span>
        <span><i className="sw" style={{ background: "var(--band99)", height: 10 }} />p99 buffer</span>
        <span><i className="sw" style={{ background: "var(--base)" }} />last-run baseline</span>
        <span>● actual above p99 (peak p99 here: {q("p99").toFixed(1)} {unit})</span>
      </div>
      <h2>Held-out accuracy and buffer cost ({target.toUpperCase()})</h2>
      <table>
        <thead><tr><th>Model</th><th>MdAPE</th><th>p90 cov</th><th>p99 cov</th><th>p99 prov/actual</th></tr></thead>
        <tbody>{Object.entries(T).filter(([, v]) => v && v.mdape !== undefined).map(([k, v]) => (
          <tr key={k}><td>{k}</td><td>{pct(v.mdape)}</td><td>{pct(v.cov_p90)}</td><td>{pct(v.cov_p99)}</td><td>{v.overhead_p99.toFixed(2)}×</td></tr>))}</tbody>
      </table>
    </main>
  );
}
