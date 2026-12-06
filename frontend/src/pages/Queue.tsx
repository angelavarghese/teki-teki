// Full risk queue with filters.
import { useState } from "react";
import { api } from "../api";
import { CATEGORY, latestDecisionByFlag } from "../labels";
import { useAsync } from "../useAsync";
import { QueueTable } from "./ActionCenter";

export function Queue() {
  const [category, setCategory] = useState("");
  const [store, setStore] = useState("");
  const [status, setStatus] = useState("");
  const flags = useAsync(() => api.flags({ risk_category: category, store_id: store, limit: 50 }), [category, store]);
  const decisions = useAsync(api.decisions, []);
  const latest = latestDecisionByFlag(decisions.data?.decisions ?? []);
  const rows = (flags.data?.flags ?? []).filter((f) =>
    status === "" ? true : status === "open" ? !latest.has(f.flag_id) : latest.has(f.flag_id));

  return (
    <div className="page">
      <div className="eyebrow">Risk queue</div>
      <h1>Patterns ranked by urgency</h1>
      <p className="sub">Ranked by signal strength (how far each pattern is past its threshold). Every row is for human review, not a finding.</p>
      <div className="card section">
        <div className="row" style={{ marginBottom: 14 }}>
          <select value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Pattern type">
            <option value="">All pattern types</option>
            {Object.entries(CATEGORY).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
          </select>
          <select value={store} onChange={(e) => setStore(e.target.value)} aria-label="Store">
            <option value="">All stores</option>
            {[1, 2, 3, 4].map((s) => <option key={s} value={`store_${s}`}>Store {s}</option>)}
          </select>
          <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Status">
            <option value="">Any status</option>
            <option value="open">Open</option>
            <option value="reviewed">Reviewed</option>
          </select>
          <span className="muted" style={{ marginLeft: "auto" }}>{rows.length} pattern{rows.length === 1 ? "" : "s"}</span>
        </div>
        {flags.error && <p className="error">{flags.error}</p>}
        {rows.length ? <QueueTable flags={rows} latest={latest} /> : <p className="muted">No patterns match these filters.</p>}
      </div>
    </div>
  );
}
