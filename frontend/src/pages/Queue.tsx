// Full risk queue with filters.
import { useState } from "react";
import { api } from "../api";
import { CATEGORY, latestDecisionByFlag } from "../labels";
import { useAsync } from "../useAsync";
import { QueueTable } from "./ActionCenter";

export function Queue() {
  const [category, setCategory] = useState("");
  const [store, setStore] = useState("");
  const [advisor, setAdvisor] = useState("");
  const [status, setStatus] = useState("");
  const allFlags = useAsync(() => api.flags({ limit: 50 }), []);
  const flags = useAsync(() => api.flags({
    risk_category: category,
    store_id: store,
    entity_id: advisor,
    limit: 50,
  }), [category, store, advisor]);
  const decisions = useAsync(api.decisions, []);
  const latest = latestDecisionByFlag(decisions.data?.decisions ?? []);
  const rows = (flags.data?.flags ?? []).filter((f) =>
    status === "" ? true : status === "open" ? !latest.has(f.flag_id) : latest.has(f.flag_id));
  const patternCount = status === "" ? (flags.data?.matching ?? 0) : rows.length;

  const stores = [...new Set((allFlags.data?.flags ?? []).map((f) => f.store_id))]
    .sort(naturalEntitySort);
  const advisors = [...new Set((allFlags.data?.flags ?? [])
    .filter((f) => f.scope !== "store")
    .filter((f) => store === "" || f.store_id === store)
    .map((f) => f.entity_id))]
    .sort(naturalEntitySort);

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
          <select value={store} onChange={(e) => { setStore(e.target.value); setAdvisor(""); }} aria-label="Store">
            <option value="">All stores</option>
            {stores.map((id) => <option key={id} value={id}>{naturalStoreLabel(id)}</option>)}
          </select>
          <select value={advisor} onChange={(e) => setAdvisor(e.target.value)} aria-label="Advisor">
            <option value="">All advisors</option>
            {advisors.map((id) => <option key={id} value={id}>{entityLabel(id)}</option>)}
          </select>
          <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Status">
            <option value="">Any status</option>
            <option value="open">Open</option>
            <option value="reviewed">Reviewed</option>
          </select>
          <span className="muted" style={{ marginLeft: "auto" }} aria-live="polite">
            {patternCount} pattern{patternCount === 1 ? "" : "s"}
          </span>
        </div>
        {flags.error && <p className="error">{flags.error}</p>}
        {rows.length ? <QueueTable flags={rows} latest={latest} /> : <p className="muted">No patterns match these filters.</p>}
      </div>
    </div>
  );
}

function naturalEntitySort(a: string, b: string) {
  const nums = (value: string) => value.match(/\d+/g)?.map(Number) ?? [];
  const aa = nums(a);
  const bb = nums(b);
  for (let i = 0; i < Math.max(aa.length, bb.length); i += 1) {
    if ((aa[i] ?? -1) !== (bb[i] ?? -1)) return (aa[i] ?? -1) - (bb[i] ?? -1);
  }
  return a.localeCompare(b);
}

function naturalStoreLabel(id: string) {
  const n = id.match(/\d+$/)?.[0];
  return n ? `Store ${String(Number(n)).padStart(2, "0")}` : id;
}

function entityLabel(id: string) {
  const n = id.match(/\d+$/)?.[0];
  return n ? `Advisor ${String(Number(n)).padStart(2, "0")}` : id;
}
