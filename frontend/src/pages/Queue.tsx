// Full risk queue with filters.
import { useEffect, useState } from "react";
import { api } from "../api";
import { CATEGORY, latestDecisionByFlag } from "../labels";
import { useAsync } from "../useAsync";
import { QueueTable } from "./ActionCenter";
import { useRole } from "../role";

export function Queue() {
  const [category, setCategory] = useState("");
  const [store, setStore] = useState("");
  const [advisor, setAdvisor] = useState("");
  const [status, setStatus] = useState("");
  const { role, store_id, advisor_id } = useRole();
  useEffect(() => setAdvisor(""), [role, store_id, advisor_id]);
  const options = useAsync(api.roleOptions, [role, store_id, advisor_id]);
  const flags = useAsync(() => api.flags({
    risk_category: category,
    store_id: role === "store_manager" ? store_id : store,
    entity_id: role === "advisor" ? advisor_id : advisor,
    status: status === "" ? undefined : status as "open" | "reviewed",
    limit: 100,
  }), [category, store, advisor, status, role, store_id, advisor_id]);
  const decisions = useAsync(api.decisions, [role, store_id, advisor_id]);
  const latest = latestDecisionByFlag(decisions.data?.decisions ?? []);
  const rows = flags.data?.flags ?? [];
  const patternCount = flags.data?.matching ?? 0;

  const stores = options.data?.stores ?? [];
  const advisors = (options.data?.advisors ?? []).filter((id) =>
    role === "store_manager" ? options.data?.advisor_store[id] === store_id
      : !store || options.data?.advisor_store[id] === store)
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
          {role === "store_manager" ? <select value={store_id} disabled aria-label="Assigned store">
            <option value={store_id}>{naturalStoreLabel(store_id)}</option>
          </select> : role === "advisor" ? <span className="muted">{entityLabel(advisor_id)}</span> : <select value={store} onChange={(e) => { setStore(e.target.value); setAdvisor(""); }} aria-label="Store">
            <option value="">All stores</option>{stores.map((id) => <option key={id} value={id}>{naturalStoreLabel(id)}</option>)}
          </select>}
          {role !== "advisor" && <select value={advisor} onChange={(e) => setAdvisor(e.target.value)} aria-label="Advisor">
            <option value="">All advisors</option>
            {advisors.map((id) => <option key={id} value={id}>{entityLabel(id)}</option>)}
          </select>}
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

