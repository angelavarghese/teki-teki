// Advisors x months heatmap with a metric selector.
import { useEffect, useState } from "react";
import { api } from "../api";
import { Heatmap } from "../components/Heatmap";
import { METRIC_OPTIONS, entityLabel } from "../labels";
import { useAsync } from "../useAsync";
import { useRole } from "../role";

export function Patterns() {
  const { role, store_id, advisor_id } = useRole();
  const [metric, setMetric] = useState("rate_residual");
  const [storeFilter, setStoreFilter] = useState("");
  const [advisorFilter, setAdvisorFilter] = useState("");
  useEffect(() => {
    setStoreFilter("");
    setAdvisorFilter("");
  }, [role, store_id, advisor_id]);
  const heat = useAsync(() => api.heatmap(metric), [metric, role, store_id, advisor_id]);
  const flags = useAsync(() => api.flags({ limit: 100 }), [role, store_id, advisor_id]);
  const stores = heat.data?.stores ?? [];
  const availableAdvisors = heat.data?.advisors.filter((id) =>
    (role !== "store_manager" || heat.data?.advisor_store[id] === store_id)
    && (!storeFilter || heat.data?.advisor_store[id] === storeFilter)) ?? [];
  const effectiveStore = role === "store_manager" ? store_id : storeFilter;
  const effectiveAdvisor = role === "advisor" ? advisor_id : advisorFilter;
  return (
    <div className="page">
      <div className="eyebrow">Patterns</div>
      <h1>Advisors × months</h1>
      <p className="sub">One square per advisor per month. A row drifting away from its peers shows up here
        long before any single deal fails a check. Hover for numbers; click an advisor to open their case.</p>
      {role !== "compliance_lead" && <p className="muted">Assigned scope: {role === "store_manager" ? store_id.replace("store_", "Store ") : advisor_id.replace("adv_", "Advisor ")}</p>}
      <div className="card section">
        <div className="card-head">
          <div className="row">
            <select value={metric} onChange={(e) => setMetric(e.target.value)} aria-label="Metric">
              {METRIC_OPTIONS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
            </select>
            {role === "compliance_lead" && <select value={storeFilter} onChange={(e) => {
              setStoreFilter(e.target.value); setAdvisorFilter("");
            }} aria-label="Filter by store">
              <option value="">All stores</option>
              {stores.map((id) => <option key={id} value={id}>{id.replace("store_", "Store ")}</option>)}
            </select>}
            {role !== "advisor" && <select value={advisorFilter} onChange={(e) => setAdvisorFilter(e.target.value)} aria-label="Filter by advisor">
              <option value="">All advisors</option>
              {availableAdvisors.map((id) => <option key={id} value={id}>{entityLabel(id)}</option>)}
            </select>}
          </div>
          {heat.data && <span className="muted" style={{ fontSize: 12 }}>{heat.data.metric_label}</span>}
        </div>
        {heat.error && <p className="error">{heat.error}</p>}
        {heat.data && flags.data ? <Heatmap data={heat.data} flags={flags.data.flags}
          storeFilter={effectiveStore} advisorFilter={effectiveAdvisor} /> : <p className="muted">Loading…</p>}
      </div>
    </div>
  );
}
