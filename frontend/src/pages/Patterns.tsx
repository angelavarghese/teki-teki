// Advisors x months heatmap with a metric selector.
import { useState } from "react";
import { api } from "../api";
import { Heatmap } from "../components/Heatmap";
import { METRIC_OPTIONS } from "../labels";
import { useAsync } from "../useAsync";

export function Patterns() {
  const [metric, setMetric] = useState("rate_residual");
  const heat = useAsync(() => api.heatmap(metric), [metric]);
  const flags = useAsync(() => api.flags({ limit: 50 }), []);
  return (
    <div className="page">
      <div className="eyebrow">Patterns</div>
      <h1>Advisors × months</h1>
      <p className="sub">One square per advisor per month. A row drifting away from its peers shows up here
        long before any single deal fails a check. Hover for numbers; click an advisor to open their case.</p>
      <div className="card section">
        <div className="card-head">
          <select value={metric} onChange={(e) => setMetric(e.target.value)} aria-label="Metric">
            {METRIC_OPTIONS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
          </select>
          {heat.data && <span className="muted" style={{ fontSize: 12 }}>{heat.data.metric_label}</span>}
        </div>
        {heat.error && <p className="error">{heat.error}</p>}
        {heat.data && flags.data ? <Heatmap data={heat.data} flags={flags.data.flags} /> : <p className="muted">Loading…</p>}
      </div>
    </div>
  );
}
