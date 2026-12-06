// One flag: the evidence, how it compares with peers, and the human decision.
import { useState } from "react";
import { api, type DecisionKind } from "../api";
import { CaseBrief } from "../components/CaseBrief";
import { BreakdownChart, TrendChart } from "../components/Charts";
import { IconSpark } from "../components/Icons";
import { CategoryPill, SeverityPill, StatusPill } from "../components/Pills";
import { DECISION_HELP, DECISION_LABEL, catLabel, entityLabel, fmt, fmtQ, prose } from "../labels";
import { useAsync } from "../useAsync";

const DEAL_COLS: [string, string, (v: unknown) => string][] = [
  ["deal_id", "Deal", (v) => String(v)],
  ["month", "Month", (v) => `M${v}`],
  ["segment", "Seg", (v) => String(v)],
  ["credit_tier", "Credit tier", (v) => String(v).replace("_", " ")],
  ["customer_age", "Age", (v) => String(v)],
  ["primary_product", "Product", (v) => String(v)],
  ["product_price", "Price", (v) => fmt(v as number, "$")],
  ["price_residual", "vs expected", (v) => fmt(v as number, "$", true)],
  ["ltv", "LTV", (v) => (v as number).toFixed(2)],
  ["rate_residual", "Rate vs exp.", (v) => fmt(v as number, "pts", true)],
  ["cancelled_within_90_days", "Cancelled", (v) => (v ? "yes" : "no")],
];

export function CaseView({ flagId, onAskAbout }: { flagId: string; onAskAbout: (flagId: string, category: string) => void }) {
  const c = useAsync(() => api.case(flagId), [flagId]);
  const [choice, setChoice] = useState<DecisionKind | null>(null);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveErr, setSaveErr] = useState<string | null>(null);

  if (c.error) return <p className="error">{c.error}</p>;
  if (!c.data) return <p className="muted">Loading…</p>;
  const { flag: f, peer_comparison: p, trend, breakdown, example_deals, method, decisions } = c.data;
  const unit = p.unit;

  async function save() {
    if (!choice) return;
    setSaving(true); setSaveErr(null);
    try {
      await api.addDecision({ flag_id: flagId, decision: choice, note });
      setChoice(null); setNote(""); c.reload();
    } catch (e) { setSaveErr(String((e as Error).message)); }
    setSaving(false);
  }

  return (
    <div className="page">
      <div className="breadcrumb"><a href="#/queue">Risk queue</a> / {catLabel(f.risk_category)} / {entityLabel(f.entity_id)}</div>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
        <div style={{ maxWidth: 820 }}>
          <div className="row" style={{ marginBottom: 8 }}>
            <SeverityPill strength={f.strength} /><CategoryPill category={f.risk_category} />
            <StatusPill decision={decisions[0]} />
          </div>
          <h1>{catLabel(f.risk_category)}: {entityLabel(f.entity_id)}
            {f.segment && <span className="muted" style={{ fontWeight: 400 }}> · segment {f.segment}, {f.product}</span>}</h1>
          <p className="sub" style={{ fontSize: 15 }}>{prose(f.summary)}</p>
        </div>
        <button className="btn" onClick={() => onAskAbout(f.flag_id, f.risk_category)}><IconSpark size={16} /> Ask about this case</button>
      </div>

      <div className="banner section">
        <span><b>Screening signal, not a finding.</b> These numbers show a pattern worth a human look. Customer mix,
          product mix and new vs used cars are adjusted for, but a reviewer should check example deals before acting.</span>
      </div>

      {f.onset_month ? (
        // Change-over-time flags: what matters is before vs after the onset, not the 6-month average.
        <div className="grid cols-4 section">
          <div className="card tile"><div className="label">{entityLabel(f.entity_id)}, before</div>
            <div className="value tabnum">{fmt(f.baseline, unit, unit !== "share" && unit !== "ratio")}</div>
            <div className="foot">average of its own first months</div></div>
          <div className="card tile"><div className="label">Since month {f.onset_month}</div>
            <div className="value tabnum">{fmt(f.value, unit, unit !== "share" && unit !== "ratio")}</div>
            <div className="foot">{p.metric_label}</div></div>
          <div className="card tile"><div className="label">Deals since then</div>
            <div className="value tabnum">{f.n.toLocaleString()}</div>
            <div className="foot">peer median (all months): {fmt(p.peer_median, unit, unit !== "share" && unit !== "ratio")}</div></div>
          <div className="card tile"><div className="label">Started</div>
            <div className="value tabnum">Month {f.onset_month}</div>
            <div className="foot">detected by CUSUM drift watch</div></div>
        </div>
      ) : (
      <div className="grid cols-4 section">
          <div className="card tile"><div className="label">{entityLabel(p.entity_id)}</div>
            <div className="value tabnum">{fmt(p.value, unit, unit !== "share" && unit !== "ratio")}</div>
            <div className="foot">{p.metric_label}</div></div>
          <div className="card tile"><div className="label">Peer median ({p.peer_count} {p.entity_type === "advisor" ? "advisors" : "stores"})</div>
            <div className="value tabnum">{fmt(p.peer_median, unit, unit !== "share" && unit !== "ratio")}</div>
            <div className="foot">middle half: {fmt(p.peer_p25, unit)} to {fmt(p.peer_p75, unit)}</div></div>
          <div className="card tile"><div className="label">Deals behind this</div>
            <div className="value tabnum">{f.n.toLocaleString()}</div>
            <div className="foot">{p.percentile != null ? `${Math.round(p.percentile)}th percentile among peers` : ""}</div></div>
          <div className="card tile"><div className="label">{f.onset_month ? "Started" : "False-discovery adjusted q"}</div>
            <div className="value tabnum">{f.onset_month ? `Month ${f.onset_month}` : fmtQ(f.q_value)}</div>
            <div className="foot">{f.onset_month ? "detected by CUSUM drift watch" : "lower = less likely to be chance"}</div></div>
        </div>
      )}

      <div className="grid split section">
        <div className="stack">
          <div className="card"><div className="card-head"><h2>Over time</h2><span className="muted" style={{ fontSize: 12 }}>{trend.metric_label}</span></div>
            <TrendChart trend={trend} /></div>
          <div className="card"><div className="card-head"><h2>Where it shows up</h2><span className="muted" style={{ fontSize: 12 }}>by {breakdown.by.replace("_id", "").replace("_", " ")}</span></div>
            <BreakdownChart breakdown={breakdown} /></div>
          <div className="card"><div className="card-head"><h2>Example deals</h2><span className="muted" style={{ fontSize: 12 }}>{example_deals.length} of the deals behind this pattern</span></div>
            <div className="table-scroll"><table className="table">
              <thead><tr>{DEAL_COLS.map(([k, l]) => <th key={k}>{l}</th>)}</tr></thead>
              <tbody>{example_deals.map((d) => (
                <tr key={String(d.deal_id)}>{DEAL_COLS.map(([k, , f2]) => <td key={k} className="tabnum">{d[k] == null ? "n/a" : f2(d[k])}</td>)}</tr>
              ))}</tbody>
            </table></div></div>
        </div>

        <div className="stack">
          <div className="card">
            <h2 style={{ marginBottom: 4 }}>Your decision</h2>
            <p className="muted" style={{ marginTop: 0, fontSize: 13 }}>A person decides. Nothing is automated against an advisor. Every decision is logged.</p>
            <div className="decision-btns">
              {(Object.keys(DECISION_LABEL) as DecisionKind[]).map((k) => (
                <button key={k} className={`btn${choice === k ? " selected" : ""}`} onClick={() => setChoice(k)} title={DECISION_HELP[k]}>
                  {{ escalate: "Escalate", coach: "Coach", monitor: "Monitor", dismiss: "Dismiss" }[k]}
                </button>
              ))}
            </div>
            {choice && (<div className="stack" style={{ gap: 8, marginTop: 12 }}>
              <span className="muted" style={{ fontSize: 13 }}>{DECISION_HELP[choice]}</span>
              <textarea placeholder={choice === "dismiss" ? "Reason (required for dismiss)" : "Note (optional)"} value={note} onChange={(e) => setNote(e.target.value)} maxLength={500} />
              <button className="btn btn-primary" disabled={saving || (choice === "dismiss" && !note.trim())} onClick={save}>
                {saving ? "Saving…" : `Confirm: ${DECISION_LABEL[choice].toLowerCase()}`}
              </button>
              {saveErr && <span className="error">{saveErr}</span>}
            </div>)}
            {decisions.length > 0 && (<div style={{ marginTop: 16 }}>
              <h3 style={{ marginBottom: 8 }}>History</h3>
              <ul className="history">{decisions.map((d) => (
                <li key={d.id}><b style={{ color: "var(--text-primary)" }}>{DECISION_LABEL[d.decision]}</b> by {d.reviewer} · {new Date(d.created_at).toLocaleString()}{d.note && <div>“{d.note}”</div>}</li>
              ))}</ul>
            </div>)}
          </div>
          <CaseBrief flagId={flagId} />
          <div className="card">
            <h2 style={{ marginBottom: 8 }}>How this was detected</h2>
            <p className="muted" style={{ margin: 0, lineHeight: 1.6, fontSize: 13 }}>{method}</p>
            <dl className="kv" style={{ marginTop: 12 }}>
              <dt>Measured</dt><dd>{f.metric}</dd>
              <dt>Effect</dt><dd className="tabnum">{fmt(f.effect_size, f.effect_unit === "cusum" ? "" : f.effect_unit, true)} (threshold {fmt(f.threshold, f.effect_unit === "cusum" ? "" : f.effect_unit)})</dd>
              <dt>Strength</dt><dd className="tabnum">{f.strength.toFixed(2)}× threshold</dd>
              {f.q_value != null && <><dt>q-value</dt><dd className="tabnum">{fmtQ(f.q_value)}</dd></>}
            </dl>
          </div>
        </div>
      </div>
    </div>
  );
}
