// Home: the "AI-curated action center": the few things that need attention right now.
import { api } from "../api";
import { DigestCard } from "../components/DigestCard";
import { IconArrow, IconSpark } from "../components/Icons";
import { CategoryPill, SeverityPill, StatusPill } from "../components/Pills";
import { catLabel, entityLabel, latestDecisionByFlag, prose } from "../labels";
import { caseHref, go } from "../router";
import { useAsync } from "../useAsync";
import { useRole } from "../role";

export function ActionCenter({ onAskAbout }: { onAskAbout: (flagId: string, category: string) => void }) {
  const { role, store_id, advisor_id } = useRole();
  const scopeDeps = [role, store_id, advisor_id];
  const health = useAsync(api.health, scopeDeps);
  const flags = useAsync(() => api.flags({ limit: 100 }), scopeDeps);
  const decisions = useAsync(api.decisions, scopeDeps);
  if (flags.error) return <p className="error">Can't reach the API: {flags.error}. Is the backend running?</p>;
  if (!flags.data || !health.data) return <p className="muted">Loading…</p>;

  const latest = latestDecisionByFlag(decisions.data?.decisions ?? []);
  const open = flags.data.flags.filter((f) => !latest.has(f.flag_id));
  const top = open.slice(0, 3);
  const flaggedEntities = new Set(flags.data.flags.map((f) => f.entity_id));
  const hour = new Date().getHours();
  const greet = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";

  return (
    <div className="page">
      <div className="eyebrow">Action center</div>
      <h1>{greet}. {top.length ? `${top.length} pattern${top.length > 1 ? "s" : ""} need${top.length === 1 ? "s" : ""} your attention.` : "Nothing open right now."}</h1>
      <p className="sub">
        Wide Angle compared {health.data.deals.toLocaleString()} deals across {health.data.advisors} advisors
        and {health.data.stores} stores. Every deal passed its own checks; these patterns only show when deals are compared.
      </p>

      <div className="grid cols-3 section">
        {top.map((f, i) => (
          <div key={f.flag_id} className="card attention">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="rank">PRIORITY {i + 1}</span>
              <SeverityPill strength={f.strength} />
            </div>
            <div>
              <div className="muted" style={{ fontSize: 12, marginBottom: 2 }}>{catLabel(f.risk_category)}</div>
              <div className="who">{entityLabel(f.entity_id)}{f.scope !== "store" && <span className="muted" style={{ fontSize: 13, fontWeight: 400 }}> · {entityLabel(f.store_id)}</span>}</div>
            </div>
            <p>{prose(f.summary)}</p>
            <div>
              <div className="row muted" style={{ fontSize: 12, justifyContent: "space-between", marginBottom: 4 }}>
                <span>Signal strength</span><span className="tabnum">{f.strength.toFixed(1)}× threshold</span>
              </div>
              <div className="meter"><span style={{ width: `${Math.min(100, (f.strength / 4) * 100)}%` }} /></div>
            </div>
            <div className="row">
              <button className="btn btn-primary" onClick={() => go(caseHref(f.flag_id))}>Review case <IconArrow /></button>
              <button className="btn btn-ghost" onClick={() => onAskAbout(f.flag_id, f.risk_category)}><IconSpark size={16} /> Ask</button>
            </div>
          </div>
        ))}
      </div>

      <div className="grid cols-4 section">
        <Tile label="Deals screened" value={health.data.deals.toLocaleString()} foot={`${health.data.stores} stores · 6 months`} />
        <Tile label="Open patterns" value={String(open.length)} foot={`${flags.data.flags.length - open.length} reviewed`} />
        <Tile label="Advisors & stores flagged" value={String(flaggedEntities.size)} foot={`of ${health.data.advisors} advisors, ${health.data.stores} stores`} />
        <Tile label="Decisions logged" value={String(decisions.data?.decisions.length ?? 0)} foot="every decision is made by a person" />
      </div>

      <DigestCard />

      <div className="card section">
        <div className="card-head">
          <h2>Risk queue, by urgency</h2>
          <a className="btn btn-ghost" href="#/queue">View all <IconArrow /></a>
        </div>
        <QueueTable flags={flags.data.flags.slice(0, 6)} latest={latest} />
      </div>
    </div>
  );
}

function Tile({ label, value, foot }: { label: string; value: string; foot: string }) {
  return (
    <div className="card tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      <div className="foot">{foot}</div>
    </div>
  );
}

export function QueueTable({ flags, latest }: {
  flags: import("../api").Flag[]; latest: Map<string, import("../api").Decision>;
}) {
  return (
    <div className="table-scroll">
      <table className="table">
        <thead>
          <tr><th>#</th><th>Severity</th><th>Pattern</th><th>Who</th><th>What the numbers show</th><th className="num">Deals</th><th>Status</th></tr>
        </thead>
        <tbody>
          {flags.map((f) => (
            <tr key={f.flag_id} className="click" onClick={() => go(caseHref(f.flag_id))}>
              <td className="tabnum muted">{f.severity_rank}</td>
              <td><SeverityPill strength={f.strength} /></td>
              <td><div className="row" style={{ gap: 6 }}><CategoryPill category={f.risk_category} />{catLabel(f.risk_category)}</div></td>
              <td style={{ whiteSpace: "nowrap" }}>{entityLabel(f.entity_id)}{f.segment ? <span className="muted"> · seg {f.segment} · {f.product}</span> : null}</td>
              <td className="summary">{prose(f.summary)}</td>
              <td className="num">{f.n.toLocaleString()}</td>
              <td><StatusPill decision={latest.get(f.flag_id)} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
