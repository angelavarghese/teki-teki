// The period digest on the home page: an AI-written opening (grounded), what started recently,
// advisors to watch before they cross a threshold (not flags), and what has been decided.
import { useEffect, useState } from "react";
import { api, type Digest, type WrittenText } from "../api";
import { DECISION_LABEL, catLabel, entityLabel, fmt } from "../labels";
import { caseHref } from "../router";
import { IconSpark } from "./Icons";
import { Grounding, Markdown } from "./Written";
import { useRole } from "../role";

export function DigestCard() {
  const { role, store_id, advisor_id } = useRole();
  const [d, setD] = useState<Digest | null>(null);
  const [intro, setIntro] = useState<WrittenText | null | undefined>(undefined); // undefined = loading
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setD(null);
    setIntro(undefined);
    setErr(null);
    api.digest().then((value) => active && setD(value)).catch((e) => active && setErr(String(e.message ?? e)));
    api.digest(true).then((x) => active && setIntro(x.intro ?? null)).catch(() => active && setIntro(null));
    return () => { active = false; };
  }, [role, store_id, advisor_id]);
  if (err) return null;
  if (!d) return <div className="card section"><p className="muted" style={{ margin: 0 }}>Loading digest…</p></div>;

  const decided = Object.entries(d.decisions_by_kind);
  return (
    <div className="card section">
      <div className="card-head">
        <h2>{role === "advisor" ? "My digest" : role === "store_manager" ? "Store digest" : "Compliance digest"}: {d.period}</h2>
        <span className="muted" style={{ fontSize: 12 }}>{d.deals_in_period.toLocaleString()} deals this period · {d.open_flags} open, {d.reviewed_flags} reviewed</span>
      </div>
      {intro === undefined && <div className="thinking"><span className="dot" />Writing the summary…</div>}
      {intro && <div className="msg-bot" style={{ marginBottom: 14 }}>
        <div className="row" style={{ gap: 6, marginBottom: 6, color: "var(--accent)" }}><IconSpark size={14} /><b style={{ fontSize: 12, letterSpacing: ".04em" }}>{role === "advisor" ? "PERSONAL SUMMARY" : role === "store_manager" ? "STORE SUMMARY" : "COMPLIANCE SUMMARY"}</b></div>
        <Markdown text={intro.text} />
        <div className="msg-meta"><Grounding g={intro.grounding} /><span className="model">{intro.cached ? "⚡ " : ""}{intro.model}</span></div>
      </div>}
      <div className="grid cols-3">
        <div>
          <h3>Started recently</h3>
          {d.new_recently.length ? <ul className="digest-list">{d.new_recently.map((f) => (
            <li key={f.flag_id}><a href={caseHref(f.flag_id)}><b>{entityLabel(f.entity_id)}</b>: {catLabel(f.risk_category)}</a>
              <span className="muted"> · from month {f.onset_month}</span></li>
          ))}</ul> : <p className="muted">Nothing new.</p>}
        </div>
        <div>
          <h3>Watchlist <span className="muted" style={{ fontWeight: 400, textTransform: "none", letterSpacing: 0 }}>(not flags)</span></h3>
          {d.watchlist.length ? <ul className="digest-list">{d.watchlist.map((w) => (
            <li key={w.advisor_id + w.metric}><b>{entityLabel(w.advisor_id)}</b>: {w.label} {fmt(w.before, w.unit)} → {fmt(w.latest_month, w.unit)}
              <span className="muted"> (n={w.n_latest})</span></li>
          ))}</ul> : <p className="muted">No unflagged advisor moved much this period.</p>}
        </div>
        <div>
          <h3>Decisions so far</h3>
          {decided.length ? <ul className="digest-list">{decided.map(([k, n]) => (
            <li key={k}>{DECISION_LABEL[k as keyof typeof DECISION_LABEL] ?? k}: <b>{n}</b></li>
          ))}</ul> : <p className="muted">None yet.</p>}
          {d.escalated.length > 0 && <p className="muted" style={{ fontSize: 12 }}>Escalated: {d.escalated.join(", ")}</p>}
        </div>
      </div>
    </div>
  );
}
