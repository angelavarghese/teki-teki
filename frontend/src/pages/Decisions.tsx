// Decision log and the "how it works" page.
import { api } from "../api";
import { StatusPill } from "../components/Pills";
import { CATEGORY } from "../labels";
import { caseHref, go } from "../router";
import { useAsync } from "../useAsync";
import { useRole } from "../role";

export function Decisions() {
  const { role, store_id, advisor_id } = useRole();
  const d = useAsync(api.decisions, [role, store_id, advisor_id]);
  const rows = d.data?.decisions ?? [];
  return (
    <div className="page">
      <div className="eyebrow">Decision log</div>
      <h1>Every decision, by a person, on the record</h1>
      <p className="sub">Append-only: decisions are never edited or deleted, so this doubles as the audit trail.</p>
      <div className="card section">
        {rows.length === 0 ? <p className="muted">No decisions yet. Open a case to record one.</p> : (
          <table className="table">
            <thead><tr><th>When</th><th>Decision</th><th>Pattern</th><th>Note</th><th>Actor</th><th>Role</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.id} className="click" onClick={() => go(caseHref(r.flag_id))}>
                <td className="tabnum muted">{new Date(r.created_at).toLocaleString()}</td>
                <td><StatusPill decision={r} /></td>
                <td>{r.flag_id}</td>
                <td className="summary">{r.note || <span className="muted">n/a</span>}</td>
                <td>{r.actor_name || r.reviewer}</td>
                <td>{r.role.replaceAll("_", " ")}</td>
              </tr>
            ))}</tbody>
          </table>
        )}
      </div>
    </div>
  );
}

export function Methods() {
  const cats = Object.keys(CATEGORY);
  const methods = useAsync(() => Promise.all(cats.map((c) =>
    api.method(c))), []);
  return (
    <div className="page">
      <div className="eyebrow">How it works</div>
      <h1>Deal Guard checks every deal. Wide Angle checks the pattern.</h1>
      <p className="sub">Each detector compares an advisor or store with its peers after adjusting for customer
        and product mix, with minimum sample sizes and false-discovery correction so it doesn't cry wolf.</p>
      <div className="grid cols-2 section">
        {(methods.data ?? []).map((m) => (
          <div key={m.risk_category} className="card">
            <h2 style={{ marginBottom: 8 }}>{CATEGORY[m.risk_category]?.label}</h2>
            <p className="muted" style={{ margin: 0, lineHeight: 1.6, fontSize: 13 }}>{m.method}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
