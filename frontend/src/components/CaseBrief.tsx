// "Write a brief for compliance": a short summary of one case, written by the AI from the
// engine's numbers only, with the same grounding badge as chat answers and a copy button.
import { useEffect, useState } from "react";
import { api, type RoleContext, type WrittenText } from "../api";
import { IconSpark } from "./Icons";
import { Grounding, Markdown } from "./Written";

export function CaseBrief({ flagId, context }: { flagId: string; context: RoleContext }) {
  const [brief, setBrief] = useState<WrittenText | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  useEffect(() => { setBrief(null); setErr(null); }, [flagId, context.role, context.store_id, context.advisor_id]);

  async function write() {
    setBusy(true); setErr(null);
    try { setBrief(await api.brief(flagId, context)); } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  }
  async function copy() {
    if (!brief) return;
    await navigator.clipboard.writeText(brief.text.replace(/\*\*/g, ""));
    setCopied(true); setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="card">
      <div className="card-head"><h2>{context.role === "advisor" ? "Remediation guidance" : context.role === "store_manager" ? "Store coaching brief" : "Brief for compliance"}</h2>
        {brief && <button className="btn btn-ghost" onClick={copy}>{copied ? "Copied ✓" : "Copy"}</button>}</div>
      {!brief && <>
        <p className="muted" style={{ marginTop: 0, fontSize: 13 }}>{context.role === "advisor" ? "Deal-focused guidance based only on this case's evidence." : context.role === "store_manager" ? "A store-level coaching summary based only on this case's evidence." : "A concise compliance write-up based only on the numbers on this page."}</p>
        <button className="btn" onClick={write} disabled={busy}><IconSpark size={16} /> {busy ? "Writing…" : "Write brief"}</button>
      </>}
      {err && <p className="error">{err}</p>}
      {brief && <div className="msg-bot" style={{ marginTop: 4 }}>
        <Markdown text={brief.text} />
        <div className="msg-meta">
          {brief.model === "template" ? <div className="ground">Template brief (no AI key configured)</div> : <Grounding g={brief.grounding} />}
          <span className="model">{brief.cached ? "⚡ " : ""}{brief.model}</span>
        </div>
      </div>}
    </div>
  );
}
