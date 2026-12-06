// "Write a brief for compliance": a short summary of one case, written by the AI from the
// engine's numbers only, with the same grounding badge as chat answers and a copy button.
import { useEffect, useState } from "react";
import { api, type WrittenText } from "../api";
import { IconSpark } from "./Icons";
import { Grounding, Markdown } from "./Written";

export function CaseBrief({ flagId }: { flagId: string }) {
  const [brief, setBrief] = useState<WrittenText | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  useEffect(() => { setBrief(null); setErr(null); }, [flagId]);

  async function write() {
    setBusy(true); setErr(null);
    try { setBrief(await api.brief(flagId)); } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  }
  async function copy() {
    if (!brief) return;
    await navigator.clipboard.writeText(brief.text.replace(/\*\*/g, ""));
    setCopied(true); setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="card">
      <div className="card-head"><h2>Brief for compliance</h2>
        {brief && <button className="btn btn-ghost" onClick={copy}>{copied ? "Copied ✓" : "Copy"}</button>}</div>
      {!brief && <>
        <p className="muted" style={{ marginTop: 0, fontSize: 13 }}>A short write-up of this case you can paste into an email. Written from the numbers on this page only.</p>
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
