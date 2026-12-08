// "Ask anything" side panel: chat with the Groq/Gemini model, which answers by calling the engine's
// tools. Every tool call is shown as an evidence card, and the reply carries a grounding badge
// (numbers in the answer checked against the tool results). If no AI provider is configured,
// the suggested questions still work in preview mode by calling the tools directly.
import { useEffect, useRef, useState } from "react";
import { api, chatStatus, chatStream, type ChatEvent, type PendingDecision, type Role } from "../api";
import { DECISION_LABEL, catLabel, entityLabel, fmt } from "../labels";
import { IconClose, IconMic, IconSpark, IconSpeaker } from "./Icons";
import { Grounding, Markdown } from "./Written";
import { useRole } from "../role";

type Res = Record<string, unknown>;
interface ToolStep { id: string; name: string; args: Res; result?: Res }
interface Turn {
  question: string;          // what the user typed (shown)
  sent: string;              // what was sent to the model (may carry case context)
  status?: string;
  tools: ToolStep[];
  answer?: string;
  model?: string;
  cached?: boolean;
  grounding?: { checked: string[]; unverified: string[] };
  confirm?: PendingDecision & { state: "pending" | "saving" | "saved" | "cancelled" | "failed" };
  error?: string;
  done: boolean;
  voice?: boolean;           // asked by voice: answer is short and read aloud
}

const GENERAL: Record<Role, string[]> = {
  compliance_lead: [
  "What needs my attention first?",
  "Is advisor 22 a problem? Their attach rate is the highest.",
  "Anything wrong in store 3?",
  "How do you detect payment packing?",
  "Anything changing in store 1?",
  "Show example deals for the highest-priority case.",
  ],
  store_manager: [
    "Summarize patterns in my assigned store.",
    "Which advisors in my store need coaching?",
    "Show store-level packing patterns.",
    "How should I coach the team on this pattern?",
  ],
  advisor: [
    "What patterns are flagged for me?",
    "Which of my deals should I review with my manager?",
    "How can I remediate the pattern in my deals?",
    "What does my coaching status show?",
  ],
};
const CASE = ["Why was this flagged?", "Show me example deals", "How is this detected?"];

// Preview-mode fallback (no AI key): the tool each suggestion maps to.
function previewTool(q: string, role: Role, ctx?: { flagId: string; category: string }): [string, Res] {
  if (ctx && q === CASE[0]) return ["get_case", { flag_id: ctx.flagId }];
  if (ctx && q === CASE[1]) return ["get_deals", { flag_id: ctx.flagId, limit: 5 }];
  if (ctx && q === CASE[2]) return ["explain_method", { risk_category: ctx.category }];
  if (role === "compliance_lead" && q === GENERAL.compliance_lead[1]) return ["compare_to_peers", { entity_id: "adv_22", metric: "attach_oe" }];
  if (role === "compliance_lead" && q === GENERAL.compliance_lead[2]) return ["list_flags", { store_id: "store_3", limit: 5 }];
  if (role === "compliance_lead" && q === GENERAL.compliance_lead[3]) return ["explain_method", { risk_category: "payment_packing" }];
  if (role === "compliance_lead" && q === GENERAL.compliance_lead[4]) return ["list_flags", { store_id: "store_1", limit: 5 }];
  if (role === "compliance_lead" && q === GENERAL.compliance_lead[5]) return ["list_flags", { limit: 1 }];
  if (role === "store_manager" && q === GENERAL.store_manager[1]) return ["rank_entities", { metric: "rate_residual", limit: 5 }];
  if (q.toLowerCase().includes("packing")) return ["list_flags", { risk_category: "payment_packing", limit: 5 }];
  return ["list_flags", { limit: 3 }];
}

// ----------------------------------------------------------------------------- voice
const MAX_RECORD_MS = 20_000;
const canRecord = () => typeof window !== "undefined" && !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== "undefined";
const canSpeak = () => typeof window !== "undefined" && "speechSynthesis" in window;
const plain = (md: string) => md.replace(/\*\*|`|^#+\s*/gm, "").replace(/^\s*[-*•]\s+/gm, "").replace(/\badv_(\d+)/g, "advisor $1").replace(/\bstore_(\d)/g, "store $1");

function speak(text: string, onEnd?: () => void) {
  if (!canSpeak()) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(plain(text));
  u.rate = 1.05;
  const en = window.speechSynthesis.getVoices().find((v) => /en[-_](US|GB|IN)/i.test(v.lang) && /natural|online|google/i.test(v.name))
    ?? window.speechSynthesis.getVoices().find((v) => v.lang.startsWith("en"));
  if (en) u.voice = en;
  u.onend = () => onEnd?.();
  u.onerror = () => onEnd?.();
  window.speechSynthesis.speak(u);
}

// Must match backend/prewarm.py with_context() so cached demo answers hit.
const withContext = (flagId: string, q: string) => `[I am looking at case ${flagId}] ${q}`;

// ----------------------------------------------------------------------------- evidence cards
function render(tool: string, r: Res) {
  if (typeof r.error === "string") return <p className="error">{r.error}</p>;
  if (tool === "list_flags") {
    const flags = (r.flags as { severity_rank: number; risk_category: string; entity_id: string; summary: string }[]) ?? [];
    if (!flags.length) return <p className="muted">No flags match.</p>;
    return <ul>{flags.map((f) => (
      <li key={f.severity_rank}><b>#{f.severity_rank} {catLabel(f.risk_category)}, {entityLabel(f.entity_id)}.</b> {f.summary}</li>
    ))}</ul>;
  }
  if (tool === "compare_to_peers") {
    const unit = r.unit as string;
    return <ul>
      <li>{r.metric_label as string}</li>
      <li><b>{entityLabel(r.entity_id as string)}: {fmt(r.value as number, unit)}</b> (n={r.n as number})</li>
      <li>Peer median {fmt(r.peer_median as number, unit)}; middle half of peers {fmt(r.peer_p25 as number, unit)} to {fmt(r.peer_p75 as number, unit)}</li>
      <li>Percentile among peers: {Math.round(r.percentile as number)}</li>
    </ul>;
  }
  if (tool === "explain_method") return <p className="muted" style={{ margin: 0, lineHeight: 1.55 }}>{r.method as string}</p>;
  if (tool === "get_case") {
    const f = r.flag as Record<string, unknown>;
    const p = r.peer_comparison as Record<string, unknown>;
    return <ul>
      <li><b>{f.summary as string}</b></li>
      <li>Peer comparison: {fmt(p.value as number, p.unit as string)} vs peer median {fmt(p.peer_median as number, p.unit as string)} ({Math.round((p.percentile as number) ?? 0)}th percentile)</li>
      <li className="muted">Screening signal for review, not a conclusion.</li>
    </ul>;
  }
  if (tool === "get_deals") {
    const deals = (r.deals as Record<string, unknown>[]) ?? [];
    return <ul>{deals.map((d) => (
      <li key={d.deal_id as string}>{d.deal_id as string}: {d.primary_product as string}, {d.credit_tier as string}, price {fmt(d.product_price as number, "$")}, LTV {(d.ltv as number)?.toFixed(2)}</li>
    ))}</ul>;
  }
  if (tool === "get_overview") {
    const stores = (r.per_store as { store_id: string; deals: number; advisors: number; flags: number }[]) ?? [];
    return <ul>
      <li><b>{(r.deals as number).toLocaleString()} deals · {r.stores as number} stores · {r.advisors as number} advisors · {r.months as number} months</b></li>
      {stores.map((s) => <li key={s.store_id}>{entityLabel(s.store_id)}: {s.deals.toLocaleString()} deals, {s.advisors} advisors, {s.flags} open flags</li>)}
      <li>{r.flags_total as number} open flags on {r.flagged_advisors as number} advisors and {r.flagged_stores as number} stores</li>
    </ul>;
  }
  if (tool === "rank_entities") {
    const top = (r.top as { entity_id: string; value: number; n: number; rank: number; open_flags: number }[]) ?? [];
    const unit = r.unit as string;
    return <>
      <div className="muted" style={{ marginBottom: 4 }}>{r.metric_label as string} ({r.order === "asc" ? "lowest" : "highest"} first; median {fmt(r.median as number, unit)})</div>
      <ol style={{ margin: 0 }}>{top.map((t) => (
        <li key={t.entity_id}><b>{entityLabel(t.entity_id)}</b>: {fmt(t.value, unit)} (n={t.n}){t.open_flags ? ` · ${t.open_flags} flag${t.open_flags > 1 ? "s" : ""}` : ""}</li>
      ))}</ol>
      <div className="muted" style={{ marginTop: 4 }}>{r.note as string}</div>
    </>;
  }
  if (tool === "get_profile") {
    const m = (r.metrics as Record<string, { value: number; percentile: number; unit: string }>) ?? {};
    const flags = (r.open_flags as { flag_id: string; risk_category: string }[]) ?? [];
    return <ul>
      <li><b>{entityLabel(r.entity_id as string)}</b>: {(r.deals as number).toLocaleString()} deals{r.store_id ? `, ${entityLabel(r.store_id as string)}` : ""}; {flags.length ? `open flags: ${flags.map((f) => catLabel(f.risk_category)).join(", ")}` : "no open flags"}</li>
      {Object.entries(m).map(([k, v]) => <li key={k}>{k.replace(/_/g, " ")}: {fmt(v.value, v.unit)} ({v.percentile == null ? "n/a" : `${Math.round(v.percentile)}th pct`})</li>)}
    </ul>;
  }
  if (tool === "log_decision") return <p className="muted" style={{ margin: 0 }}>Prepared for your confirmation below. Nothing is saved until you confirm.</p>;
  return <pre style={{ whiteSpace: "pre-wrap", margin: 0, maxHeight: 220, overflow: "auto" }}>{JSON.stringify(r, null, 2)}</pre>;
}

const argText = (args: Res) => Object.entries(args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");

function Evidence({ steps }: { steps: ToolStep[] }) {
  if (!steps.length) return null;
  return (
    <details className="evidence">
      <summary>Evidence: {steps.length} data {steps.length === 1 ? "lookup" : "lookups"} ({[...new Set(steps.map((s) => s.name))].join(", ")})</summary>
      {steps.map((s) => (
        <div key={s.id} className="toolcard">
          <div className="toolname">{s.name}({argText(s.args)})</div>
          {s.result ? render(s.name, s.result) : <span className="muted">Running…</span>}
        </div>
      ))}
    </details>
  );
}

// ----------------------------------------------------------------------------- drawer
export function AskDrawer({ onClose, context }: {
  onClose: () => void; context?: { flagId: string; category: string };
}) {
  const roleContext = useRole();
  const role = roleContext.role;
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<"checking" | "chat" | "preview">("checking");
  const abort = useRef<AbortController | null>(null);
  const [rec, setRec] = useState<"idle" | "recording" | "transcribing">("idle");
  const [speaking, setSpeaking] = useState(false);
  const recorder = useRef<MediaRecorder | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const suggestions = context ? [...CASE, GENERAL[role][0]] : GENERAL[role];

  useEffect(() => {
    chatStatus().then((s) => setMode(s.configured ? "chat" : "preview")).catch(() => setMode("preview"));
    return () => { abort.current?.abort(); recorder.current?.stop(); if (canSpeak()) window.speechSynthesis.cancel(); };
  }, []);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [turns]);

  const patchLast = (f: (t: Turn) => Turn) => setTurns((ts) => ts.map((t, i) => (i === ts.length - 1 ? f(t) : t)));

  function onEvent(e: ChatEvent) {
    patchLast((t) => {
      switch (e.type) {
        case "status": return { ...t, status: e.text };
        case "tool_call": return { ...t, tools: [...t.tools, { id: e.id, name: e.name, args: e.arguments ?? {} }] };
        case "tool_result": return { ...t, tools: t.tools.map((s) => (s.id === e.id ? { ...s, result: e.result } : s)) };
        case "confirm_needed": return { ...t, confirm: { ...e.pending_decision, state: "pending" } };
        case "answer":
          if (t.voice) { setSpeaking(true); speak(e.text, () => setSpeaking(false)); }
          return { ...t, answer: e.text, model: e.model, cached: e.model.startsWith("cache"), status: undefined };
        case "grounding": return { ...t, grounding: { checked: e.checked, unverified: e.unverified } };
        case "error": return { ...t, error: e.text, status: undefined };
        case "done": return { ...t, done: true, status: undefined };
      }
    });
  }

  async function ask(question: string, voice = false) {
    const q = question.trim();
    if (!q || busy) return;
    const sent = context && turns.length === 0 ? withContext(context.flagId, q) : q;
    const history = turns.flatMap((t) => [
      { role: "user" as const, content: t.sent },
      ...(t.answer ? [{ role: "assistant" as const, content: t.answer }] : []),
    ]);
    setTurns((ts) => [...ts, { question: q, sent, tools: [], done: false, status: "Thinking…", voice }]);
    setInput("");
    setBusy(true);
    try {
      if (mode === "chat") {
        abort.current = new AbortController();
        await chatStream([...history, { role: "user", content: sent }], onEvent, abort.current.signal, voice ? "voice" : "text");
      } else {
        const [tool, args] = previewTool(q, role, context);
        onEvent({ type: "tool_call", id: "p", name: tool, arguments: args });
        const result = await api.runTool(tool, args).catch((err) => ({ error: String(err) }));
        onEvent({ type: "tool_result", id: "p", name: tool, result });
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") onEvent({ type: "error", text: String((err as Error).message ?? err) });
    } finally {
      onEvent({ type: "done" });
      setBusy(false);
    }
  }

  async function toggleRecord() {
    if (rec === "recording") { recorder.current?.stop(); return; }
    if (rec !== "idle" || busy) return;
    if (canSpeak()) { window.speechSynthesis.cancel(); setSpeaking(false); }
    let stream: MediaStream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch { setTurns((ts) => [...ts, { question: "🎤", sent: "", tools: [], done: true, error: "Microphone permission was denied. Allow it in the browser's address bar, or type the question." }]); return; }
    const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg", "audio/mp4"].find((m) => MediaRecorder.isTypeSupported(m)) ?? "";
    const mr = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    const chunks: Blob[] = [];
    const timer = setTimeout(() => mr.state === "recording" && mr.stop(), MAX_RECORD_MS);
    mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    mr.onstop = async () => {
      clearTimeout(timer);
      stream.getTracks().forEach((t) => t.stop());
      setRec("transcribing");
      try {
        const text = await api.transcribe(new Blob(chunks, { type: (mr.mimeType || "audio/webm").split(";")[0] }));
        setRec("idle");
        if (text) ask(text, true);
      } catch (err) {
        setRec("idle");
        setTurns((ts) => [...ts, { question: "🎤", sent: "", tools: [], done: true, error: String((err as Error).message) }]);
      }
    };
    recorder.current = mr;
    mr.start();
    setRec("recording");
  }

  async function confirm(t: Turn, idx: number, ok: boolean) {
    const set = (state: NonNullable<Turn["confirm"]>["state"]) =>
      setTurns((ts) => ts.map((x, i) => (i === idx && x.confirm ? { ...x, confirm: { ...x.confirm, state } } : x)));
    if (!ok || !t.confirm) return set("cancelled");
    set("saving");
    try {
      await api.addDecision({ flag_id: t.confirm.flag_id, decision: t.confirm.decision, note: t.confirm.note, source: "chat" });
      set("saved");
    } catch { set("failed"); }
  }

  return (
    <aside className="drawer" aria-label="Ask Wide Angle">
      <div className="drawer-head">
        <span style={{ color: "var(--accent)" }}><IconSpark /></span>
        <b style={{ flex: 1 }}>Ask Wide Angle</b>
        <button className="btn btn-ghost" onClick={onClose} aria-label="Close"><IconClose /></button>
      </div>
      <div className="drawer-body">
        {mode === "preview" && (
          <div className="banner"><span>Preview mode: no AI provider is configured, so suggested
            questions run the engine's tools directly. Add a Groq or Gemini key to <code>.env</code> for free-text chat.</span></div>
        )}
        {turns.length === 0 && (
          <p className="muted" style={{ margin: 0, lineHeight: 1.55 }}>
            {context ? <>Ask about <b style={{ color: "var(--text-primary)" }}>{catLabel(context.category)}</b> in this case, or anything else. </> : "Ask about advisors, stores, patterns or methods. "}
            Answers are built from the engine's numbers; every lookup is shown as evidence.
          </p>
        )}
        {turns.map((t, i) => (
          <div key={i} className="stack" style={{ gap: 8 }}>
            <div className="msg-user">{t.voice && <span title="Asked by voice">🎤 </span>}{t.question}</div>
            <Evidence steps={t.tools} />
            {t.status && !t.done && <div className="thinking"><span className="dot" />{t.status}</div>}
            {t.answer && (
              <div className="msg-bot">
                <Markdown text={t.answer} />
                <div className="msg-meta">
                  {t.grounding && <Grounding g={t.grounding} />}
                  {t.voice && canSpeak() && <button type="button" className="btn btn-ghost btn-xs" title="Read aloud again" onClick={() => { setSpeaking(true); speak(t.answer!, () => setSpeaking(false)); }}><IconSpeaker size={14} /></button>}
                  <span className="model" title={t.cached ? "Replayed from a saved run of the same question on the same data" : "Model that wrote this answer"}>
                    {t.cached ? "⚡ " : ""}{t.model}
                  </span>
                </div>
              </div>
            )}
            {mode === "preview" && t.done && !t.error && <div className="muted" style={{ fontSize: 12 }}>Tool output only (preview).</div>}
            {t.confirm && (
              <div className="confirm-card">
                <div><b>{DECISION_LABEL[t.confirm.decision]}</b> · {t.confirm.flag_id}</div>
                {t.confirm.note && <div className="muted">“{t.confirm.note}”</div>}
                {t.confirm.state === "pending" && <div className="row" style={{ gap: 8 }}>
                  <button className="btn btn-primary" onClick={() => confirm(t, i, true)}>Confirm and log</button>
                  <button className="btn" onClick={() => confirm(t, i, false)}>Cancel</button>
                </div>}
                {t.confirm.state === "saving" && <span className="muted">Saving…</span>}
                {t.confirm.state === "saved" && <span className="ok-text">✓ Logged to the decision record (source: chat)</span>}
                {t.confirm.state === "cancelled" && <span className="muted">Cancelled. Nothing was saved.</span>}
                {t.confirm.state === "failed" && <span className="error">Couldn't save. Try from the case page.</span>}
              </div>
            )}
            {t.error && <p className="error" style={{ margin: 0 }}>{t.error}</p>}
          </div>
        ))}
        {!busy && (
          <div className="stack" style={{ gap: 8 }}>
            <h3>{turns.length ? "Try next" : "Suggested"}</h3>
            {suggestions.filter((s) => !turns.some((t) => t.question === s)).map((s) => (
              <button key={s} className="chip" disabled={mode === "checking"} onClick={() => ask(s)}>{s}</button>
            ))}
          </div>
        )}
        <div ref={bottom} />
      </div>
      <form className="drawer-foot row" style={{ gap: 8 }} onSubmit={(e) => { e.preventDefault(); ask(input); }}>
        {mode === "chat" && canRecord() && (
          <button type="button" className={`btn mic${rec === "recording" ? " live" : ""}`} onClick={toggleRecord} disabled={busy || rec === "transcribing"}
            title={rec === "recording" ? "Stop and send" : "Ask by voice (answers are read aloud)"} aria-label={rec === "recording" ? "Stop recording" : "Ask by voice"}>
            <IconMic size={18} />
          </button>
        )}
        {speaking && <button type="button" className="btn" onClick={() => { window.speechSynthesis.cancel(); setSpeaking(false); }} title="Stop reading aloud">Mute</button>}
        <input style={{ flex: 1 }} value={input} onChange={(e) => setInput(e.target.value)} maxLength={1000}
          disabled={mode !== "chat" || busy}
          placeholder={rec === "recording" ? "Listening… click the mic again to send" : rec === "transcribing" ? "Transcribing…" : mode === "chat" ? "Ask anything about the deals…" : mode === "checking" ? "Connecting…" : "Free text needs an AI key (see banner)"} />
        {busy && mode === "chat"
          ? <button type="button" className="btn" onClick={() => abort.current?.abort()}>Stop</button>
          : <button type="submit" className="btn btn-primary" disabled={mode !== "chat" || !input.trim()}>Ask</button>}
      </form>
    </aside>
  );
}
