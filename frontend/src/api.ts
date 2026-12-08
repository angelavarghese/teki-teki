// Typed client for the Wide Angle FastAPI backend (proxied at /api by Vite).

export type Role = "compliance_lead" | "store_manager" | "advisor";
export interface RoleContext {
  role: Role;
  actor_name: string;
  store_id: string;
  advisor_id: string;
}

const ROLE_STORAGE_KEY = "wideangle.role";
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");
const apiUrl = (path: string) => `${API_BASE_URL}/api${path}`;

export function saveRoleContext(context: RoleContext) {
  if (typeof localStorage !== "undefined") localStorage.setItem(ROLE_STORAGE_KEY, JSON.stringify(context));
}

export function getRoleContext(): RoleContext {
  try {
    const saved = JSON.parse(localStorage.getItem(ROLE_STORAGE_KEY) || "{}");
    const role: Role = ["compliance_lead", "store_manager", "advisor"].includes(saved.role)
      ? saved.role : "compliance_lead";
    return {
      role,
      actor_name: String(saved.actor_name || "Compliance lead"),
      store_id: String(saved.store_id || ""),
      advisor_id: String(saved.advisor_id || ""),
    };
  } catch {
    return { role: "compliance_lead", actor_name: "Compliance lead", store_id: "", advisor_id: "" };
  }
}

export function roleHeaders(extra?: HeadersInit, context: RoleContext = getRoleContext()): Headers {
  const headers = new Headers(extra);
  headers.set("X-Role", context.role);
  headers.set("X-Actor", context.actor_name);
  headers.set("X-Store-Id", context.store_id);
  headers.set("X-Advisor-Id", context.advisor_id);
  return headers;
}

export interface Flag {
  flag_id: string;
  severity_rank: number;
  risk_category: string;
  scope: string;
  entity_id: string;
  store_id: string;
  segment: string | null;
  product: string | null;
  strength: number;
  n: number;
  q_value: number | null;
  onset_month: number | null;
  summary: string;
}

export interface FullFlag extends Flag {
  detector: string;
  metric: string;
  value: number | null;
  baseline: number | null;
  effect_size: number | null;
  effect_unit: string;
  threshold: number | null;
  p_value: number | null;
  evidence_deal_ids: string | null;
}

export interface PeerComparison {
  entity_id: string;
  entity_type: "advisor" | "store";
  metric: string;
  metric_label: string;
  unit: string;
  value: number | null;
  n: number;
  peer_count: number;
  peer_median: number | null;
  peer_p25: number | null;
  peer_p75: number | null;
  percentile: number | null;
  store_id?: string;
  store_value?: number | null;
}

export interface Trend {
  entity_id: string;
  metric: string;
  unit: string;
  metric_label: string;
  months: { month: number; value: number | null; n: number; peer_median: number | null }[];
  detected_onset_month: number | null;
}

export interface Breakdown {
  entity_id: string;
  metric: string;
  unit: string;
  metric_label: string;
  by: string;
  product: string | null;
  groups: (Record<string, string | number | boolean | null> & {
    value: number | null;
    n: number;
    others_value: number | null;
    hidden_small_n: boolean;
  })[];
}

export interface Decision {
  id: number;
  flag_id: string;
  decision: DecisionKind;
  note: string;
  reviewer: string;
  role: Role;
  actor_name: string;
  source: string;
  created_at: string;
}
export type DecisionKind = "escalate" | "coach" | "monitor" | "dismiss";

export interface Case {
  flag: FullFlag;
  advisor_store_id?: string;
  peer_comparison: PeerComparison;
  trend: Trend;
  breakdown: Breakdown;
  example_deals: Record<string, string | number | boolean | null>[];
  method: string;
  decisions: Decision[];
}

export interface Heatmap {
  metric: string;
  unit: string;
  metric_label: string;
  advisors: string[];
  stores?: string[];
  advisor_store: Record<string, string>;
  months: number[];
  cells: { advisor_id: string; month: number; value: number | null; n: number }[];
}

export interface Health {
  deals: number;
  flags: number;
  advisors: number;
  stores: number;
}

export interface RoleOptions {
  stores: string[];
  advisors: string[];
  advisor_store: Record<string, string>;
}

async function get<T>(path: string, params?: Record<string, string | number | undefined>) {
  const q = params
    ? "?" +
      new URLSearchParams(
        Object.entries(params)
          .filter(([, v]) => v !== undefined && v !== "")
          .map(([k, v]) => [k, String(v)]),
      )
    : "";
  const res = await fetch(apiUrl(`${path}${q}`), { headers: roleHeaders() });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => get<Health>("/health"),
  roleOptions: () => get<RoleOptions>("/role-options"),
  flags: (p: { risk_category?: string; store_id?: string; entity_id?: string; status?: "open" | "reviewed"; limit?: number } = {}) =>
    get<{ total_flags: number; matching: number; flags: Flag[] }>("/flags", p),
  case: (id: string) => get<Case>(`/flags/${encodeURIComponent(id)}`),
  heatmap: (metric: string) => get<Heatmap>("/heatmap", { metric }),
  decisions: () => get<{ decisions: Decision[] }>("/decisions"),
  method: (category: string) => get<{ risk_category: string; method: string }>(`/methods/${category}`),
  addDecision: async (body: { flag_id: string; decision: DecisionKind; note: string; source?: "ui" | "chat" }, context: RoleContext = getRoleContext()) => {
    const res = await fetch(apiUrl("/decisions"), {
      method: "POST",
      headers: roleHeaders({ "Content-Type": "application/json" }, context),
      body: JSON.stringify({ reviewer: context.actor_name, source: "ui", ...body }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? "Save failed");
    return (await res.json()) as Decision;
  },
  brief: async (flagId: string, context: RoleContext = getRoleContext()) => {
    const res = await fetch(apiUrl(`/flags/${encodeURIComponent(flagId)}/brief`), { method: "POST", headers: roleHeaders(undefined, context) });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? "Couldn't write the brief");
    return (await res.json()) as WrittenText & { flag_id: string };
  },
  transcribe: async (audio: Blob) => {
    const res = await fetch(apiUrl("/transcribe"), { method: "POST", headers: roleHeaders({ "Content-Type": audio.type || "audio/webm" }), body: audio });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? "Couldn't transcribe");
    return ((await res.json()) as { text: string }).text;
  },
  digest: (intro = false) => get<Digest>("/digest", { intro: intro ? "true" : undefined }),
  runTool: async (name: string, args: Record<string, unknown>) => {
    const res = await fetch(apiUrl("/tools/run"), {
      method: "POST",
      headers: roleHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ name, arguments: args }),
    });
    return (await res.json()) as Record<string, unknown>;
  },
};

// ----------------------------------------------------------------------------- chat
export interface ChatStatus {
  configured: boolean;
  chain: { provider: string; model: string; status: string }[];
}

export interface PendingDecision { flag_id: string; decision: DecisionKind; note: string }

export type ChatEvent =
  | { type: "status"; text: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> }
  | { type: "tool_result"; id: string; name: string; result: Record<string, unknown> }
  | { type: "confirm_needed"; pending_decision: PendingDecision }
  | { type: "answer"; text: string; model: string }
  | { type: "grounding"; checked: string[]; unverified: string[] }
  | { type: "error"; text: string }
  | { type: "done" };

export const chatStatus = () => get<ChatStatus>("/chat/status");

/** POST /api/chat and call onEvent for each server-sent event as it arrives. */
export async function chatStream(
  messages: { role: "user" | "assistant"; content: string }[],
  onEvent: (e: ChatEvent) => void,
  signal?: AbortSignal,
  channel: "text" | "voice" = "text",
) {
  const res = await fetch(apiUrl("/chat"), {
    method: "POST",
    headers: roleHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ messages, channel }),
    signal,
  });
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `${res.status} ${res.statusText}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i);
      buf = buf.slice(i + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)) as ChatEvent);
      }
    }
  }
}

// ----------------------------------------------------------------------------- briefs & digest
export interface WrittenText {
  text: string;
  model: string;
  cached: boolean;
  grounding: { checked: string[]; unverified: string[] };
}

export interface DigestFlag {
  flag_id: string; severity_rank: number; risk_category: string; entity_id: string;
  store_id: string; strength: number; summary: string; onset_month?: number;
}

export interface Digest {
  period: string;
  latest_month: number;
  deals_in_period: number;
  open_flags: number;
  reviewed_flags: number;
  total_flags: number;
  needs_attention: DigestFlag[];
  new_recently: DigestFlag[];
  decisions_by_kind: Record<string, number>;
  escalated: string[];
  watchlist: { advisor_id: string; store_id: string; metric: string; label: string; unit: string;
    before: number; latest_month: number; change: number; n_latest: number }[];
  intro?: WrittenText | null;
}
