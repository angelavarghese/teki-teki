// Display names, severity levels and number formatting.
import type { Decision, DecisionKind } from "./api";

export const CATEGORY: Record<string, { label: string; short: string }> = {
  new_problem_recent_onset: { label: "Recent rate-markup rise", short: "Drift" },
  rate_markup_gap: { label: "Rate markup gap by age", short: "Fair lending" },
  useless_product: { label: "Unsuitable GAP sales", short: "Suitability" },
  payment_packing: { label: "Payment packing", short: "Process" },
  store_wide_problem: { label: "Store-wide packing", short: "Store-wide" },
  pressure_selling: { label: "Pressure selling", short: "Conduct" },
  skipped_menu: { label: "Skipped product menu", short: "Process" },
  menu_not_recorded: { label: "No digital menu record", short: "Records" },
  overcharging_everyone: { label: "Product overpricing", short: "Pricing" },
  price_discrimination: { label: "Segment price gap", short: "Fair pricing" },
  unknown_pattern: { label: "Unusual deal pattern", short: "Anomaly" },
  high_attach_vs_expected: { label: "Attach above expected", short: "Attach" },
  store_drift: { label: "Store-level drift", short: "Drift" },
};

export const catLabel = (c: string) => CATEGORY[c]?.label ?? c.replace(/_/g, " ");

// Severity from strength (effect / threshold). Status colours always ship with icon + label.
export type Severity = "high" | "elevated" | "watch";
export function severity(strength: number): Severity {
  if (strength >= 2.5) return "high";
  if (strength >= 1.5) return "elevated";
  return "watch";
}
export const SEVERITY_LABEL: Record<Severity, string> = {
  high: "High",
  elevated: "Elevated",
  watch: "Watch",
};

export const DECISION_LABEL: Record<DecisionKind, string> = {
  escalate: "Escalated",
  coach: "Coaching",
  monitor: "Monitoring",
  dismiss: "Dismissed",
};

export const DECISION_HELP: Record<DecisionKind, string> = {
  escalate: "Send to compliance review",
  coach: "Coaching conversation with the advisor",
  monitor: "Watch next month",
  dismiss: "No action (give a reason)",
};

export function latestDecisionByFlag(decisions: Decision[]) {
  const m = new Map<string, Decision>();
  for (const d of decisions) if (!m.has(d.flag_id)) m.set(d.flag_id, d); // list is newest-first
  return m;
}

export const entityLabel = (id: string) => {
  const advisor = id.match(/^(?:adv|advisor)_(\d+)$/);
  if (advisor) return `Advisor ${advisor[1]}`;
  return id.startsWith("store_") ? `Store ${id.slice(6)}` : id;
};

export function fmt(v: number | null | undefined, unit: string, signed = false): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
  const sign = signed && v > 0 ? "+" : "";
  switch (unit) {
    case "$":
      return `${v < 0 ? "-" : sign}$${Math.abs(v).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
    case "pts":
      return `${sign}${v.toFixed(2)} pts`;
    case "share":
      return `${sign}${(v * 100).toFixed(v < 0.1 && v > -0.1 ? 1 : 0)}%`;
    case "ratio":
      return `${v.toFixed(2)}×`;
    default:
      return `${sign}${v.toFixed(2)}`;
  }
}

export const fmtQ = (q: number | null | undefined) =>
  q === null || q === undefined ? "n/a" : q < 0.001 ? "< 0.001" : q.toFixed(3);

export const METRIC_OPTIONS: { value: string; label: string }[] = [
  { value: "rate_residual", label: "Rate markup vs expected" },
  { value: "price_residual", label: "Product price vs expected" },
  { value: "budget_hug_rate", label: "Payments at budget" },
  { value: "attach_oe", label: "Attach vs expected (O/E)" },
  { value: "skipped_menu_rate", label: "Skipped / partial menu" },
  { value: "cancel_90d_rate", label: "90-day cancellations" },
  { value: "unsuitable_gap_rate", label: "Unsuitable GAP" },
  { value: "anomaly_rate", label: "Unusual deals" },
];

/** Engine summaries are written with ids ("adv_31", "store_3") and raw q-values; make them read
 *  like prose for display. The numbers themselves are untouched. */
export const prose = (text: string) =>
  text
    .replace(/\b(?:adv|advisor)_(\d+)/g, "Advisor $1")
    .replace(/\bstore_(\d+)/g, "Store $1")
    .replace(/q=(\d(?:\.\d+)?e-\d+)/g, "q<0.001");
