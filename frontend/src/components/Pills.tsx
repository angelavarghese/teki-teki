import type { Decision } from "../api";
import { CATEGORY, DECISION_LABEL, SEVERITY_LABEL, severity } from "../labels";
import { IconAlert, IconCheck, IconEye, IconUp } from "./Icons";

export function SeverityPill({ strength }: { strength: number }) {
  const s = severity(strength);
  const Icon = s === "high" ? IconAlert : s === "elevated" ? IconUp : IconEye;
  return (
    <span className={`pill sev-${s}`} title={`Strength ${strength.toFixed(2)}× the threshold`}>
      <Icon /> {SEVERITY_LABEL[s]}
    </span>
  );
}

export function CategoryPill({ category }: { category: string }) {
  return <span className="pill pill-cat">{CATEGORY[category]?.short ?? category}</span>;
}

export function StatusPill({ decision }: { decision?: Decision }) {
  if (!decision) return <span className="pill pill-open">Open</span>;
  return (
    <span className={`pill pill-${decision.decision}`} title={decision.note || undefined}>
      <IconCheck /> {DECISION_LABEL[decision.decision]}
    </span>
  );
}
