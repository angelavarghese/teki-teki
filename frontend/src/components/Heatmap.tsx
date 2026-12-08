// Advisors x months grid (the deck's cover-slide picture, from real numbers).
import { useState, type ReactNode } from "react";
import type { Flag, Heatmap as HeatmapData } from "../api";
import { caseHref, go } from "../router";
import { entityLabel, fmt, severity } from "../labels";
import { colourScale } from "./Charts";

export function Heatmap({ data, flags }: { data: HeatmapData; flags: Flag[] }) {
  const [tip, setTip] = useState<{ x: number; y: number; html: string[] } | null>(null);
  const values = data.cells.map((c) => c.value).filter((v): v is number => v !== null);
  const scale = colourScale(data.metric, values);
  const cell = new Map(data.cells.map((c) => [`${c.advisor_id}|${c.month}`, c]));
  const topFlag = new Map<string, Flag>();
  for (const f of flags) if (f.scope !== "store" && !topFlag.has(f.entity_id)) topFlag.set(f.entity_id, f);

  const byStore = new Map<string, string[]>();
  for (const a of [...data.advisors].sort(naturalEntitySort)) {
    const s = data.advisor_store[a];
    byStore.set(s, [...(byStore.get(s) ?? []), a]);
  }
  const storeOrder = data.stores ?? [...byStore.keys()].sort(naturalEntitySort);
  const orderedStores = storeOrder
    .filter((store) => byStore.has(store))
    .map((store) => [store, byStore.get(store)!] as [string, string[]]);
  const cols = `120px repeat(${data.months.length}, minmax(28px, 1fr))`;

  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
        <div className="legend-ramp">
          <span>{scale.diverging ? "below expected" : "low"}</span>
          <span className="bar" style={{ background: scale.gradient }} />
          <span>{scale.diverging ? "above expected" : "high"}</span>
        </div>
        <div className="legend-ramp"><span style={{ width: 10, height: 10, border: "2px solid var(--accent)", borderRadius: 3, display: "inline-block" }} /> month on or after a detected onset</div>
      </div>
      <div className="heat" style={{ gridTemplateColumns: cols }} onMouseLeave={() => setTip(null)}>
        <div />
        {data.months.map((m) => <div key={m} className="collabel">M{m}</div>)}
        {orderedStores.map(([store, advisors]) => (
          <FragmentRows key={store} store={store}>
            {advisors.map((a) => {
              const f = topFlag.get(a);
              return [
                <div key={`${a}-l`} className="rowlabel" title={f ? f.summary : undefined}
                  onClick={() => f && go(caseHref(f.flag_id))}>
                  {f && <span className={`pill sev-${severity(f.strength)}`} style={{ padding: "0 6px", fontSize: 10 }}>flag</span>}
                  {entityLabel(a)}
                </div>,
                ...data.months.map((m) => {
                  const c = cell.get(`${a}|${m}`);
                  const v = c?.value ?? null;
                  const onsetHit = f?.onset_month != null && m >= f.onset_month;
                  return (
                    <div key={`${a}-${m}`} className={`cell${onsetHit ? " flagged" : ""}`}
                      style={{ background: v === null ? "var(--surface-2)" : scale.colour(v) }}
                      onMouseMove={(e) => setTip({ x: e.clientX + 14, y: e.clientY + 14, html: [
                        `${entityLabel(a)} · month ${m}`,
                        `${data.metric_label}: ${fmt(v, data.unit, scale.diverging && data.metric !== "attach_oe")}`,
                        `n = ${c?.n ?? 0} deals`,
                      ] })} />
                  );
                }),
              ];
            })}
          </FragmentRows>
        ))}
      </div>
      {tip && (
        <div className="tooltip" style={{ left: tip.x, top: tip.y }}>
          <b>{tip.html[0]}</b><div className="tabnum">{tip.html[1]}</div><div className="muted">{tip.html[2]}</div>
        </div>
      )}
    </div>
  );
}

function FragmentRows({ store, children }: { store: string; children: ReactNode }) {
  return (<>
    <div className="storelabel">{entityLabel(store)}</div>
    {children}
  </>);
}

function naturalEntitySort(a: string, b: string) {
  const numbers = (value: string) => value.match(/\d+/g)?.map(Number) ?? [];
  const aa = numbers(a);
  const bb = numbers(b);
  for (let i = 0; i < Math.max(aa.length, bb.length); i += 1) {
    const ai = aa[i] ?? -1;
    const bi = bb[i] ?? -1;
    if (ai !== bi) return ai - bi;
  }
  return a.localeCompare(b);
}
