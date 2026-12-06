// Charts. Colours: series-1 (entity) #338ced, series-2 (comparison) #e76624, reference = dashed
// neutral line. Validated for CVD separation and contrast on the dark surface #111a2e.
// One y-axis per chart, recessive grid, legend for >= 2 series, hover tooltips on every mark.
import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip,
  XAxis, YAxis,
} from "recharts";
import type { Breakdown, Trend } from "../api";
import { entityLabel, fmt } from "../labels";

const AXIS = { stroke: "var(--axis)", tick: { fill: "var(--text-muted)", fontSize: 12 }, tickLine: false };

function TipBox({ rows, title }: { title: string; rows: [string, string, string?][] }) {
  return (
    <div className="tooltip" style={{ position: "static" }}>
      <b>{title}</b>
      {rows.map(([k, v, color]) => (
        <div key={k}>
          {color && <span className="sw" style={{ display: "inline-block", width: 8, height: 8, borderRadius: 2, background: color, marginRight: 6 }} />}
          {k}: <span className="tabnum">{v}</span>
        </div>
      ))}
    </div>
  );
}

export function TrendChart({ trend }: { trend: Trend }) {
  const data = trend.months.map((m) => ({ ...m, label: `M${m.month}` }));
  const onset = trend.detected_onset_month;
  return (
    <div>
      <div className="chart-legend" style={{ marginBottom: 8 }}>
        <span><span className="sw" style={{ background: "var(--series-1)" }} />{entityLabel(trend.entity_id)}</span>
        <span><span className="sw-line" />Peer median</span>
        {onset && <span>Detected onset: month {onset}</span>}
      </div>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 4 }}>
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis dataKey="label" {...AXIS} />
          <YAxis {...AXIS} width={64} tickFormatter={(v: number) => fmt(v, trend.unit)} />
          {onset && <ReferenceLine x={`M${onset}`} stroke="var(--accent)" strokeDasharray="4 3"
            label={{ value: "onset", fill: "var(--accent)", fontSize: 11, position: "insideTopRight" }} />}
          <Tooltip cursor={{ stroke: "var(--axis)" }} content={({ active, payload, label }) =>
            active && payload?.length ? (
              <TipBox title={`Month ${String(label).slice(1)}`} rows={[
                [entityLabel(trend.entity_id), `${fmt(payload[0].payload.value, trend.unit)} (n=${payload[0].payload.n})`, "var(--series-1)"],
                ["Peer median", fmt(payload[0].payload.peer_median, trend.unit)],
              ]} />
            ) : null} />
          <Line dataKey="peer_median" stroke="var(--reference)" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
          <Line dataKey="value" stroke="var(--series-1)" strokeWidth={2}
            dot={{ r: 4, fill: "var(--series-1)", stroke: "var(--surface-1)", strokeWidth: 2 }}
            activeDot={{ r: 6 }} isAnimationActive={false} connectNulls />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BreakdownChart({ breakdown }: { breakdown: Breakdown }) {
  const by = breakdown.by;
  const hasOthers = breakdown.groups.some((g) => g.others_value !== null);
  const data = breakdown.groups.map((g) => ({
    group: by === "month" ? `M${g[by]}` : by === "advisor_id" ? entityLabel(String(g[by])) : String(g[by]),
    value: g.value, others: g.others_value, n: g.n, hidden: g.hidden_small_n,
  }));
  return (
    <div>
      <div className="chart-legend" style={{ marginBottom: 8 }}>
        <span><span className="sw" style={{ background: "var(--series-1)" }} />{entityLabel(breakdown.entity_id)}</span>
        {hasOthers && <span><span className="sw" style={{ background: "var(--series-2)" }} />Everyone else</span>}
        {breakdown.product && <span>Product: {breakdown.product}</span>}
      </div>
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 4 }} barGap={2} barCategoryGap="22%">
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis dataKey="group" {...AXIS} interval={0} fontSize={11} />
          <YAxis {...AXIS} width={64} tickFormatter={(v: number) => fmt(v, breakdown.unit)} />
          <ReferenceLine y={0} stroke="var(--axis)" />
          <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={({ active, payload }) =>
            active && payload?.length ? (
              <TipBox title={payload[0].payload.group} rows={[
                [entityLabel(breakdown.entity_id), payload[0].payload.hidden ? `too few deals (n=${payload[0].payload.n})` : `${fmt(payload[0].payload.value, breakdown.unit)} (n=${payload[0].payload.n})`, "var(--series-1)"],
                ...(hasOthers ? [["Everyone else", fmt(payload[0].payload.others, breakdown.unit), "var(--series-2)"] as [string, string, string]] : []),
              ]} />
            ) : null} />
          <Bar dataKey="value" fill="var(--series-1)" radius={[4, 4, 0, 0]} maxBarSize={36} isAnimationActive={false} />
          {hasOthers && <Bar dataKey="others" fill="var(--series-2)" radius={[4, 4, 0, 0]} maxBarSize={36} isAnimationActive={false} />}
        </BarChart>
      </ResponsiveContainer>
      <div className="muted" style={{ fontSize: 12 }}>{breakdown.metric_label}. Groups under 5 deals are hidden.</div>
    </div>
  );
}

// ---------------------------------------------------------------- heatmap colour scales
function hex(h: string) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function mix(a: string, b: string, t: number) {
  const [x, y] = [hex(a), hex(b)];
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * Math.max(0, Math.min(1, t)))).join(",")})`;
}
const MID = "#2b3448";      // neutral midpoint on the dark surface (no hue)
const LOW = "#338ced";      // below expectation (blue arm)
const HIGH = "#eb6263";     // above expectation (red arm)
const SEQ_0 = "#1b2742";    // near zero recedes to the surface
const SEQ_1 = "#6aabf1";    // high magnitude

export function colourScale(metric: string, values: number[]) {
  const diverging = ["rate_residual", "price_residual", "attach_oe"].includes(metric);
  const centre = metric === "attach_oe" ? 1 : 0;
  if (diverging) {
    const span = Math.max(...values.map((v) => Math.abs(v - centre)), 1e-9);
    return {
      diverging, centre, span,
      colour: (v: number) => (v >= centre ? mix(MID, HIGH, (v - centre) / span) : mix(MID, LOW, (centre - v) / span)),
      gradient: `linear-gradient(90deg, ${LOW}, ${MID}, ${HIGH})`,
    };
  }
  const max = Math.max(...values, 1e-9);
  return {
    diverging, centre: 0, span: max,
    colour: (v: number) => mix(SEQ_0, SEQ_1, v / max),
    gradient: `linear-gradient(90deg, ${SEQ_0}, ${SEQ_1})`,
  };
}
