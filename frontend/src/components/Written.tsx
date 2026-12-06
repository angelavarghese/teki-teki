// Shared pieces for AI-written text: a tiny safe markdown renderer (bold, code, lists) and the
// grounding badge (numbers in the text checked against the data the model was given).
import { Fragment, type ReactNode } from "react";

export interface GroundingResult { checked: string[]; unverified: string[] }

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) return <b key={i}>{part.slice(2, -2)}</b>;
    if (part.startsWith("`") && part.endsWith("`")) return <code key={i}>{part.slice(1, -1)}</code>;
    return <Fragment key={i}>{part}</Fragment>;
  });
}

export function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((it, i) => <li key={i}>{inline(it)}</li>);
    blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
    list = null;
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const num = line.match(/^\d+[.)]\s+(.*)$/);
    if (bullet || num) {
      const ordered = !!num;
      if (!list || list.ordered !== ordered) { flush(); list = { ordered, items: [] }; }
      list.items.push((bullet ?? num)![1]);
    } else if (!line) {
      flush();
    } else if (list && raw.startsWith("  ")) {
      list.items[list.items.length - 1] += " " + line; // continuation of a list item
    } else {
      flush();
      const h = line.match(/^#{1,4}\s+(.*)$/);
      blocks.push(<p key={blocks.length}>{h ? <b>{inline(h[1])}</b> : inline(line)}</p>);
    }
  }
  flush();
  return <div className="md">{blocks}</div>;
}

export function Grounding({ g }: { g: GroundingResult }) {
  if (g.unverified.length)
    return <div className="ground warn" title="These numbers in the answer were not found in any tool result. Check them before relying on them.">
      ⚠ Couldn't trace {g.unverified.join(", ")} to the data. Check before relying on it.</div>;
  if (!g.checked.length) return <div className="ground">No figures in this answer.</div>;
  return <div className="ground ok" title={`Checked: ${g.checked.join(", ")}`}>
    ✓ {g.checked.length} {g.checked.length === 1 ? "number" : "numbers"} checked against the data</div>;
}

