import type { ReactNode } from "react";
import type { Route } from "../router";
import { IconBook, IconGrid, IconHome, IconLog, IconQueue, IconSpark } from "./Icons";

const NAV: { page: Route["page"]; href: string; label: string; icon: ReactNode }[] = [
  { page: "home", href: "#/", label: "Action center", icon: <IconHome /> },
  { page: "queue", href: "#/queue", label: "Risk queue", icon: <IconQueue /> },
  { page: "patterns", href: "#/patterns", label: "Patterns", icon: <IconGrid /> },
  { page: "decisions", href: "#/decisions", label: "Decision log", icon: <IconLog /> },
  { page: "methods", href: "#/methods", label: "How it works", icon: <IconBook /> },
];

export function Shell({ route, onAsk, drawer, children }: {
  route: Route; onAsk: () => void; drawer: ReactNode; children: ReactNode;
}) {
  const active = route.page === "case" ? "queue" : route.page;
  return (
    <div className="shell">
      <nav className="rail" aria-label="Main">
        <div className="rail-logo" aria-hidden="true">W</div>
        {NAV.map((n) => (
          <a key={n.page} href={n.href} className={active === n.page ? "active" : ""}
            aria-label={n.label} aria-current={active === n.page ? "page" : undefined}>
            {n.icon}<span className="tip">{n.label}</span>
          </a>
        ))}
      </nav>
      <div className="main">
        <header className="topbar">
          <div className="brand">
            <b>Wide Angle</b>
            <span className="tag">F&amp;I pattern screening · concept for T1</span>
          </div>
          <button className="ask-bar" onClick={onAsk}>
            <span className="spark"><IconSpark /></span>
            Ask anything about your F&amp;I patterns…
          </button>
          <div className="spacer" />
          <span className="muted" style={{ fontSize: 12 }}>Synthetic demo data</span>
          <div className="avatar" title="Compliance lead">CL</div>
        </header>
        <div className="content-wrap">
          <main className="content">{children}</main>
          {drawer}
        </div>
      </div>
    </div>
  );
}
