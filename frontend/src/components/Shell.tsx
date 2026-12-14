import { useEffect, useState, type ReactNode } from "react";
import type { Route } from "../router";
import { api, type Role } from "../api";
import { useRole } from "../role";
import { useAsync } from "../useAsync";
import { IconBook, IconGrid, IconHome, IconLog, IconQueue, IconSpark } from "./Icons";

const NAV: { page: Route["page"]; href: string; label: string; icon: ReactNode }[] = [
  { page: "home", href: "#/", label: "Action center", icon: <IconHome /> },
  { page: "queue", href: "#/queue", label: "Risk queue", icon: <IconQueue /> },
  { page: "patterns", href: "#/patterns", label: "Patterns", icon: <IconGrid /> },
  { page: "decisions", href: "#/decisions", label: "Decision log", icon: <IconLog /> },
  { page: "methods", href: "#/methods", label: "How it works", icon: <IconBook /> },
];

/** Shows a note if the API takes over 3 s to answer (Render free tier waking up). */
function WakeBanner() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    let done = false;
    const timer = setTimeout(() => { if (!done) setSlow(true); }, 3000);
    api.health().catch(() => undefined).finally(() => {
      done = true;
      clearTimeout(timer);
      setSlow(false);
    });
    return () => clearTimeout(timer);
  }, []);
  if (!slow) return null;
  return (
    <div className="wake-banner" role="status">
      Starting the server. This takes about 30 seconds on the first visit.
    </div>
  );
}

export function Shell({ route, onAsk, drawer, children }: {
  route: Route; onAsk: () => void; drawer: ReactNode; children: ReactNode;
}) {
  const active = route.page === "case" ? "queue" : route.page;
  const roleOptions = useAsync(api.roleOptions, []);
  const { role, actor_name, store_id, advisor_id, setContext } = useRole();
  useEffect(() => {
    if (!roleOptions.data) return;
    if (role === "store_manager" && !roleOptions.data.stores.includes(store_id)) {
      setContext({ role, actor_name, store_id: roleOptions.data.stores[0] ?? "", advisor_id });
    }
    if (role === "advisor" && !roleOptions.data.advisors.includes(advisor_id)) {
      setContext({ role, actor_name, store_id, advisor_id: roleOptions.data.advisors[0] ?? "" });
    }
  }, [roleOptions.data, role, actor_name, store_id, advisor_id, setContext]);
  const changeRole = (nextRole: Role) => setContext({
    role: nextRole,
    actor_name,
    store_id: nextRole === "store_manager" ? roleOptions.data?.stores[0] ?? store_id : store_id,
    advisor_id: nextRole === "advisor" ? roleOptions.data?.advisors[0] ?? advisor_id : advisor_id,
  });
  const avatarLabel = role === "compliance_lead" ? "CL" : role === "store_manager" ? "SM"
    : `A${advisor_id.match(/(?:adv|advisor)_(\d+)$/)?.[1] ?? ""}`;
  return (
    <div className="shell">
      <nav className="rail" aria-label="Main">
        <div className="rail-logo" aria-hidden="true">W</div>
        {NAV.filter((n) => role !== "advisor" || n.page !== "decisions").map((n) => (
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
            <span className="tag">F&amp;I Auditing</span>
          </div>
          <button className="ask-bar" onClick={onAsk}>
            <span className="spark"><IconSpark /></span>
            Ask anything about your F&amp;I patterns…
          </button>
          <div className="spacer" />
          <div className="row role-controls" style={{ gap: 6 }}>
            <label className="sr-only" htmlFor="active-role">Active role</label>
            <select id="active-role" aria-label="Active role" value={role}
              onChange={(e) => changeRole(e.target.value as Role)}>
              <option value="compliance_lead">Compliance lead</option>
              <option value="store_manager">Store manager</option>
              <option value="advisor">Advisor</option>
            </select>
            {role === "store_manager" && <>
              <label className="sr-only" htmlFor="assigned-store">Assigned store</label>
              <select id="assigned-store" aria-label="Assigned store" value={store_id}
                onChange={(e) => setContext({ role, actor_name, store_id: e.target.value, advisor_id })}>
                {(roleOptions.data?.stores ?? []).map((id) => <option key={id} value={id}>{id.replace("store_", "Store ")}</option>)}
              </select>
            </>}
            {role === "advisor" && <>
              <label className="sr-only" htmlFor="assigned-advisor">Assigned advisor</label>
              <select id="assigned-advisor" aria-label="Assigned advisor" value={advisor_id}
                onChange={(e) => setContext({ role, actor_name, store_id, advisor_id: e.target.value })}>
                {(roleOptions.data?.advisors ?? []).map((id) => <option key={id} value={id}>{id.replace("adv_", "Advisor ")}</option>)}
              </select>
            </>}
          </div>
          <div className="avatar" title={actor_name}>{avatarLabel}</div>
        </header>
        <WakeBanner />
        <div className="content-wrap">
          <main className="content">{children}</main>
          {drawer}
        </div>
      </div>
    </div>
  );
}
