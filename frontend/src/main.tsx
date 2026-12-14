import { lazy, StrictMode, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { AskDrawer } from "./components/AskDrawer";
import { Shell } from "./components/Shell";
import { ActionCenter } from "./pages/ActionCenter";
// CaseView and Patterns pull in recharts, so load them only when opened.
const CaseView = lazy(() => import("./pages/CaseView").then((m) => ({ default: m.CaseView })));
import { Decisions, Methods } from "./pages/Decisions";
const Patterns = lazy(() => import("./pages/Patterns").then((m) => ({ default: m.Patterns })));
import { Queue } from "./pages/Queue";
import { go, routeForRole, useRoute } from "./router";
import { RoleProvider } from "./role";
import { useRole } from "./role";
import "./styles.css";

function App() {
  const route = useRoute();
  const { role, store_id, advisor_id } = useRole();
  const allowedRoute = routeForRole(route, role, advisor_id);
  useEffect(() => {
    if (allowedRoute.page !== route.page) go("#/");
  }, [allowedRoute.page, route.page]);
  const [ask, setAsk] = useState<{ open: boolean; context?: { flagId: string; category: string } }>({ open: false });
  const askAbout = (flagId: string, category: string) => setAsk({ open: true, context: { flagId, category } });

  let page;
  switch (allowedRoute.page) {
    case "queue": page = <Queue />; break;
    case "patterns": page = <Patterns />; break;
    case "decisions": page = <Decisions />; break;
    case "methods": page = <Methods />; break;
    case "case": page = <CaseView key={allowedRoute.flagId} flagId={allowedRoute.flagId} onAskAbout={askAbout} />; break;
    default: page = <ActionCenter onAskAbout={askAbout} />;
  }
  return (
    <Shell route={allowedRoute} onAsk={() => setAsk({ open: true })}
      drawer={ask.open ? <AskDrawer key={`${role}:${store_id}:${advisor_id}:${ask.context?.flagId ?? "general"}`} context={ask.context} onClose={() => setAsk({ open: false })} /> : null}>
      <Suspense fallback={<p className="muted">Loading…</p>}>{page}</Suspense>
    </Shell>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode><RoleProvider><App /></RoleProvider></StrictMode>,
);
