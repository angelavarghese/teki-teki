import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import { AskDrawer } from "./components/AskDrawer";
import { Shell } from "./components/Shell";
import { ActionCenter } from "./pages/ActionCenter";
import { CaseView } from "./pages/CaseView";
import { Decisions, Methods } from "./pages/Decisions";
import { Patterns } from "./pages/Patterns";
import { Queue } from "./pages/Queue";
import { useRoute } from "./router";
import "./styles.css";

function App() {
  const route = useRoute();
  const [ask, setAsk] = useState<{ open: boolean; context?: { flagId: string; category: string } }>({ open: false });
  const askAbout = (flagId: string, category: string) => setAsk({ open: true, context: { flagId, category } });

  let page;
  switch (route.page) {
    case "queue": page = <Queue />; break;
    case "patterns": page = <Patterns />; break;
    case "decisions": page = <Decisions />; break;
    case "methods": page = <Methods />; break;
    case "case": page = <CaseView key={route.flagId} flagId={route.flagId} onAskAbout={askAbout} />; break;
    default: page = <ActionCenter onAskAbout={askAbout} />;
  }
  return (
    <Shell route={route} onAsk={() => setAsk({ open: true })}
      drawer={ask.open ? <AskDrawer key={ask.context?.flagId ?? "general"} context={ask.context} onClose={() => setAsk({ open: false })} /> : null}>
      {page}
    </Shell>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
