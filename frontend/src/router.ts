// Minimal hash router: #/, #/queue, #/patterns, #/decisions, #/methods, #/case/<flag_id>
import { useEffect, useState } from "react";
import type { Role } from "./api";

export type Route =
  | { page: "home" }
  | { page: "queue" }
  | { page: "patterns" }
  | { page: "decisions" }
  | { page: "methods" }
  | { page: "case"; flagId: string };

export function routeForRole(route: Route, role: Role, advisorId: string): Route {
  if (role !== "advisor") return route;
  if (route.page === "decisions") return { page: "home" };
  if (route.page === "case" && !route.flagId.split(":").includes(advisorId)) return { page: "home" };
  return route;
}

function parse(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/");
  switch (parts[0]) {
    case "queue": return { page: "queue" };
    case "patterns": return { page: "patterns" };
    case "decisions": return { page: "decisions" };
    case "methods": return { page: "methods" };
    case "case": return { page: "case", flagId: decodeURIComponent(parts.slice(1).join("/")) };
    default: return { page: "home" };
  }
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parse(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parse(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

export const caseHref = (flagId: string) => `#/case/${encodeURIComponent(flagId)}`;
export const go = (href: string) => { window.location.hash = href.replace(/^#/, ""); };
