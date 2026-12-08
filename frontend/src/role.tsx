import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { saveRoleContext } from "./api";

export type Role = "compliance_lead" | "store_manager" | "advisor";
export interface RoleContextValue {
  role: Role;
  actor_name: string;
  store_id: string;
  advisor_id: string;
}

const STORAGE_KEY = "wideangle.role";
const defaults: RoleContextValue = {
  role: "compliance_lead",
  actor_name: "Compliance Lead",
  store_id: "",
  advisor_id: "",
};

export function actorNameFor(role: Role, advisorId: string) {
  if (role === "store_manager") return "Store Manager";
  if (role === "advisor") {
    const number = advisorId.match(/(?:adv|advisor)_(\d+)$/)?.[1] ?? "";
    return number ? `Advisor ${number}` : "Advisor";
  }
  return "Compliance Lead";
}

function normalized(value: RoleContextValue): RoleContextValue {
  return { ...value, actor_name: actorNameFor(value.role, value.advisor_id) };
}

export const RoleContext = createContext<(RoleContextValue & { setContext: (value: RoleContextValue) => void }) | null>(null);

export function loadRoleContext(): RoleContextValue {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    return normalized({
      role: ["compliance_lead", "store_manager", "advisor"].includes(saved.role) ? saved.role : defaults.role,
      actor_name: String(saved.actor_name || defaults.actor_name),
      store_id: String(saved.store_id || ""),
      advisor_id: String(saved.advisor_id || ""),
    });
  } catch {
    return defaults;
  }
}

export function RoleProvider({ children }: { children: ReactNode }) {
  const [value, setValue] = useState<RoleContextValue>(loadRoleContext);
  const setContext = useCallback((next: RoleContextValue) => {
    const nextValue = normalized(next);
    saveRoleContext(nextValue);
    setValue(nextValue);
  }, []);
  useEffect(() => localStorage.setItem(STORAGE_KEY, JSON.stringify(value)), [value]);
  return <RoleContext.Provider value={{ ...value, setContext }}>{children}</RoleContext.Provider>;
}

export function useRole() {
  const context = useContext(RoleContext);
  if (!context) throw new Error("useRole must be used within RoleProvider");
  return context;
}
