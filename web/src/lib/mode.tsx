import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

/** Patient mode is the default. Research tools (models, simulations, datasets) sit behind a switch. */
const Ctx = createContext<{ research: boolean; setResearch: (v: boolean) => void }>({ research: false, setResearch: () => {} });

export function ModeProvider({ children }: { children: ReactNode }) {
  const [research, setResearch] = useState<boolean>(() => {
    try { return localStorage.getItem("glucolab-research") === "1"; } catch { return false; }
  });
  useEffect(() => {
    try { localStorage.setItem("glucolab-research", research ? "1" : "0"); } catch { /* ignore */ }
  }, [research]);
  const value = useMemo(() => ({ research, setResearch }), [research]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export const useMode = () => useContext(Ctx);
