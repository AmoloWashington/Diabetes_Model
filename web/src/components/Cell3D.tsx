import { useEffect, useRef, useState } from "react";
import type { CellExplorer } from "@/lib/viz/cell3d";

/** A live 3D beta-cell whose insulin-granule exocytosis follows the given glucose (mg/dl). */
export function Cell3D({ glucose, className }: { glucose: number; className?: string }) {
  const host = useRef<HTMLDivElement>(null);
  const ex = useRef<CellExplorer | null>(null);
  const [failed, setFailed] = useState(false);
  const latest = useRef(glucose);
  latest.current = glucose;
  useEffect(() => {
    let alive = true;
    import("@/lib/viz/cell3d").then(({ CellExplorer }) => {
      if (!alive || !host.current) return;
      try {
        const e = new CellExplorer(host.current);
        e.showLabels = false;
        e.setGlucose(latest.current);
        ex.current = e;
      } catch { setFailed(true); }
    }).catch(() => setFailed(true));
    return () => { alive = false; ex.current?.dispose(); ex.current = null; };
  }, []);
  useEffect(() => { ex.current?.setGlucose(Math.min(400, Math.max(40, glucose))); }, [glucose]);
  if (failed) return null;
  return <div ref={host} className={className ?? "relative"} aria-label="Interactive 3D model of an insulin-making beta-cell" />;
}
