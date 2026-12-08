import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { Key } from "./i18n";
import type { LogState, Tag } from "./glucoseStore";

export interface GFlag { code: string; severity: "info" | "warn" | "danger"; title: string; message: string; action?: string; params: Record<string, number | string> }
export interface TagRow { tag: Tag; n: number; mean_mg_dl: number; min_mg_dl: number; max_mg_dl: number; target_mg_dl: [number, number]; in_target_pct: number; below_70: number; above_target: number }
export interface GlucometerResult {
  as_of: string; n_readings: number; first_reading: string | null; last_reading: string | null;
  estimate: null | {
    raw_pct: number; calibrated_pct: number | null; value_pct: number; mmol_mol: number; weighted_mean_mg_dl: number;
    weighted_mean_mmol_l: number; confidence: "good" | "fair"; calibrated: boolean;
  };
  calibration: { offset_pct: number | null; comparisons: { date: string; lab_pct: number; estimate_pct: number | null; gap_pct: number | null; usable: boolean }[] };
  target: { target_pct: number; status: "at_target" | "above_target" | null; note: string };
  warnings: GFlag[]; flags: GFlag[]; by_tag: TagRow[]; summary_days: number; disclaimer: string;
}

export function useGlucometer(log: LogState) {
  const body = {
    readings: log.readings.map(({ time, value, unit, tag }) => ({ time, value, unit, tag })),
    labs: log.labs.map(({ date, hba1c_pct }) => ({ date, hba1c_pct })),
    target_pct: log.targetPct,
  };
  return useQuery({
    queryKey: ["glucometer", body],
    queryFn: () => api.post<GlucometerResult>("/api/glucometer/analyze", body),
    enabled: log.readings.length > 0,
    placeholderData: (prev) => prev,
    staleTime: Infinity,
  });
}

type T = (k: Key, vars?: Record<string, string | number>) => string;

/** Localised text for a backend flag or warning, falling back to the server's English. */
export function flagText(f: GFlag, t: T): { title: string; message: string; action?: string } {
  const p = f.params ?? {};
  const action = f.action?.startsWith("Needs a dose review") ? t("flags.doseReview")
    : f.action === "Contact your clinic." ? t("flags.contact")
    : f.action === "Discuss with your clinician." ? t("flags.discuss")
    : f.action?.startsWith("Keep logging") ? t("flags.keepLogging") : f.action;
  switch (f.code) {
    case "lows":
      return { title: t(Number(p.n_very_low) > 0 ? "flag.lows.tv" : "flag.lows.t"), action,
        message: Number(p.n_very_low) > 0 ? t("flag.lows.mv", { n: p.n, days: p.days, v: p.n_very_low }) : t("flag.lows.m", { n: p.n, days: p.days }) };
    case "high_fasting": return { title: t("flag.high_fasting.t"), message: t("flag.high_fasting.m", { n: p.n_days }), action };
    case "after_meal_spikes": return { title: t("flag.after_meal_spikes.t"), message: t("flag.after_meal_spikes.m", { n: p.n, days: p.days }), action };
    case "very_high": return { title: t("flag.very_high.t"), message: t("flag.very_high.m", { n: p.n, days: p.days }), action };
    case "mostly_fasting": return { title: t("warn.mostly_fasting.t"), message: t("warn.mostly_fasting.m", { pct: p.pct }) };
    case "few_recent": return { title: t("warn.few_recent.t"), message: t("warn.few_recent.m") };
    case "insufficient": return { title: t("warn.insufficient.t"), message: t("warn.insufficient.m", { min: p.min_n, days: p.min_days, n: p.n }) };
    case "lab_gap_persistent":
      return { title: t("warn.lab_gap_persistent.t"), action,
        message: t(p.direction === "lab_lower" ? "warn.lab_gap_persistent.lower" : "warn.lab_gap_persistent.higher") };
    case "lab_gap_single": return { title: t("warn.lab_gap_single.t"), message: t("warn.lab_gap_single.m"), action };
    default: return { title: f.title, message: f.message, action };
  }
}
