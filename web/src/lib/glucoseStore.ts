import { useSyncExternalStore } from "react";

/* The patient's glucometer log lives in this browser (localStorage). It is sent to the server only
   to compute the estimate and flags, and the server does not keep it. */

export type Tag = "fasting" | "before_meal" | "after_meal" | "bedtime" | "other";
export type Unit = "mg/dl" | "mmol/l";
export const TAGS: Tag[] = ["fasting", "before_meal", "after_meal", "bedtime", "other"];
export const MGDL_PER_MMOLL = 18.016;

export interface Reading { id: string; time: string; value: number; unit: Unit; tag: Tag; note?: string }
export interface Lab { id: string; date: string; hba1c_pct: number }
export interface LogState { readings: Reading[]; labs: Lab[]; unit: Unit; targetPct: number; name: string; questions: string }

const KEY = "glucolab-glucose-log-v1";
const EMPTY: LogState = { readings: [], labs: [], unit: "mg/dl", targetPct: 7, name: "", questions: "" };

let state: LogState = load();
const listeners = new Set<() => void>();

function load(): LogState {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return { ...EMPTY, ...JSON.parse(raw) };
  } catch { /* storage unavailable or corrupt */ }
  return EMPTY;
}

function set(next: Partial<LogState>) {
  state = { ...state, ...next };
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* ignore */ }
  listeners.forEach((l) => l());
}

const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
const byTime = (a: Reading, b: Reading) => a.time.localeCompare(b.time);

export const glucoseLog = {
  addReading: (r: Omit<Reading, "id">) => set({ readings: [...state.readings, { ...r, id: uid() }].sort(byTime) }),
  addReadings: (rs: Omit<Reading, "id">[]) => set({ readings: [...state.readings, ...rs.map((r) => ({ ...r, id: uid() }))].sort(byTime) }),
  removeReading: (id: string) => set({ readings: state.readings.filter((r) => r.id !== id) }),
  clearReadings: () => set({ readings: [] }),
  addLab: (l: Omit<Lab, "id">) => set({ labs: [...state.labs, { ...l, id: uid() }].sort((a, b) => a.date.localeCompare(b.date)) }),
  removeLab: (id: string) => set({ labs: state.labs.filter((l) => l.id !== id) }),
  setUnit: (unit: Unit) => set({ unit }),
  setTarget: (targetPct: number) => set({ targetPct }),
  setName: (name: string) => set({ name }),
  setQuestions: (questions: string) => set({ questions }),
  loadDemo: () => set({ readings: demoReadings(), labs: state.labs }),
};

export function useGlucoseLog(): LogState {
  return useSyncExternalStore(
    (cb) => { listeners.add(cb); return () => listeners.delete(cb); },
    () => state,
    () => state,
  );
}

// ------------------------------------------------------------------ units & formatting

export const toMgdl = (v: number, u: Unit) => (u === "mmol/l" ? v * MGDL_PER_MMOLL : v);
export const fromMgdl = (mg: number, u: Unit) => (u === "mmol/l" ? mg / MGDL_PER_MMOLL : mg);
export const showGlucose = (mg: number, u: Unit) => (u === "mmol/l" ? (mg / MGDL_PER_MMOLL).toFixed(1) : Math.round(mg).toString());

export const localIso = (d: Date) => {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`;
};

export const prettyDate = (iso: string, lang: string, withTime = true) =>
  new Date(iso).toLocaleString(lang === "sw" ? "sw-KE" : "en-GB", withTime
    ? { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }
    : { day: "numeric", month: "short", year: "numeric" });

// ------------------------------------------------------------------ CSV

function guessTag(s: string): Tag {
  const x = s.toLowerCase();
  if (/fast|kufunga|bila kula|morning|asubuhi/.test(x)) return "fasting";
  if (/before|pre|kabla/.test(x)) return "before_meal";
  if (/after|post|baada|2h|pp/.test(x)) return "after_meal";
  if (/bed|night|kulala|usiku/.test(x)) return "bedtime";
  return "other";
}

function splitRow(line: string, sep: string): string[] {
  const out: string[] = []; let cur = ""; let q = false;
  for (const ch of line) {
    if (ch === '"') q = !q;
    else if (ch === sep && !q) { out.push(cur.trim()); cur = ""; }
    else cur += ch;
  }
  out.push(cur.trim());
  return out;
}

/** Parse a simple glucometer CSV: a date/time column (or separate date and time), a reading, optional tag. */
export function parseCsv(text: string): Omit<Reading, "id">[] {
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  if (lines.length < 2) throw new Error("the file has no rows");
  const sep = (lines[0].match(/;/g)?.length ?? 0) > (lines[0].match(/,/g)?.length ?? 0) ? ";" : lines[0].includes("\t") ? "\t" : ",";
  const head = splitRow(lines[0], sep).map((h) => h.toLowerCase());
  const find = (re: RegExp) => head.findIndex((h) => re.test(h));
  const iDT = find(/date.?time|timestamp|tarehe.?na.?saa/);
  const iDate = iDT >= 0 ? iDT : find(/date|tarehe|day/);
  const iTime = iDT >= 0 ? -1 : find(/^time$|^saa$|time/);
  const iVal = find(/glucose|reading|value|sugar|bg|kipimo|sukari|mg|mmol/);
  const iTag = find(/tag|when|type|meal|context|wakati/);
  if (iDate < 0 || iVal < 0) throw new Error("need a date column and a reading column");
  const headerUnit: Unit | null = head[iVal].includes("mmol") ? "mmol/l" : head[iVal].includes("mg") ? "mg/dl" : null;
  const rows: Omit<Reading, "id">[] = [];
  for (const line of lines.slice(1)) {
    const c = splitRow(line, sep);
    const value = parseFloat((c[iVal] ?? "").replace(",", "."));
    if (!Number.isFinite(value) || value <= 0) continue;
    const when = iTime >= 0 ? `${c[iDate]} ${c[iTime]}` : c[iDate];
    const d = new Date(when.replace(" ", "T"));
    const d2 = Number.isNaN(d.getTime()) ? new Date(when) : d;
    if (Number.isNaN(d2.getTime())) continue;
    rows.push({ time: localIso(d2), value, unit: headerUnit ?? (value < 35 ? "mmol/l" : "mg/dl"), tag: iTag >= 0 ? guessTag(c[iTag] ?? "") : "other" });
  }
  if (!rows.length) throw new Error("no readable rows");
  return rows;
}

export function toCsv(rs: Reading[]): string {
  const esc = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
  return ["datetime,reading,unit,when,note", ...rs.map((r) => [r.time, r.value, r.unit, r.tag, esc(r.note ?? "")].join(","))].join("\n");
}

// ------------------------------------------------------------------ demo data

/** Six weeks of plausible readings for someone above target, with a few after-meal spikes. */
function demoReadings(): Reading[] {
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const out: Reading[] = [];
  const now = new Date();
  for (let d = 42; d >= 0; d--) {
    const day = new Date(now); day.setDate(now.getDate() - d);
    const drift = d > 21 ? 15 : 0;
    const plan: [Tag, number, number][] = [["fasting", 7, 138 + drift], ["after_meal", 14, 182 + drift], ["bedtime", 21, 152 + drift]];
    for (const [tag, hour, base] of plan) {
      if (tag !== "fasting" && rnd() < 0.35) continue;
      const t = new Date(day); t.setHours(hour, Math.floor(rnd() * 50), 0, 0);
      if (t > now) continue;
      out.push({ id: uid(), time: localIso(t), value: Math.round(base + (rnd() - 0.5) * 50), unit: "mg/dl", tag });
    }
  }
  return out.sort(byTime);
}
