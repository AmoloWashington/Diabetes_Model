import {
  Activity, BookOpen, BookOpenText, Box, BrainCircuit, ChartSpline, ClipboardCheck, Cpu, Database, Dna, Droplet, FlaskConical, FileText,
  HeartPulse, House, Languages, LayoutDashboard, Menu, MessageCircleQuestion, MessageSquareText, Microscope, Moon, Orbit, Pill,
  Scissors, ScanSearch, Sigma, Sun, TestTubes, Timer, TrendingUp, Users, X, Zap,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { TRANSLATED_ROUTES, useI18n, type Key } from "@/lib/i18n";
import { useMode } from "@/lib/mode";
import { useTheme } from "@/lib/theme";
import { InstallApp } from "./InstallApp";
import { cx } from "./ui";

type Item = { to: string; label: Key; icon: ReactNode; end?: boolean };

export const PATIENT_NAV: Item[] = [
  { to: "/", label: "nav.home", icon: <House />, end: true },
  { to: "/glucose", label: "nav.glucose", icon: <Droplet />, end: true },
  { to: "/check-risk", label: "nav.checkRisk", icon: <ClipboardCheck /> },
  { to: "/labs", label: "nav.labs", icon: <FileText /> },
  { to: "/assistant", label: "nav.ask", icon: <MessageCircleQuestion /> },
  { to: "/learn", label: "nav.learn", icon: <BookOpenText /> },
];

const RESEARCH_NAV: { group: Key | null; items: Item[] }[] = [
  { group: "nav.research", items: [{ to: "/research", label: "nav.researchOverview", icon: <LayoutDashboard /> }, { to: "/methods", label: "nav.math", icon: <Sigma /> }] },
  {
    group: "nav.group.physiology",
    items: [
      { to: "/physiology/meal", label: "nav.meal", icon: <Activity /> },
      { to: "/physiology/beta-cell", label: "nav.betacell", icon: <Timer /> },
      { to: "/physiology/minimal-model", label: "nav.minimal", icon: <FlaskConical /> },
      { to: "/physiology/clinical", label: "nav.clinical", icon: <HeartPulse /> },
      { to: "/physiology/cgm", label: "nav.cgm", icon: <ChartSpline /> },
      { to: "/physiology/forecast", label: "nav.forecast", icon: <TrendingUp /> },
      { to: "/physiology/biophysics", label: "nav.biophysics", icon: <Zap /> },
    ],
  },
  {
    group: "nav.group.cell",
    items: [
      { to: "/cells/explorer", label: "nav.explorer", icon: <ScanSearch /> },
      { to: "/cells", label: "nav.theatre", icon: <Microscope />, end: true },
      { to: "/dna", label: "nav.dna", icon: <Dna /> },
      { to: "/genetics/monogenic", label: "nav.monogenic", icon: <Pill /> },
      { to: "/genetics/crispr", label: "nav.crispr", icon: <Scissors /> },
    ],
  },
  {
    group: "nav.group.rna",
    items: [
      { to: "/rna/sequences", label: "nav.sequences", icon: <TestTubes /> },
      { to: "/rna/predict", label: "nav.predict", icon: <Cpu /> },
      { to: "/rna/structures", label: "nav.structures", icon: <Box /> },
    ],
  },
  {
    group: "nav.group.data",
    items: [
      { to: "/data", label: "nav.datasets", icon: <Database />, end: true },
      { to: "/data/nhanes", label: "nav.nhanes", icon: <Users /> },
      { to: "/risk", label: "nav.risk", icon: <Orbit /> },
      { to: "/assistant", label: "nav.assistant", icon: <BrainCircuit /> },
    ],
  },
];

function Logo() {
  return (
    <NavLink to="/" className="flex items-center gap-2.5">
      <div className="size-9 rounded-xl bg-brand-grad grid place-items-center shadow-card">
        <svg viewBox="0 0 32 32" className="size-5" aria-hidden="true">
          <path d="M16 5c-4.5 6-8 10.2-8 14a8 8 0 0 0 16 0c0-3.8-3.5-8-8-14Z" fill="#fff" fillOpacity=".95" />
          <path d="M12.5 19.5a3.5 3.5 0 0 0 3.5 3.5" stroke="#0b7366" strokeWidth="2" fill="none" strokeLinecap="round" />
        </svg>
      </div>
      <div className="leading-tight">
        <div className="font-display text-[17px] font-extrabold tracking-[-0.02em] text-ink">GlucoLab</div>
      </div>
    </NavLink>
  );
}

function NavItem({ it, onNavigate, big }: { it: Item; onNavigate?: () => void; big?: boolean }) {
  const { t } = useI18n();
  return (
    <NavLink
      to={it.to} end={it.end} onClick={onNavigate}
      className={({ isActive }) => cx(
        "group flex items-center gap-3 rounded-xl px-2.5 transition-colors [&_svg]:shrink-0",
        big ? "h-11 text-[14.5px] font-semibold [&_svg]:size-[18px]" : "h-9 text-[13.5px] [&_svg]:size-4",
        isActive ? "bg-brand-soft text-brand-text" : "text-ink-2 hover:bg-surface-3",
      )}
    >
      {({ isActive }) => (
        <>
          <span className={cx(big && "size-8 rounded-lg grid place-items-center", big && (isActive ? "bg-brand text-white dark:text-[#0a1113]" : "bg-surface-3 text-muted group-hover:text-ink"),
            !big && (isActive ? "text-brand-text" : "text-faint group-hover:text-muted"))}>{it.icon}</span>
          <span className="truncate">{t(it.label)}</span>
        </>
      )}
    </NavLink>
  );
}

function ResearchSwitch() {
  const { research, setResearch } = useMode();
  const { t } = useI18n();
  return (
    <button
      role="switch" aria-checked={research} onClick={() => setResearch(!research)}
      className="w-full flex items-center justify-between gap-3 rounded-xl border border-line bg-surface-2 px-3 py-2.5 text-left hover:border-line-strong transition-colors"
    >
      <span className="min-w-0">
        <span className="flex items-center gap-1.5 text-[13px] font-semibold text-ink"><Microscope className="size-3.5 text-brand-text" />{t("nav.research")}</span>
        <span className="block text-[11.5px] leading-4 text-muted mt-0.5">{t("nav.researchHint")}</span>
      </span>
      <span className={cx("relative inline-flex h-6 w-10 shrink-0 rounded-full transition-colors", research ? "bg-brand" : "bg-line-strong")}>
        <span className={cx("absolute top-0.5 size-5 rounded-full bg-white shadow transition-all", research ? "left-[18px]" : "left-0.5")} />
      </span>
    </button>
  );
}

function Prefs() {
  const { mode, toggle } = useTheme();
  const { lang, setLang, t } = useI18n();
  return (
    <div className="flex items-center gap-1">
      <div className="inline-flex rounded-lg bg-surface-3 p-0.5 text-[12px] font-semibold" role="group" aria-label={t("layout.language")}>
        <Languages className="size-3.5 mx-1.5 my-auto text-muted" aria-hidden="true" />
        {(["en", "sw"] as const).map((l) => (
          <button key={l} onClick={() => setLang(l)} aria-pressed={lang === l}
            className={cx("px-2 h-7 rounded-md transition-colors", lang === l ? "bg-surface text-ink shadow-card" : "text-muted hover:text-ink")}>
            {l === "en" ? "EN" : "SW"}
          </button>
        ))}
      </div>
      <button onClick={toggle} className="size-8 grid place-items-center rounded-lg text-muted hover:bg-surface-3 hover:text-ink" aria-label={t("layout.theme")}>
        {mode === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
      </button>
    </div>
  );
}

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const { research } = useMode();
  const { t } = useI18n();
  return (
    <div className="flex h-full flex-col">
      <div className="px-5 pt-5 pb-5"><Logo /></div>
      <nav className="flex-1 overflow-y-auto px-3 pb-4" aria-label="Main">
        <div className="px-2.5 mb-2 text-[11px] font-bold uppercase tracking-[0.1em] text-faint">{t("nav.forYou")}</div>
        <ul className="flex flex-col gap-1">
          {PATIENT_NAV.map((it) => <li key={it.to}><NavItem it={it} onNavigate={onNavigate} big /></li>)}
        </ul>
        {research && RESEARCH_NAV.map((g, gi) => (
          <div key={gi} className="mt-6">
            {g.group && <div className="px-2.5 mb-1.5 text-[11px] font-bold uppercase tracking-[0.1em] text-faint">{t(g.group)}</div>}
            <ul className="flex flex-col gap-0.5">
              {g.items.map((it) => <li key={it.to + it.label}><NavItem it={it} onNavigate={onNavigate} /></li>)}
            </ul>
          </div>
        ))}
      </nav>
      <div className="border-t border-line px-3 py-3 flex flex-col gap-3">
        <ResearchSwitch />
        <InstallApp />
        <div className="flex items-center justify-between gap-2 px-1">
          <NavLink to="/feedback" onClick={onNavigate} className="flex items-center gap-1.5 text-[12.5px] font-semibold text-brand-text hover:underline">
            <MessageSquareText className="size-3.5" /> {t("layout.feedback")}
          </NavLink>
          <NavLink to="/references" onClick={onNavigate} className="flex items-center gap-1 text-[12px] text-muted hover:text-ink">
            <BookOpen className="size-3.5" /> {t("layout.references")}
          </NavLink>
        </div>
        <div className="px-1"><Prefs /></div>
      </div>
    </div>
  );
}

function BottomNav() {
  const { t } = useI18n();
  const items = PATIENT_NAV.slice(0, 5);
  return (
    <nav className="lg:hidden no-print fixed bottom-0 inset-x-0 z-30 border-t border-line bg-surface/95 backdrop-blur pb-[env(safe-area-inset-bottom)]" aria-label="Quick">
      <ul className="grid grid-cols-5">
        {items.map((it) => (
          <li key={it.to}>
            <NavLink to={it.to} end={it.end}
              className={({ isActive }) => cx("flex flex-col items-center justify-center gap-0.5 h-16 text-[10.5px] font-semibold [&_svg]:size-5",
                isActive ? "text-brand-text" : "text-muted")}>
              {it.icon}
              <span className="truncate max-w-[72px]">{t(it.label)}</span>
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}

export function Layout() {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  const { lang, t } = useI18n();
  useEffect(() => { window.scrollTo(0, 0); setOpen(false); }, [loc.pathname]);
  const translated = TRANSLATED_ROUTES.includes(loc.pathname);
  return (
    <div className="min-h-screen">
      <aside className="no-print hidden lg:block fixed inset-y-0 left-0 w-[264px] border-r border-line bg-surface">
        <Sidebar />
      </aside>
      {/* mobile top bar */}
      <div className="no-print lg:hidden sticky top-0 z-30 flex items-center justify-between h-14 px-4 border-b border-line bg-surface/90 backdrop-blur">
        <Logo />
        <div className="flex items-center gap-1">
          <Prefs />
          <button onClick={() => setOpen(true)} className="size-9 grid place-items-center rounded-xl border border-line" aria-label="Open menu"><Menu className="size-5" /></button>
        </div>
      </div>
      {open && (
        <div className="lg:hidden fixed inset-0 z-40">
          <div className="absolute inset-0 bg-black/30 backdrop-blur-[2px]" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-[288px] bg-surface border-r border-line shadow-pop">
            <button onClick={() => setOpen(false)} className="absolute right-3 top-5 size-8 grid place-items-center rounded-lg text-muted" aria-label="Close menu"><X className="size-5" /></button>
            <Sidebar onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}
      <main className="lg:pl-[264px] pb-20 lg:pb-0">
        <div className="mx-auto max-w-[1200px] px-4 sm:px-6 lg:px-10 py-7 lg:py-10">
          {lang === "sw" && (
            <div className="no-print mb-6 rounded-xl border border-line bg-surface-2 px-4 py-2.5 text-[12.5px] text-ink-2 leading-5">
              {t("layout.draft")}{!translated && <> <b>{t("layout.untranslated")}</b></>}
            </div>
          )}
          <Outlet />
          <footer className="no-print mt-16 pt-6 border-t border-line text-[12px] text-faint flex flex-wrap gap-x-4 gap-y-1 justify-between">
            <span>{t("layout.footer1")}</span>
            <span>{t("layout.footer2")}</span>
          </footer>
        </div>
      </main>
      <BottomNav />
    </div>
  );
}
