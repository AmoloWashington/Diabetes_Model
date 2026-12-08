import { ArrowRight, BookOpenText, ClipboardCheck, Droplet, FileText, Lock, MessageCircleQuestion, Plus, Printer, ShieldCheck, Sparkles } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { EstimateGauge, FlagCard } from "@/components/glucose";
import { cx, Spinner } from "@/components/ui";
import { glucoseLog, prettyDate, showGlucose, toMgdl, useGlucoseLog } from "@/lib/glucoseStore";
import { useGlucometer } from "@/lib/glucometer";
import { useI18n, type Key } from "@/lib/i18n";

function Action({ to, icon, title, text, tint }: { to: string; icon: ReactNode; title: Key; text: Key; tint: string }) {
  const { t } = useI18n();
  return (
    <Link to={to} className="group relative bg-surface border border-line rounded-2xl p-5 shadow-card hover:shadow-pop hover:-translate-y-0.5 hover:border-line-strong transition-all flex flex-col">
      <div className="size-11 rounded-xl grid place-items-center [&_svg]:size-5" style={{ background: `color-mix(in srgb, ${tint} 14%, transparent)`, color: tint }}>{icon}</div>
      <h3 className="mt-4 text-[16px] font-bold text-ink flex items-center gap-1.5">
        {t(title)} <ArrowRight className="size-4 text-faint group-hover:text-brand-text group-hover:translate-x-0.5 transition" />
      </h3>
      <p className="text-[13.5px] text-muted mt-1 leading-[1.4rem]">{t(text)}</p>
    </Link>
  );
}

function YourNumbers() {
  const { t, lang } = useI18n();
  const log = useGlucoseLog();
  const q = useGlucometer(log);
  const last = log.readings.at(-1);
  if (!log.readings.length) {
    return (
      <div className="flex flex-col items-start gap-4">
        <div className="size-12 rounded-2xl bg-white/15 grid place-items-center"><Droplet className="size-6" /></div>
        <div>
          <div className="text-[13px] font-semibold text-white/80 uppercase tracking-[0.08em]">{t("home.estTitle")}</div>
          <p className="text-[15px] text-white/90 mt-1.5 leading-6 max-w-sm">{t("home.estNone")}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link to="/glucose?add=1" className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl bg-white text-[#0b5f55] font-bold text-[14px] hover:bg-white/90 shadow-card">
            <Plus className="size-4" /> {t("home.addReading")}
          </Link>
          <button onClick={() => glucoseLog.loadDemo()} className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl border border-white/30 text-white font-semibold text-[14px] hover:bg-white/10">
            <Sparkles className="size-4" /> {t("home.tryDemo")}
          </button>
        </div>
      </div>
    );
  }
  const r = q.data;
  return (
    <div className="rounded-2xl bg-surface text-ink p-5 shadow-pop">
      <div className="flex items-center justify-between gap-3 mb-4">
        <div className="text-[12px] font-bold uppercase tracking-[0.08em] text-muted">{t("home.estTitle")}</div>
        <Link to="/glucose" className="text-[12.5px] font-semibold text-brand-text hover:underline inline-flex items-center gap-1">{t("home.openLog")} <ArrowRight className="size-3.5" /></Link>
      </div>
      {!r ? <Spinner /> : r.estimate ? <EstimateGauge r={r} unit={log.unit} compact /> : (
        <p className="text-[14px] text-ink-2">{t("home.estNone")}</p>
      )}
      <div className="mt-4 pt-4 border-t border-line flex flex-wrap items-center justify-between gap-2 text-[12.5px] text-muted">
        <span>{t("home.readingsCount", { n: log.readings.length })}</span>
        {last && <span>{t("home.lastReading")}: <b className="text-ink num">{showGlucose(toMgdl(last.value, last.unit), log.unit)} {log.unit}</b> · {prettyDate(last.time, lang)}</span>}
      </div>
    </div>
  );
}

export default function PatientHome() {
  const { t } = useI18n();
  const log = useGlucoseLog();
  const q = useGlucometer(log);
  const flags = q.data?.flags ?? [];
  return (
    <div>
      <section className="relative overflow-hidden rounded-[28px] bg-brand-grad text-white px-6 py-8 sm:px-10 sm:py-12 shadow-pop">
        <svg className="pointer-events-none absolute -right-20 -top-24 size-[420px] opacity-[0.12]" viewBox="0 0 200 200" aria-hidden="true">
          <circle cx="100" cy="100" r="90" fill="none" stroke="#fff" strokeWidth="1.5" />
          <circle cx="100" cy="100" r="65" fill="none" stroke="#fff" strokeWidth="1.5" />
          <circle cx="100" cy="100" r="40" fill="none" stroke="#fff" strokeWidth="1.5" />
        </svg>
        <div className="relative grid lg:grid-cols-[1.1fr_1fr] gap-8 items-center">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-white/15 px-3 py-1 text-[12.5px] font-semibold"><ShieldCheck className="size-3.5" />{t("home.badge")}</span>
            <h1 className="mt-5 text-[32px] sm:text-[42px] leading-[1.1] font-extrabold tracking-[-0.02em]">{t("home.title")}</h1>
            <p className="mt-4 text-[16px] leading-7 text-white/85 max-w-xl">{t("home.lead")}</p>
            {log.readings.length > 0 && (
              <div className="mt-6 flex flex-wrap gap-2">
                <Link to="/glucose?add=1" className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl bg-white text-[#0b5f55] font-bold text-[14px] hover:bg-white/90 shadow-card">
                  <Plus className="size-4" /> {t("home.addReading")}
                </Link>
                <Link to="/glucose/summary" className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl border border-white/30 text-white font-semibold text-[14px] hover:bg-white/10">
                  <Printer className="size-4" /> {t("nav.summary")}
                </Link>
              </div>
            )}
          </div>
          <YourNumbers />
        </div>
      </section>

      {flags.length > 0 && (
        <section className="mt-8">
          <h2 className="text-[18px] font-bold mb-3">{t("home.flagsWaiting", { n: flags.length })}</h2>
          <div className="grid md:grid-cols-2 gap-3">{flags.map((f) => <FlagCard key={f.code} f={f} />)}</div>
        </section>
      )}

      <section className="mt-10">
        <h2 className="text-[20px] font-bold mb-4">{t("home.whatTitle")}</h2>
        <div className="grid sm:grid-cols-2 xl:grid-cols-3 gap-4">
          <Action to="/glucose" icon={<Droplet />} title="nav.glucose" text="home.c.glucose" tint="var(--brand)" />
          <Action to="/check-risk" icon={<ClipboardCheck />} title="nav.checkRisk" text="home.c.checkRisk" tint="var(--viz-4)" />
          <Action to="/labs" icon={<FileText />} title="nav.labs" text="home.c.labs" tint="var(--viz-5)" />
          <Action to="/assistant" icon={<MessageCircleQuestion />} title="nav.ask" text="home.c.ask" tint="var(--accent)" />
          <Action to="/glucose/summary" icon={<Printer />} title="nav.summary" text="home.c.summary" tint="var(--viz-2)" />
          <Action to="/learn" icon={<BookOpenText />} title="nav.learn" text="home.c.learn" tint="var(--ok)" />
        </div>
      </section>

      <section className="mt-10 grid md:grid-cols-2 gap-4">
        <div className="rounded-2xl border border-line bg-surface p-5 flex gap-3.5">
          <div className="size-10 rounded-xl bg-brand-soft text-brand-text grid place-items-center shrink-0"><ShieldCheck className="size-5" /></div>
          <div>
            <div className="font-bold text-ink">{t("home.safetyTitle")}</div>
            <p className="text-[13.5px] text-muted mt-1 leading-[1.4rem]">{t("home.safety")}</p>
          </div>
        </div>
        <div className={cx("rounded-2xl border border-line bg-surface p-5 flex gap-3.5")}>
          <div className="size-10 rounded-xl bg-surface-3 text-muted grid place-items-center shrink-0"><Lock className="size-5" /></div>
          <p className="text-[13.5px] text-muted leading-[1.4rem] self-center">{t("home.privacy")}</p>
        </div>
      </section>
    </div>
  );
}
