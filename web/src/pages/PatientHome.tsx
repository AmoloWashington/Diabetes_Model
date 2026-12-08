import { useQuery } from "@tanstack/react-query";
import { ArrowRight, BookOpenText, ClipboardCheck, Droplet, FileText, Lock, MessageCircleQuestion, Microscope, Plus, Printer, ShieldCheck, Sparkles } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { Cell3D } from "@/components/Cell3D";
import { EstimateGauge, FlagCard } from "@/components/glucose";
import { Badge, Card, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { glucoseLog, prettyDate, showGlucose, toMgdl, useGlucoseLog } from "@/lib/glucoseStore";
import { useGlucometer } from "@/lib/glucometer";
import { useI18n, type Key } from "@/lib/i18n";
import { useHelix } from "@/lib/useHelix";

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
  const r = q.data;
  return (
    <Card className="h-full flex flex-col">
      <div className="flex items-center justify-between gap-3 mb-4">
        <div className="text-[12px] font-bold uppercase tracking-[0.08em] text-muted">{t("home.estTitle")}</div>
        {log.readings.length > 0 && <Link to="/glucose" className="text-[12.5px] font-semibold text-brand-text hover:underline inline-flex items-center gap-1">{t("home.openLog")} <ArrowRight className="size-3.5" /></Link>}
      </div>
      {!log.readings.length ? (
        <div className="flex-1 flex flex-col items-start justify-center gap-4">
          <div className="size-12 rounded-2xl bg-brand-soft text-brand-text grid place-items-center"><Droplet className="size-6" /></div>
          <p className="text-[15px] text-ink-2 leading-6 max-w-sm">{t("home.estNone")}</p>
          <div className="flex flex-wrap gap-2">
            <Link to="/glucose?add=1" className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl bg-brand text-white dark:text-[#0e1013] font-bold text-[14px] hover:bg-brand-hover shadow-card">
              <Plus className="size-4" /> {t("home.addReading")}
            </Link>
            <button onClick={() => glucoseLog.loadDemo()} className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl border border-line-strong bg-surface font-semibold text-[14px] hover:bg-surface-2">
              <Sparkles className="size-4 text-accent" /> {t("home.tryDemo")}
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="flex-1">{!r ? <Spinner /> : r.estimate ? <EstimateGauge r={r} unit={log.unit} compact /> : <p className="text-[14px] text-ink-2">{t("home.estNone")}</p>}</div>
          <div className="mt-4 pt-4 border-t border-line flex flex-wrap items-center justify-between gap-2 text-[12.5px] text-muted">
            <span>{t("home.readingsCount", { n: log.readings.length })}</span>
            {last && <span>{t("home.lastReading")}: <b className="text-ink num">{showGlucose(toMgdl(last.value, last.unit), log.unit)} {log.unit}</b> · {prettyDate(last.time, lang)}</span>}
          </div>
        </>
      )}
    </Card>
  );
}

function LiveCell() {
  const { t } = useI18n();
  const log = useGlucoseLog();
  const last = log.readings.at(-1);
  const mg = last ? toMgdl(last.value, last.unit) : 160;
  const label = `${showGlucose(mg, log.unit)} ${log.unit}`;
  return (
    <div className="relative rounded-2xl border border-line overflow-hidden shadow-card bg-surface-2 h-[440px]">
      <Cell3D glucose={mg} className="absolute inset-0" />
      <div className="pointer-events-none absolute inset-x-0 top-0 p-5 bg-gradient-to-b from-surface/95 via-surface/70 to-transparent">
        <div className="flex items-center gap-2 text-[12px] font-bold uppercase tracking-[0.08em] text-brand-text"><Microscope className="size-4" />{t("home.cellTitle")}</div>
        <p className="text-[13.5px] text-ink-2 mt-1.5 leading-5 max-w-md">{t("home.cellText")}</p>
      </div>
      <div className="absolute inset-x-0 bottom-0 p-4 flex flex-wrap items-end justify-between gap-2 bg-gradient-to-t from-surface/95 to-transparent">
        <div>
          <Badge tone={last ? "brand" : "neutral"}>{t(last ? "home.cellLive" : "home.cellDemo", { g: label })}</Badge>
          <div className="text-[11.5px] text-muted mt-1">{t("home.cellHint")}</div>
        </div>
        <Link to="/cells/explorer" className="text-[12.5px] font-semibold text-brand-text hover:underline inline-flex items-center gap-1">{t("home.cellMore")} <ArrowRight className="size-3.5" /></Link>
      </div>
    </div>
  );
}

export default function PatientHome() {
  const { t } = useI18n();
  const log = useGlucoseLog();
  const q = useGlucometer(log);
  const flags = q.data?.flags ?? [];
  const demo = useQuery({ queryKey: ["dna-demo"], queryFn: () => api.get<{ sequence: string }>("/api/dna/demo") });
  const { ref } = useHelix(demo.data?.sequence, { interactive: false, maxBp: 42 });
  return (
    <div>
      <section className="grid lg:grid-cols-[1.1fr_1fr] gap-8 items-center mb-10">
        <div>
          <Badge tone="brand"><ShieldCheck className="size-3.5" />{t("home.badge")}</Badge>
          <h1 className="mt-4 text-[34px] sm:text-[42px] leading-[1.1] font-extrabold tracking-[-0.025em] text-ink">{t("home.title")}</h1>
          <p className="mt-4 text-[16px] leading-7 text-muted max-w-xl">{t("home.lead")}</p>
          <div className="mt-6 flex flex-wrap gap-2">
            <Link to="/glucose?add=1" className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl bg-brand text-white dark:text-[#0e1013] text-[14px] font-bold hover:bg-brand-hover shadow-card">
              <Plus className="size-4" /> {t("home.addReading")}
            </Link>
            <Link to="/glucose/summary" className="inline-flex items-center gap-1.5 h-11 px-4 rounded-xl border border-line-strong bg-surface text-[14px] font-semibold hover:bg-surface-2">
              <Printer className="size-4" /> {t("nav.summary")}
            </Link>
          </div>
        </div>
        <div className="relative rounded-2xl border border-line bg-gradient-to-b from-surface to-surface-2 overflow-hidden shadow-card">
          <div ref={ref} className="h-[300px] sm:h-[340px]" aria-label="Rotating 3D DNA double helix" />
          <div className="absolute bottom-3 left-4 right-4 text-[11.5px] text-muted">{t("home.helixCaption")}</div>
        </div>
      </section>

      <section className="grid lg:grid-cols-[1fr_1.25fr] gap-5 items-stretch">
        <YourNumbers />
        <LiveCell />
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
        <div className="rounded-2xl border border-line bg-surface p-5 flex gap-3.5">
          <div className="size-10 rounded-xl bg-surface-3 text-muted grid place-items-center shrink-0"><Lock className="size-5" /></div>
          <p className="text-[13.5px] text-muted leading-[1.4rem] self-center">{t("home.privacy")}</p>
        </div>
      </section>
    </div>
  );
}
