import { ArrowLeft, Droplet, Printer, Share2 } from "lucide-react";
import { Link } from "react-router-dom";
import { glucoseTone, ReadingsChart, TagDot } from "@/components/glucose";
import { Button, Card, cx, Empty, Spinner, useToast } from "@/components/ui";
import { flagText } from "@/lib/glucometer";
import { glucoseLog, prettyDate, showGlucose, toMgdl, useGlucoseLog } from "@/lib/glucoseStore";
import { useGlucometer } from "@/lib/glucometer";
import { useI18n } from "@/lib/i18n";

function H({ children }: { children: React.ReactNode }) {
  return <h2 className="text-[12px] font-bold uppercase tracking-[0.1em] text-brand-text mb-2">{children}</h2>;
}

export default function ClinicSummary() {
  const { t, lang } = useI18n();
  const toast = useToast();
  const log = useGlucoseLog();
  const q = useGlucometer(log);
  const r = q.data;
  const u = log.unit;
  const today = prettyDate(new Date().toISOString(), lang, false);

  if (!log.readings.length) {
    return <Card><Empty icon={<Droplet />} title={t("s.title")} action={<Link to="/glucose?add=1" className="text-brand-text font-semibold">{t("home.addReading")}</Link>}>{t("s.empty")}</Empty></Card>;
  }

  const since = Date.now() - 14 * 86400000;
  const recent = log.readings.filter((x) => new Date(x.time).getTime() >= since).reverse();
  const est = r?.estimate;
  const calLabel = est?.calibrated ? t("est.calibrated") : t("est.uncalibrated");

  const shareText = () => {
    const lines = [
      `${t("s.heading")}${log.name ? ` – ${log.name}` : ""}`,
      r?.first_reading && r.last_reading ? t("s.period", { from: prettyDate(r.first_reading, lang, false), to: prettyDate(r.last_reading, lang, false) }) : "",
      est ? t("s.estimateLine", { v: est.value_pct.toFixed(1), cal: calLabel, t: log.targetPct }) : "",
      ...(r?.by_tag ?? []).map((b) => `${t(`tagShort.${b.tag}`)}: ${t("byTag.avg")} ${showGlucose(b.mean_mg_dl, u)} ${u}, ${Math.round(b.in_target_pct)}% ${t("byTag.inTarget")} (n=${b.n})`),
      ...(r?.flags ?? []).map((f) => { const x = flagText(f, t); return `• ${x.title}. ${x.action ?? ""}`; }),
      log.labs.length ? `${t("s.labs")}: ${log.labs.map((l) => `${l.hba1c_pct}% (${l.date.slice(0, 10)})`).join(", ")}` : "",
      log.questions ? `${t("s.questions")}: ${log.questions}` : "",
      "— GlucoLab",
    ];
    return lines.filter(Boolean).join("\n");
  };

  const share = async () => {
    const text = shareText();
    if (navigator.share) {
      try { await navigator.share({ title: t("s.heading"), text }); return; } catch { /* cancelled */ return; }
    }
    try { await navigator.clipboard.writeText(text); toast(t("s.copied")); } catch { toast(text); }
  };

  return (
    <div>
      <div className="no-print flex flex-wrap items-center justify-between gap-3 mb-6">
        <div>
          <Link to="/glucose" className="inline-flex items-center gap-1 text-[13px] font-semibold text-muted hover:text-ink"><ArrowLeft className="size-4" />{t("nav.glucose")}</Link>
          <h1 className="text-[28px] font-extrabold tracking-[-0.025em] mt-1">{t("s.title")}</h1>
          <p className="text-[14.5px] text-muted">{t("s.description")}</p>
        </div>
        <div className="flex gap-2">
          <Button icon={<Share2 className="size-4" />} onClick={share}>{t("s.share")}</Button>
          <Button variant="primary" icon={<Printer className="size-4" />} onClick={() => window.print()}>{t("s.print")}</Button>
        </div>
      </div>

      <article className="print-page mx-auto max-w-[860px] bg-surface border border-line rounded-2xl shadow-card p-6 sm:p-9 text-[13px]">
        <header className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b-2 border-ink">
          <div>
            <div className="text-[12px] font-bold text-brand-text tracking-[0.08em] uppercase">GlucoLab</div>
            <h1 className="text-[22px] font-extrabold tracking-[-0.02em] mt-0.5">{t("s.heading")}</h1>
            {r?.first_reading && r.last_reading && (
              <div className="text-muted mt-1">{t("s.period", { from: prettyDate(r.first_reading, lang, false), to: prettyDate(r.last_reading, lang, false) })} · {t("home.readingsCount", { n: log.readings.length })}</div>
            )}
          </div>
          <label className={cx("text-right", !log.name && "print:hidden")}>
            <span className="block text-[11px] text-muted">{t("s.name")}</span>
            <input value={log.name} onChange={(e) => glucoseLog.setName(e.target.value)} maxLength={80}
              className="mt-0.5 w-56 text-right text-[15px] font-bold bg-transparent border-b border-dashed border-line-strong focus:outline-none focus:border-brand print:border-0" />
          </label>
        </header>

        {!r ? <div className="py-10"><Spinner /></div> : (
          <>
            <section className="grid sm:grid-cols-3 gap-4 py-5 print:py-3 border-b border-line">
              <div className="sm:col-span-1">
                <H>{t("est.title")}</H>
                {est ? (
                  <>
                    <div className="num font-display text-[40px] leading-none font-extrabold tracking-[-0.03em]">{est.value_pct.toFixed(1)}%</div>
                    <div className="text-muted mt-1">{est.mmol_mol} mmol/mol · {calLabel}</div>
                    <div className={cx("mt-2 inline-block rounded-full px-2 py-0.5 text-[11.5px] font-bold", r.target.status === "at_target" ? "bg-ok-soft text-ok" : "bg-warn-soft text-warn")}>
                      {t(r.target.status === "at_target" ? "est.atTarget" : "est.aboveTarget", { t: log.targetPct })}
                    </div>
                  </>
                ) : <div className="text-muted">{flagText(r.warnings[0], t).message}</div>}
              </div>
              <div className="sm:col-span-2">
                <H>{t("byTag.title", { d: r.summary_days })}</H>
                <table className="w-full">
                  <thead><tr className="text-left text-muted text-[11.5px]"><th className="font-semibold py-1"></th><th className="font-semibold">{t("byTag.n")}</th><th className="font-semibold">{t("byTag.avg")}</th><th className="font-semibold">{t("byTag.range")}</th><th className="font-semibold">{t("byTag.target")}</th><th className="font-semibold text-right">{t("byTag.inTarget")}</th></tr></thead>
                  <tbody className="divide-y divide-line">
                    {r.by_tag.map((b) => (
                      <tr key={b.tag} className="num">
                        <td className="py-1.5 font-semibold"><span className="inline-flex items-center gap-1.5"><TagDot tag={b.tag} />{t(`tagShort.${b.tag}`)}</span></td>
                        <td>{b.n}</td>
                        <td className="font-bold">{showGlucose(b.mean_mg_dl, u)}</td>
                        <td>{showGlucose(b.min_mg_dl, u)}–{showGlucose(b.max_mg_dl, u)}</td>
                        <td className="text-muted">{showGlucose(b.target_mg_dl[0], u)}–{showGlucose(b.target_mg_dl[1], u)}</td>
                        <td className="text-right font-bold">{Math.round(b.in_target_pct)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="text-[11px] text-faint mt-1">{u}</div>
              </div>
            </section>

            <section className="py-5 print:py-3 border-b border-line">
              <H>{t("flags.title")}</H>
              {r.flags.length || r.warnings.some((w) => w.code.startsWith("lab_gap") || w.code === "mostly_fasting") ? (
                <ul className="flex flex-col gap-1.5">
                  {[...r.flags, ...r.warnings.filter((w) => w.code.startsWith("lab_gap") || w.code === "mostly_fasting")].map((f) => {
                    const x = flagText(f, t);
                    return (
                      <li key={f.code} className="flex gap-2">
                        <span className={cx("mt-1.5 size-2 rounded-full shrink-0", f.severity === "danger" ? "bg-danger" : f.severity === "warn" ? "bg-warn" : "bg-brand")} />
                        <span><b>{x.title}.</b> {x.message} {x.action && <b className="text-brand-text">{x.action}</b>}</span>
                      </li>
                    );
                  })}
                </ul>
              ) : <div className="text-muted">{t("flags.none", { d: r.summary_days })}</div>}
            </section>

            <section className="grid sm:grid-cols-[1.4fr_1fr] gap-6 py-5 print:py-3 border-b border-line">
              <div>
                <H>{t("g.chart", { d: 30 })}</H>
                <ReadingsChart readings={log.readings} unit={u} days={30} height={150} />
              </div>
              <div>
                <H>{t("s.labs")}</H>
                {log.labs.length ? (
                  <ul className="divide-y divide-line">
                    {[...log.labs].reverse().slice(0, 6).map((l) => {
                      const c = r.calibration.comparisons.find((x) => x.date === l.date.slice(0, 10) && x.lab_pct === l.hba1c_pct);
                      return (
                        <li key={l.id} className="flex justify-between py-1.5 num">
                          <span>{prettyDate(l.date, lang, false)}</span>
                          <span><b>{l.hba1c_pct.toFixed(1)}%</b>{c?.estimate_pct != null && <span className="text-muted"> ({t("est.title")} {c.estimate_pct.toFixed(1)}%)</span>}</span>
                        </li>
                      );
                    })}
                  </ul>
                ) : <div className="text-muted">{t("g.noLabs")}</div>}
              </div>
            </section>

            <section className="py-5 print:py-3 border-b border-line">
              <H>{t("s.recent")} · 14 d</H>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-x-5 gap-y-0.5 text-[11.5px] num">
                {recent.slice(0, 20).map((x) => {
                  const mg = toMgdl(x.value, x.unit);
                  const tone = glucoseTone(mg, x.tag);
                  return (
                    <div key={x.id} className="flex items-center justify-between gap-2 border-b border-line/60 py-0.5">
                      <span className="text-muted truncate"><TagDot tag={x.tag} className="size-1.5 mr-1 align-middle" />{prettyDate(x.time, lang)}</span>
                      <b className={tone === "danger" ? "text-danger" : tone === "warn" ? "text-warn" : ""}>{showGlucose(mg, u)}</b>
                    </div>
                  );
                })}
              </div>
            </section>

            <section className={cx("py-5 print:py-3", !log.questions && "print:hidden")}>
              <H>{t("s.questions")}</H>
              <textarea value={log.questions} onChange={(e) => glucoseLog.setQuestions(e.target.value)} placeholder={t("s.questionsPh")} rows={3} maxLength={1500}
                className="w-full rounded-xl border border-line bg-surface-2 p-3 text-[13px] leading-5 focus:outline-none focus:border-brand print:border-0 print:bg-transparent print:p-0 resize-y" />
            </section>

            <footer className="pt-4 border-t border-line text-[11px] text-muted leading-4">
              {t("s.prepared", { date: today })} {t("g.targetNote")}
            </footer>
          </>
        )}
      </article>
    </div>
  );
}
