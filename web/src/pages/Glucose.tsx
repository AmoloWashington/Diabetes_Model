import { Download, Droplet, FlaskConical, Plus, Printer, Sparkles, Trash2, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { EstimateGauge, FlagCard, glucoseTone, ReadingsChart, TagDot, TagTable } from "@/components/glucose";
import { Badge, Button, Callout, Card, CardHeader, cx, Empty, Field, Input, PageHeader, Segmented, Spinner, useToast } from "@/components/ui";
import {
  glucoseLog, localIso, parseCsv, prettyDate, showGlucose, TAGS, toCsv, toMgdl, useGlucoseLog, type Tag, type Unit,
} from "@/lib/glucoseStore";
import { useGlucometer } from "@/lib/glucometer";
import { useI18n } from "@/lib/i18n";

function AddReading({ autoFocus }: { autoFocus?: boolean }) {
  const { t } = useI18n();
  const toast = useToast();
  const log = useGlucoseLog();
  const [value, setValue] = useState("");
  const [unit, setUnit] = useState<Unit>(log.unit);
  const [time, setTime] = useState(() => localIso(new Date()));
  const [tag, setTag] = useState<Tag>(() => {
    const h = new Date().getHours();
    return h < 10 ? "fasting" : h >= 21 ? "bedtime" : "other";
  });
  const [note, setNote] = useState("");
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => { if (autoFocus) ref.current?.focus(); }, [autoFocus]);
  const v = parseFloat(value.replace(",", "."));
  const valid = Number.isFinite(v) && v > 0 && toMgdl(v, unit) >= 10 && toMgdl(v, unit) <= 900;
  return (
    <form className="flex flex-col gap-4" onSubmit={(e) => {
      e.preventDefault();
      if (!valid) return;
      glucoseLog.addReading({ time, value: v, unit, tag, note: note.trim() || undefined });
      if (unit !== log.unit) glucoseLog.setUnit(unit);
      setValue(""); setNote(""); setTime(localIso(new Date()));
      toast(t("g.saved"));
    }}>
      <div className="grid grid-cols-[1fr_auto] gap-2 items-end">
        <Field label={t("g.value")}>
          <Input ref={ref} inputMode="decimal" placeholder={unit === "mmol/l" ? "7.2" : "130"} value={value} onChange={(e) => setValue(e.target.value)}
            className="h-14 text-[24px] font-bold font-display" aria-label={t("g.value")} />
        </Field>
        <Segmented value={unit} onChange={setUnit} options={[{ value: "mg/dl", label: "mg/dl" }, { value: "mmol/l", label: "mmol/l" }]} />
      </div>
      <fieldset>
        <legend className="text-[13px] font-semibold text-ink-2 mb-2">{t("g.tag")}</legend>
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
          {TAGS.map((x) => (
            <button type="button" key={x} onClick={() => setTag(x)} aria-pressed={tag === x}
              className={cx("flex items-center gap-2 rounded-xl border px-3 py-2.5 text-left text-[13px] font-semibold transition-colors",
                tag === x ? "border-brand bg-brand-soft text-brand-text" : "border-line bg-surface hover:border-line-strong text-ink-2")}>
              <TagDot tag={x} /> <span className="leading-tight">{t(`tag.${x}`)}</span>
            </button>
          ))}
        </div>
      </fieldset>
      <div className="grid sm:grid-cols-2 gap-3">
        <Field label={t("g.when")}><Input type="datetime-local" value={time} max={localIso(new Date())} onChange={(e) => setTime(e.target.value)} /></Field>
        <Field label={t("g.note")}><Input value={note} placeholder={t("g.notePh")} maxLength={200} onChange={(e) => setNote(e.target.value)} /></Field>
      </div>
      <Button type="submit" variant="primary" size="lg" disabled={!valid} icon={<Plus className="size-4" />}>{t("g.save")}</Button>
    </form>
  );
}

function ReadingList() {
  const { t, lang } = useI18n();
  const toast = useToast();
  const log = useGlucoseLog();
  const fileRef = useRef<HTMLInputElement>(null);
  const [armed, setArmed] = useState(false);
  const [limit, setLimit] = useState(40);
  const rows = [...log.readings].reverse();
  const onFile = async (f: File) => {
    try {
      const rs = parseCsv(await f.text());
      glucoseLog.addReadings(rs);
      toast(t("g.imported", { n: rs.length }));
    } catch (e) {
      toast(t("g.importFailed", { msg: (e as Error).message }), "error");
    }
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob([toCsv(log.readings)], { type: "text/csv" }));
    const a = document.createElement("a"); a.href = url; a.download = "glucolab-readings.csv"; a.click();
    URL.revokeObjectURL(url);
  };
  return (
    <Card padded={false}>
      <div className="p-5 sm:p-6 pb-3 sm:pb-3">
        <CardHeader title={t("g.log")} subtitle={log.readings.length ? t("home.readingsCount", { n: log.readings.length }) : undefined} actions={
          <>
            <input ref={fileRef} type="file" accept=".csv,text/csv,.txt" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
            <Button size="sm" icon={<Upload className="size-3.5" />} onClick={() => fileRef.current?.click()}>{t("g.upload")}</Button>
            {log.readings.length > 0 && <Button size="sm" variant="ghost" icon={<Download className="size-3.5" />} onClick={download}>{t("g.export")}</Button>}
          </>
        } />
        <p className="text-[12px] text-faint -mt-2">{t("g.uploadHint")}</p>
      </div>
      {!rows.length ? (
        <Empty icon={<Droplet />} title={t("g.empty")} action={<Button icon={<Sparkles className="size-4" />} onClick={() => { glucoseLog.loadDemo(); toast(t("g.demoLoaded")); }}>{t("home.tryDemo")}</Button>}>
          {t("g.emptyText")}
        </Empty>
      ) : (
        <>
          <ul className="divide-y divide-line border-t border-line max-h-[620px] overflow-y-auto">
            {rows.slice(0, limit).map((r) => {
              const mg = toMgdl(r.value, r.unit);
              const tone = glucoseTone(mg, r.tag);
              return (
                <li key={r.id} className="group flex items-center gap-3 px-5 sm:px-6 py-3">
                  <div className={cx("num font-display w-[76px] text-[20px] font-extrabold tracking-[-0.02em]",
                    tone === "danger" ? "text-danger" : tone === "warn" ? "text-warn" : "text-ink")}>
                    {showGlucose(mg, log.unit)}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5 text-[13px] font-semibold text-ink"><TagDot tag={r.tag} />{t(`tagShort.${r.tag}`)}</div>
                    <div className="text-[12px] text-muted truncate">{prettyDate(r.time, lang)}{r.note ? ` · ${r.note}` : ""}</div>
                  </div>
                  <button onClick={() => glucoseLog.removeReading(r.id)} aria-label={t("g.delete")}
                    className="size-8 grid place-items-center rounded-lg text-faint hover:text-danger hover:bg-danger-soft sm:opacity-0 group-hover:opacity-100 focus:opacity-100 transition">
                    <Trash2 className="size-4" />
                  </button>
                </li>
              );
            })}
          </ul>
          <div className="flex items-center justify-between gap-2 px-5 sm:px-6 py-3 border-t border-line">
            {rows.length > limit ? <Button size="sm" variant="ghost" onClick={() => setLimit(limit + 60)}>+ {rows.length - limit}</Button> : <span />}
            <Button size="sm" variant="danger" icon={<Trash2 className="size-3.5" />}
              onClick={() => { if (armed) { glucoseLog.clearReadings(); setArmed(false); } else { setArmed(true); setTimeout(() => setArmed(false), 4000); } }}>
              {t(armed ? "g.clearAgain" : "g.clear")}
            </Button>
          </div>
        </>
      )}
    </Card>
  );
}

function LabsAndTarget() {
  const { t, lang } = useI18n();
  const log = useGlucoseLog();
  const q = useGlucometer(log);
  const [date, setDate] = useState(() => localIso(new Date()).slice(0, 10));
  const [val, setVal] = useState("");
  const v = parseFloat(val.replace(",", "."));
  const comps = new Map((q.data?.calibration.comparisons ?? []).map((c) => [`${c.date}|${c.lab_pct}`, c]));
  return (
    <div className="grid lg:grid-cols-2 gap-5 items-start">
      <Card>
        <CardHeader title={<span className="flex items-center gap-2"><FlaskConical className="size-4 text-brand-text" />{t("g.labsTitle")}</span>} subtitle={t("g.labsSub")} />
        <form className="grid grid-cols-[1fr_1fr_auto] gap-2 items-end" onSubmit={(e) => {
          e.preventDefault();
          if (!(v >= 3 && v <= 20)) return;
          glucoseLog.addLab({ date, hba1c_pct: v }); setVal("");
        }}>
          <Field label={t("g.labDate")}><Input type="date" value={date} onChange={(e) => setDate(e.target.value)} /></Field>
          <Field label={t("g.labValue")}><Input inputMode="decimal" placeholder="7.4" value={val} onChange={(e) => setVal(e.target.value)} /></Field>
          <Button type="submit" variant="primary" disabled={!(v >= 3 && v <= 20)} icon={<Plus className="size-4" />}><span className="hidden sm:inline">{t("g.addLab")}</span></Button>
        </form>
        <ul className="mt-4 divide-y divide-line">
          {!log.labs.length && <li className="text-[13px] text-muted py-2">{t("g.noLabs")}</li>}
          {[...log.labs].reverse().map((l) => {
            const c = comps.get(`${l.date.slice(0, 10)}|${l.hba1c_pct}`);
            return (
              <li key={l.id} className="flex items-center gap-3 py-2.5">
                <div className="num font-display text-[20px] font-extrabold w-[70px]">{l.hba1c_pct.toFixed(1)}%</div>
                <div className="flex-1 min-w-0 text-[12.5px] text-muted">
                  {prettyDate(l.date, lang, false)}
                  {c?.estimate_pct != null && <> · {t("est.title")}: <b className="text-ink-2 num">{c.estimate_pct.toFixed(1)}%</b></>}
                </div>
                <button onClick={() => glucoseLog.removeLab(l.id)} aria-label={t("g.delete")} className="size-8 grid place-items-center rounded-lg text-faint hover:text-danger hover:bg-danger-soft"><Trash2 className="size-4" /></button>
              </li>
            );
          })}
        </ul>
      </Card>
      <Card>
        <CardHeader title={t("g.targetTitle")} />
        <div className="flex items-end gap-3">
          <Field label={t("g.targetLabel")} className="w-32">
            <Input type="number" step="0.1" min={5} max={10} value={log.targetPct} onChange={(e) => { const x = +e.target.value; if (x >= 5 && x <= 10) glucoseLog.setTarget(x); }} />
          </Field>
          {log.targetPct !== 7 && <Button variant="ghost" onClick={() => glucoseLog.setTarget(7)}>{t("g.reset")}</Button>}
        </div>
        <Callout className="mt-4">{t("g.targetNote")}</Callout>
        <div className="mt-5">
          <div className="text-[13px] font-semibold text-ink-2 mb-2">{t("g.unitPref")}</div>
          <Segmented value={log.unit} onChange={glucoseLog.setUnit} options={[{ value: "mg/dl", label: "mg/dl" }, { value: "mmol/l", label: "mmol/l" }]} />
        </div>
      </Card>
    </div>
  );
}

function Overview() {
  const { t } = useI18n();
  const log = useGlucoseLog();
  const q = useGlucometer(log);
  const r = q.data;
  if (!log.readings.length) return null;
  return (
    <div className="flex flex-col gap-5">
      <div className="grid xl:grid-cols-[1.2fr_1fr] gap-5 items-start">
        <Card>
          <CardHeader title={t("est.title")} actions={r?.estimate?.calibrated ? <Badge tone="brand">{t("est.calibrated")}</Badge> : undefined} />
          {!r ? <Spinner /> : r.estimate ? <EstimateGauge r={r} unit={log.unit} /> : null}
          {r && r.warnings.length > 0 && <div className="mt-5 flex flex-col gap-2.5">{r.warnings.map((w) => <FlagCard key={w.code} f={w} />)}</div>}
        </Card>
        <Card>
          <CardHeader title={t("flags.title")} />
          {!r ? <Spinner /> : r.flags.length ? (
            <div className="flex flex-col gap-2.5">{r.flags.map((f) => <FlagCard key={f.code} f={f} />)}</div>
          ) : <Callout tone="ok">{t("flags.none", { d: r.summary_days })}</Callout>}
        </Card>
      </div>
      <div className="grid xl:grid-cols-[1.6fr_1fr] gap-5 items-start">
        <Card>
          <CardHeader title={t("g.chart", { d: 30 })} />
          <ReadingsChart readings={log.readings} unit={log.unit} days={30} />
        </Card>
        <Card>
          <CardHeader title={t("byTag.title", { d: r?.summary_days ?? 14 })} />
          {r ? <TagTable rows={r.by_tag} unit={log.unit} /> : <Spinner />}
        </Card>
      </div>
      {r && <p className="text-[12px] text-faint">{r.disclaimer}</p>}
    </div>
  );
}

export default function Glucose() {
  const { t } = useI18n();
  const log = useGlucoseLog();
  const [params, setParams] = useSearchParams();
  const adding = params.get("add") === "1";
  const [tab, setTab] = useState<"overview" | "log" | "labs">(adding || !log.readings.length ? "log" : "overview");
  return (
    <div>
      <PageHeader eyebrow={t("nav.glucose")} title={t("g.title")} description={t("g.description")}
        actions={log.readings.length > 0 && (
          <Link to="/glucose/summary" className="inline-flex items-center gap-1.5 h-10 px-4 rounded-xl border border-line-strong bg-surface text-[14px] font-semibold hover:bg-surface-2 shadow-card">
            <Printer className="size-4" /> {t("nav.summary")}
          </Link>
        )} />
      <div className="mb-5">
        <Segmented value={tab} onChange={(v) => { setTab(v); if (adding) setParams({}); }} options={[
          { value: "overview", label: t("g.tab.overview") }, { value: "log", label: t("g.tab.log") }, { value: "labs", label: t("g.tab.labs") },
        ]} />
      </div>
      {tab === "overview" && (log.readings.length ? <Overview /> : (
        <Card><Empty icon={<Droplet />} title={t("g.empty")} action={<Button variant="primary" onClick={() => setTab("log")} icon={<Plus className="size-4" />}>{t("g.add")}</Button>}>{t("g.emptyText")}</Empty></Card>
      ))}
      {tab === "log" && (
        <div className="grid xl:grid-cols-[minmax(0,440px)_1fr] gap-5 items-start">
          <Card><CardHeader title={t("g.add")} /><AddReading autoFocus={adding} /></Card>
          <ReadingList />
        </div>
      )}
      {tab === "labs" && <LabsAndTarget />}
    </div>
  );
}
