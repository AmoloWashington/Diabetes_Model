import { useMutation } from "@tanstack/react-query";
import { FileText, FlaskConical, Plus } from "lucide-react";
import { useState } from "react";
import { Button, Callout, Card, cx, Empty, Field, Input, PageHeader, Segmented, useToast } from "@/components/ui";
import { api } from "@/lib/api";
import { glucoseLog, localIso, MGDL_PER_MMOLL, type Unit } from "@/lib/glucoseStore";
import { useI18n, type Key } from "@/lib/i18n";

interface Res {
  eag?: { eag_mg_dl: number; eag_mmol_l: number };
  ada: { results: { test: string; value: number; category: string }[] };
}

const catKey = (c: string): Key => (c.startsWith("diabetes") ? "labs.cat.diabetes" : c.startsWith("prediabetes") ? "labs.cat.prediabetes" : "labs.cat.normal");
const catCls = (c: string) => (c.startsWith("diabetes") ? "bg-danger-soft text-danger" : c.startsWith("prediabetes") ? "bg-warn-soft text-warn" : "bg-ok-soft text-ok");

function Scale({ value, marks, min, max }: { value: number; marks: number[]; min: number; max: number }) {
  const pos = (x: number) => `${Math.min(100, Math.max(0, ((x - min) / (max - min)) * 100))}%`;
  return (
    <div className="mt-4">
      <div className="relative h-3 rounded-full overflow-hidden flex">
        <div className="h-full bg-ok/70" style={{ width: pos(marks[0]) }} />
        <div className="h-full bg-warn/70" style={{ width: `calc(${pos(marks[1])} - ${pos(marks[0])})` }} />
        <div className="h-full bg-danger/70 flex-1" />
      </div>
      <div className="relative h-6">
        <div className="absolute -top-5 -translate-x-1/2 flex flex-col items-center" style={{ left: pos(value) }}>
          <div className="size-4 rounded-full bg-ink ring-4 ring-surface" />
        </div>
        {marks.map((m) => <span key={m} className="absolute top-1 -translate-x-1/2 text-[11px] text-muted num" style={{ left: pos(m) }}>{m}</span>)}
      </div>
    </div>
  );
}

export default function LabResults() {
  const { t } = useI18n();
  const toast = useToast();
  const [a1c, setA1c] = useState("");
  const [fpg, setFpg] = useState("");
  const [unit, setUnit] = useState<Unit>("mg/dl");
  const [saved, setSaved] = useState(false);
  const a = parseFloat(a1c.replace(",", ".")), g = parseFloat(fpg.replace(",", "."));
  const gMg = Number.isFinite(g) ? (unit === "mmol/l" ? g * MGDL_PER_MMOLL : g) : NaN;
  const okA = a >= 3 && a <= 20, okG = gMg >= 20 && gMg <= 600;
  const run = useMutation({
    mutationFn: () => api.post<Res>("/api/clinical/indices", { ...(okA ? { hba1c_pct: a } : {}), ...(okG ? { fasting_glucose_mg_dl: +gMg.toFixed(1) } : {}) }),
    onError: (e: Error) => toast(e.message, "error"),
    onSuccess: () => setSaved(false),
  });
  const r = run.data;
  const ra1c = r?.ada.results.find((x) => x.test === "HbA1c");
  const rfpg = r?.ada.results.find((x) => x.test.startsWith("Fasting"));
  return (
    <div>
      <PageHeader eyebrow={t("nav.labs")} title={t("labs.title")} description={t("labs.description")} />
      <div className="grid lg:grid-cols-[380px_1fr] gap-5 items-start">
        <Card>
          <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (okA || okG) run.mutate(); }}>
            <Field label={t("labs.hba1c")}><Input inputMode="decimal" placeholder="6.8" value={a1c} onChange={(e) => setA1c(e.target.value)} /></Field>
            <div className="grid grid-cols-[1fr_auto] gap-2 items-end">
              <Field label={t("labs.fpg")}><Input inputMode="decimal" placeholder={unit === "mg/dl" ? "110" : "6.1"} value={fpg} onChange={(e) => setFpg(e.target.value)} /></Field>
              <Segmented value={unit} onChange={setUnit} options={[{ value: "mg/dl", label: "mg/dl" }, { value: "mmol/l", label: "mmol/l" }]} />
            </div>
            <Button type="submit" variant="primary" size="lg" disabled={!(okA || okG)} loading={run.isPending} icon={<FileText className="size-4" />}>{t("labs.check")}</Button>
          </form>
        </Card>
        <div className="flex flex-col gap-4 min-w-0">
          {!r ? <Card><Empty icon={<FileText />} title={t("labs.emptyTitle")}>{t("labs.description")}</Empty></Card> : (
            <>
              {ra1c && (
                <Card>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-2 text-[13px] font-bold uppercase tracking-[0.08em] text-muted"><FlaskConical className="size-4" /> HbA1c</div>
                    <span className={cx("rounded-full px-2.5 py-1 text-[12.5px] font-bold", catCls(ra1c.category))}>{t(catKey(ra1c.category))}</span>
                  </div>
                  <div className="num font-display text-[44px] font-extrabold tracking-[-0.03em] mt-2">{ra1c.value.toFixed(1)}%</div>
                  <Scale value={ra1c.value} marks={[5.7, 6.5]} min={4} max={10} />
                  <p className="text-[14px] text-ink-2 leading-6 mt-2">{t("labs.hba1cWhat")}</p>
                  {r.eag && <p className="text-[14px] text-ink-2 leading-6 mt-2">{t("labs.eag", { a: ra1c.value.toFixed(1), mg: Math.round(r.eag.eag_mg_dl), mmol: r.eag.eag_mmol_l.toFixed(1) })}</p>}
                  <Callout className="mt-4">{t("labs.haveDiabetes")}</Callout>
                  <div className="mt-4">
                    <Button disabled={saved} icon={<Plus className="size-4" />} onClick={() => { glucoseLog.addLab({ date: localIso(new Date()).slice(0, 10), hba1c_pct: ra1c.value }); setSaved(true); toast(t("labs.savedToLog")); }}>
                      {t(saved ? "labs.savedToLog" : "labs.addToLog")}
                    </Button>
                  </div>
                </Card>
              )}
              {rfpg && (
                <Card>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="text-[13px] font-bold uppercase tracking-[0.08em] text-muted">{t("labs.fpg")}</div>
                    <span className={cx("rounded-full px-2.5 py-1 text-[12.5px] font-bold", catCls(rfpg.category))}>{t(catKey(rfpg.category))}</span>
                  </div>
                  <div className="num font-display text-[44px] font-extrabold tracking-[-0.03em] mt-2">
                    {unit === "mmol/l" ? (rfpg.value / MGDL_PER_MMOLL).toFixed(1) : Math.round(rfpg.value)} <span className="text-[18px] text-muted font-semibold">{unit}</span>
                  </div>
                  <Scale value={rfpg.value} marks={[100, 126]} min={60} max={200} />
                  <p className="text-[14px] text-ink-2 leading-6 mt-2">{t("labs.fpgWhat")}</p>
                </Card>
              )}
              <Callout tone="warn" title={t("labs.oneTest")}>{t("labs.affects")}</Callout>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
