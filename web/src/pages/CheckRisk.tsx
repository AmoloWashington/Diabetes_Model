import { useMutation } from "@tanstack/react-query";
import { ClipboardCheck, Stethoscope } from "lucide-react";
import { useState } from "react";
import { Button, Callout, Card, CardHeader, cx, Empty, Field, Input, PageHeader, Segmented, useToast } from "@/components/ui";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";

interface Screen {
  probability_pct: number; population_rate_pct: number; fold_vs_population: number; band: "higher" | "average" | "lower"; recommend_test: boolean;
}

export default function CheckRisk() {
  const { t } = useI18n();
  const toast = useToast();
  const [v, setV] = useState({ age: "45", weight: "", height: "", waist: "" });
  const [sex, setSex] = useState<"male" | "female">("female");
  const bmi = +v.weight > 0 && +v.height > 0 ? +v.weight / (+v.height / 100) ** 2 : NaN;
  const ok = +v.age >= 20 && +v.age <= 100 && bmi >= 12 && bmi <= 70 && +v.waist >= 50 && +v.waist <= 200;
  const run = useMutation({
    mutationFn: () => api.post<Screen>("/api/nhanes/screen", { age: +v.age, sex, bmi: +bmi.toFixed(1), waist_cm: +v.waist }),
    onError: (e: Error) => toast(e.message, "error"),
  });
  const r = run.data;
  const tone = r?.band === "higher" ? "danger" : r?.band === "average" ? "warn" : "ok";
  const set = (k: keyof typeof v) => (e: React.ChangeEvent<HTMLInputElement>) => setV({ ...v, [k]: e.target.value });
  return (
    <div>
      <PageHeader eyebrow={t("nav.checkRisk")} title={t("risk.title")} description={t("risk.description")} />
      <div className="grid lg:grid-cols-[420px_1fr] gap-5 items-start">
        <Card>
          <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (ok) run.mutate(); }}>
            <div className="grid grid-cols-2 gap-3">
              <Field label={t("risk.age")}><Input inputMode="numeric" value={v.age} onChange={set("age")} /></Field>
              <div className="flex flex-col gap-1.5">
                <span className="text-[13px] font-semibold text-ink-2">{t("risk.sex")}</span>
                <Segmented value={sex} onChange={setSex} options={[{ value: "female", label: t("risk.female") }, { value: "male", label: t("risk.male") }]} />
              </div>
              <Field label={t("risk.weight")}><Input inputMode="decimal" placeholder="70" value={v.weight} onChange={set("weight")} /></Field>
              <Field label={t("risk.height")}><Input inputMode="decimal" placeholder="165" value={v.height} onChange={set("height")} /></Field>
            </div>
            <Field label={t("risk.waist")} hint={t("risk.waistHint")}><Input inputMode="decimal" placeholder="90" value={v.waist} onChange={set("waist")} /></Field>
            {Number.isFinite(bmi) && <div className="text-[13px] text-muted">{t("risk.bmi", { b: bmi.toFixed(1) })}</div>}
            <Button type="submit" variant="primary" size="lg" disabled={!ok} loading={run.isPending} icon={<ClipboardCheck className="size-4" />}>{t("risk.go")}</Button>
          </form>
        </Card>
        <div className="flex flex-col gap-4">
          {!r ? <Card><Empty icon={<ClipboardCheck />} title={t("risk.emptyTitle")}>{t("risk.description")}</Empty></Card> : (
            <Card className={cx("border-2", tone === "danger" ? "border-danger/30" : tone === "warn" ? "border-warn/30" : "border-ok/30")}>
              <CardHeader title={t(`risk.band.${r.band}`)} />
              <div className="flex items-end gap-3">
                <div className={cx("num font-display text-[52px] leading-none font-extrabold tracking-[-0.03em]", tone === "danger" ? "text-danger" : tone === "warn" ? "text-warn" : "text-ok")}>{r.probability_pct.toFixed(0)}%</div>
                <div className="pb-1.5 text-[13px] text-muted">{t("risk.prob", { p: r.probability_pct.toFixed(0), a: r.population_rate_pct.toFixed(0) })}</div>
              </div>
              <div className="mt-4 h-3 rounded-full bg-surface-3 relative overflow-hidden">
                <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.min(100, r.probability_pct * 2)}%`, background: tone === "danger" ? "var(--danger)" : tone === "warn" ? "var(--warn)" : "var(--ok)" }} />
                <div className="absolute inset-y-0 w-0.5 bg-ink" style={{ left: `${Math.min(100, r.population_rate_pct * 2)}%` }} />
              </div>
              <div className="mt-5 flex gap-3 rounded-xl bg-surface-2 border border-line p-4">
                <Stethoscope className="size-5 text-brand-text shrink-0 mt-0.5" />
                <p className="text-[14px] text-ink-2 leading-6 font-medium">{t(r.recommend_test ? "risk.recommend" : "risk.noRecommend")}</p>
              </div>
              {+v.age >= 35 && <Callout className="mt-3">{t("risk.age35")}</Callout>}
            </Card>
          )}
          <Callout tone="warn">{t("risk.caveat")}</Callout>
        </div>
      </div>
    </div>
  );
}
