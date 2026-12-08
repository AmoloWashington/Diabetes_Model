import { AlertTriangle, CheckCircle2, Info, ShieldAlert, Stethoscope } from "lucide-react";
import { CartesianGrid, ReferenceArea, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { useChartColors } from "@/components/charts";
import { cx } from "@/components/ui";
import { showGlucose, TAGS, fromMgdl, toMgdl, type Reading, type Tag, type Unit } from "@/lib/glucoseStore";
import { flagText, type GFlag, type GlucometerResult, type TagRow } from "@/lib/glucometer";
import { useI18n } from "@/lib/i18n";

export const TAG_COLOR: Record<Tag, string> = {
  fasting: "var(--viz-5)", before_meal: "var(--viz-4)", after_meal: "var(--viz-2)", bedtime: "var(--viz-1)", other: "var(--faint)",
};

export function TagDot({ tag, className }: { tag: Tag; className?: string }) {
  return <span className={cx("inline-block size-2.5 rounded-full shrink-0", className)} style={{ background: TAG_COLOR[tag] }} />;
}

export function glucoseTone(mg: number, tag: Tag): "danger" | "warn" | "ok" {
  if (mg < 70 || mg >= 300) return "danger";
  const hi = tag === "fasting" || tag === "before_meal" ? 130 : tag === "bedtime" ? 150 : 180;
  return mg > hi ? "warn" : "ok";
}

/** The headline estimate, as a ring gauge against the person's target. */
export function EstimateGauge({ r, unit, compact }: { r: GlucometerResult; unit: Unit; compact?: boolean }) {
  const { t } = useI18n();
  const e = r.estimate;
  if (!e) return null;
  const target = r.target.target_pct;
  const at = r.target.status === "at_target";
  // gauge spans 4%..12%
  const frac = Math.min(1, Math.max(0, (e.value_pct - 4) / 8));
  const tfrac = Math.min(1, Math.max(0, (target - 4) / 8));
  const R = 52, C = 2 * Math.PI * R, arc = 0.75;
  const color = at ? "var(--ok)" : e.value_pct >= target + 1.5 ? "var(--danger)" : "var(--warn)";
  const tickAngle = (-225 + 270 * tfrac) * (Math.PI / 180);
  return (
    <div className={cx("flex items-center gap-5", compact ? "" : "flex-col sm:flex-row")}>
      <div className="relative shrink-0" style={{ width: compact ? 128 : 156, height: compact ? 128 : 156 }}>
        <svg viewBox="0 0 128 128" className="size-full -rotate-[225deg]">
          <circle cx="64" cy="64" r={R} fill="none" stroke="var(--surface-3)" strokeWidth="11" strokeDasharray={`${C * arc} ${C}`} strokeLinecap="round" />
          <circle cx="64" cy="64" r={R} fill="none" stroke={color} strokeWidth="11" strokeDasharray={`${C * arc * frac} ${C}`} strokeLinecap="round"
            style={{ transition: "stroke-dasharray .6s ease" }} />
        </svg>
        <svg viewBox="0 0 128 128" className="absolute inset-0 size-full">
          <line x1={64 + 40 * Math.cos(tickAngle)} y1={64 + 40 * Math.sin(tickAngle)} x2={64 + 63 * Math.cos(tickAngle)} y2={64 + 63 * Math.sin(tickAngle)}
            stroke="var(--ink)" strokeWidth="2.5" strokeLinecap="round" />
        </svg>
        <div className="absolute inset-0 grid place-items-center text-center">
          <div>
            <div className={cx("num font-display font-extrabold tracking-[-0.03em] text-ink", compact ? "text-[30px] leading-8" : "text-[38px] leading-10")}>{e.value_pct.toFixed(1)}<span className="text-[0.5em] align-top">%</span></div>
            <div className="text-[11px] text-muted font-medium">{e.mmol_mol} mmol/mol</div>
          </div>
        </div>
      </div>
      <div className="min-w-0 flex flex-col gap-2">
        <span className={cx("inline-flex items-center gap-1.5 self-start rounded-full px-2.5 py-1 text-[12.5px] font-bold",
          at ? "bg-ok-soft text-ok" : "bg-warn-soft text-warn")}>
          {at ? <CheckCircle2 className="size-3.5" /> : <AlertTriangle className="size-3.5" />}
          {t(at ? "est.atTarget" : "est.aboveTarget", { t: target })}
        </span>
        <div className="text-[13px] text-ink-2">
          {t("est.avg")}: <b className="num">{showGlucose(e.weighted_mean_mg_dl, unit)} {unit}</b>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <span className={cx("rounded-full px-2 py-0.5 text-[11.5px] font-semibold", e.calibrated ? "bg-brand-soft text-brand-text" : "bg-surface-3 text-muted")}>
            {t(e.calibrated ? "est.calibrated" : "est.uncalibrated")}
          </span>
          <span className="rounded-full px-2 py-0.5 text-[11.5px] font-semibold bg-surface-3 text-muted">{t(e.confidence === "good" ? "est.conf.good" : "est.conf.fair")}</span>
        </div>
        {!compact && <p className="text-[12.5px] text-muted leading-5 max-w-md">{t("est.explain")} <b className="text-ink-2">{t("est.notLab")}</b></p>}
      </div>
    </div>
  );
}

const SEV = {
  danger: { cls: "border-danger/25 bg-danger-soft", ic: "text-danger", Icon: ShieldAlert },
  warn: { cls: "border-warn/25 bg-warn-soft", ic: "text-warn", Icon: AlertTriangle },
  info: { cls: "border-line bg-surface-2", ic: "text-brand-text", Icon: Info },
};

export function FlagCard({ f }: { f: GFlag }) {
  const { t } = useI18n();
  const x = flagText(f, t);
  const s = SEV[f.severity] ?? SEV.info;
  return (
    <div className={cx("rounded-xl border px-4 py-3.5 flex gap-3", s.cls)}>
      <s.Icon className={cx("size-5 shrink-0 mt-0.5", s.ic)} />
      <div className="min-w-0">
        <div className="font-bold text-ink text-[14px]">{x.title}</div>
        <p className="text-[13px] text-ink-2 leading-5 mt-0.5">{x.message}</p>
        {x.action && (
          <div className="mt-2 inline-flex items-center gap-1.5 rounded-full bg-surface px-2.5 py-1 text-[12.5px] font-bold text-ink border border-line">
            <Stethoscope className="size-3.5 text-brand-text" /> {x.action}
          </div>
        )}
      </div>
    </div>
  );
}

export function TagTable({ rows, unit }: { rows: TagRow[]; unit: Unit }) {
  const { t } = useI18n();
  return (
    <div className="flex flex-col gap-2.5">
      {rows.map((r) => (
        <div key={r.tag} className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5 items-center">
          <div className="flex items-center gap-2 min-w-0">
            <TagDot tag={r.tag} />
            <span className="text-[13.5px] font-semibold text-ink truncate">{t(`tagShort.${r.tag}`)}</span>
            <span className="text-[12px] text-faint">· {r.n}</span>
          </div>
          <div className="text-right text-[13px] num">
            <b>{showGlucose(r.mean_mg_dl, unit)}</b> <span className="text-muted">{unit}</span>
          </div>
          <div className="col-span-2 flex items-center gap-2.5">
            <div className="h-2 flex-1 rounded-full bg-surface-3 overflow-hidden">
              <div className="h-full rounded-full" style={{ width: `${r.in_target_pct}%`, background: r.in_target_pct >= 70 ? "var(--ok)" : r.in_target_pct >= 40 ? "var(--warn)" : "var(--danger)" }} />
            </div>
            <span className="text-[12px] text-muted num w-[118px] text-right whitespace-nowrap">
              {Math.round(r.in_target_pct)}% {t("byTag.inTarget")}
            </span>
          </div>
          <div className="col-span-2 text-[11.5px] text-faint -mt-1">
            {t("byTag.target")}: {showGlucose(r.target_mg_dl[0], unit)}–{showGlucose(r.target_mg_dl[1], unit)} {unit}
          </div>
        </div>
      ))}
    </div>
  );
}

/** Scatter of readings over time, coloured by when they were taken, with the 70-180 mg/dl band. */
export function ReadingsChart({ readings, unit, days = 30, height = 260 }: { readings: Reading[]; unit: Unit; days?: number; height?: number }) {
  const c = useChartColors();
  const { t } = useI18n();
  const since = Date.now() - days * 86400000;
  const data = readings.filter((r) => new Date(r.time).getTime() >= since);
  const lo = fromMgdl(70, unit), hi = fromMgdl(180, unit);
  const maxY = Math.max(fromMgdl(250, unit), ...data.map((r) => fromMgdl(toMgdl(r.value, r.unit), unit)));
  const yTicks = (unit === "mmol/l" ? [0, 3.9, 10, 13.9, 20, 25, 30] : [0, 70, 180, 250, 350, 450]).filter((_, i, a) => i < 3 || a[i - 1] < maxY);
  const yMax = yTicks[yTicks.length - 1];
  return (
    <div>
      <div style={{ height }}>
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
            <CartesianGrid stroke={c.grid} vertical={false} />
            <ReferenceArea y1={lo} y2={hi} fill="var(--ok)" fillOpacity={0.08} />
            <ReferenceLine y={lo} stroke="var(--danger)" strokeDasharray="4 4" strokeOpacity={0.6} />
            <XAxis type="number" dataKey="x" domain={[since, Date.now()]} tick={{ fontSize: 11, fill: c.axis }} stroke={c.line}
              tickFormatter={(v) => new Date(v).toLocaleDateString("en-GB", { day: "numeric", month: "short" })} />
            <YAxis type="number" dataKey="y" domain={[0, yMax]} ticks={yTicks} interval={0}
              tick={{ fontSize: 11, fill: c.axis }} stroke={c.line} />
            <ZAxis range={[46, 46]} />
            <Tooltip cursor={false} content={({ payload }) => {
              const p = payload?.[0]?.payload as { y: number; x: number; tag: Tag } | undefined;
              if (!p) return null;
              return (
                <div className="rounded-lg border border-line bg-surface px-3 py-2 text-[12px] shadow-pop">
                  <b className="num">{unit === "mmol/l" ? p.y.toFixed(1) : Math.round(p.y)} {unit}</b>
                  <div className="text-muted">{t(`tagShort.${p.tag}`)} · {new Date(p.x).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}</div>
                </div>
              );
            }} />
            {TAGS.map((tag) => (
              <Scatter key={tag} data={data.filter((r) => r.tag === tag).map((r) => ({ x: new Date(r.time).getTime(), y: fromMgdl(toMgdl(r.value, r.unit), unit), tag }))}
                fill={TAG_COLOR[tag]} fillOpacity={0.9} />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 mt-2 text-[12px] text-muted">
        {TAGS.filter((tag) => data.some((r) => r.tag === tag)).map((tag) => (
          <span key={tag} className="inline-flex items-center gap-1.5"><TagDot tag={tag} />{t(`tagShort.${tag}`)}</span>
        ))}
        <span className="inline-flex items-center gap-1.5"><span className="inline-block w-3 h-2.5 rounded-sm" style={{ background: "var(--ok)", opacity: 0.2 }} />{showGlucose(70, unit)}–{showGlucose(180, unit)} {unit}</span>
      </div>
    </div>
  );
}
