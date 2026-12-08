import { ArrowRight, Activity, Droplet, Clock, ArrowDown, ArrowUp, FlaskConical, Microscope } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { PageHeader } from "@/components/ui";
import { useI18n, type Key } from "@/lib/i18n";

function Topic({ icon, title, body, tint }: { icon: ReactNode; title: Key; body: Key; tint: string }) {
  const { t } = useI18n();
  return (
    <article className="bg-surface border border-line rounded-2xl p-6 shadow-card">
      <div className="size-11 rounded-xl grid place-items-center [&_svg]:size-5" style={{ background: `color-mix(in srgb, ${tint} 14%, transparent)`, color: tint }}>{icon}</div>
      <h2 className="mt-4 text-[18px] font-bold">{t(title)}</h2>
      <p className="mt-2 text-[14.5px] leading-7 text-ink-2">{t(body)}</p>
    </article>
  );
}

export default function Learn() {
  const { t } = useI18n();
  return (
    <div>
      <PageHeader eyebrow={t("nav.learn")} title={t("learn.title")} description={t("learn.description")} />
      <div className="grid md:grid-cols-2 gap-4">
        <Topic icon={<Droplet />} title="learn.sugar.t" body="learn.sugar.b" tint="var(--brand)" />
        <Topic icon={<FlaskConical />} title="learn.a1c.t" body="learn.a1c.b" tint="var(--viz-4)" />
        <Topic icon={<Clock />} title="learn.when.t" body="learn.when.b" tint="var(--viz-5)" />
        <Topic icon={<ArrowDown />} title="learn.low.t" body="learn.low.b" tint="var(--danger)" />
        <Topic icon={<ArrowUp />} title="learn.high.t" body="learn.high.b" tint="var(--warn)" />
      </div>
      <h2 className="mt-10 text-[20px] font-bold">{t("learn.explore")}</h2>
      <p className="text-[14px] text-muted mt-1 mb-4">{t("learn.exploreSub")}</p>
      <div className="grid sm:grid-cols-2 gap-4">
        {([["/cells", <Microscope key="m" />, "learn.cells"], ["/physiology/meal", <Activity key="a" />, "learn.meal"]] as const).map(([to, icon, label]) => (
          <Link key={to} to={to} className="group flex items-center gap-4 rounded-2xl border border-line bg-surface p-5 shadow-card hover:shadow-pop hover:border-line-strong transition-all">
            <div className="size-11 rounded-xl bg-brand-soft text-brand-text grid place-items-center [&_svg]:size-5">{icon}</div>
            <span className="flex-1 font-bold text-[15px]">{t(label)}</span>
            <ArrowRight className="size-4 text-faint group-hover:text-brand-text group-hover:translate-x-0.5 transition" />
          </Link>
        ))}
      </div>
    </div>
  );
}
