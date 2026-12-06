import type { ReactNode } from "react";

export const Spinner = ({ label }: { label?: string }) => (
  <div className="flex items-center gap-2 text-sm text-stone-500 py-6 justify-center">
    <span className="h-4 w-4 animate-spin rounded-full border-2 border-stone-300 border-t-brand-600" />
    {label}
  </div>
);

export const Card = ({ children, className = "" }: { children: ReactNode; className?: string }) => (
  <div className={`rounded-xl border border-stone-200 bg-white shadow-sm ${className}`}>{children}</div>
);

export const Chip = ({ children, tone = "stone" }: { children: ReactNode; tone?: "stone" | "brand" | "clay" | "red" | "amber" }) => {
  const t = {
    stone: "bg-stone-100 text-stone-600",
    brand: "bg-brand-50 text-brand-700 ring-1 ring-brand-200",
    clay: "bg-clay-50 text-clay-700 ring-1 ring-clay-200",
    red: "bg-red-50 text-red-700 ring-1 ring-red-200",
    amber: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  }[tone];
  return <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${t}`}>{children}</span>;
};

export const Btn = ({ children, onClick, kind = "primary", disabled, title, type = "button" }: {
  children: ReactNode; onClick?: () => void; kind?: "primary" | "ghost" | "danger"; disabled?: boolean; title?: string; type?: "button" | "submit";
}) => {
  const k = {
    primary: "bg-brand-600 text-white hover:bg-brand-700 disabled:bg-stone-300",
    ghost: "bg-white text-stone-700 ring-1 ring-stone-300 hover:bg-stone-50 disabled:text-stone-400",
    danger: "bg-white text-red-700 ring-1 ring-red-200 hover:bg-red-50",
  }[kind];
  return (
    <button type={type} title={title} disabled={disabled} onClick={onClick}
      className={`rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${k}`}>{children}</button>
  );
};

export const Toggle = ({ on, set, label, hint }: { on: boolean; set: (v: boolean) => void; label: string; hint?: string }) => (
  <label className="flex items-center gap-2 text-sm text-stone-700 cursor-pointer select-none" title={hint}>
    <button type="button" role="switch" aria-checked={on} onClick={() => set(!on)}
      className={`relative h-5 w-9 rounded-full transition-colors ${on ? "bg-brand-600" : "bg-stone-300"}`}>
      <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition-all ${on ? "left-4.5" : "left-0.5"}`} />
    </button>
    {label}
  </label>
);

export const Bar = ({ label, value, hint }: { label: string; value: number; hint?: string }) => (
  <div className="flex items-center gap-2 text-xs" title={hint}>
    <span className="w-20 shrink-0 text-stone-500">{label}</span>
    <div className="h-1.5 flex-1 rounded-full bg-stone-100">
      <div className="h-1.5 rounded-full bg-brand-500" style={{ width: `${Math.max(2, Math.min(100, value * 100))}%` }} />
    </div>
    <span className="w-9 text-right tabular-nums text-stone-500">{value.toFixed(2)}</span>
  </div>
);

export const Empty = ({ children }: { children: ReactNode }) => (
  <div className="rounded-xl border border-dashed border-stone-300 p-10 text-center text-sm text-stone-500">{children}</div>
);

export const ErrorBox = ({ children }: { children: ReactNode }) => (
  <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">{children}</div>
);

export const fmtDate = (epoch: number) => (epoch ? new Date(epoch * 1000).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "");
