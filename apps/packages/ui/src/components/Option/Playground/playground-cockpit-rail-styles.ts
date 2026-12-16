export type CockpitRailTone =
  | "success"
  | "warning"
  | "danger"
  | "info"
  | "focus"
  | "muted";

export const cockpitRailStyles = {
  stack: "flex min-w-0 flex-col text-sm",
  section: "min-w-0 border-b border-border/70 pb-4 pt-2 last:border-b-0",
  heading: "text-body font-semibold text-text",
  value: "mt-1 text-sm font-medium text-text",
  muted: "mt-1 text-xs text-text-muted",
  action:
    "inline-flex min-h-9 items-center rounded-md border border-border/70 bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus",
  clearAction:
    "inline-flex min-h-9 min-w-9 shrink-0 items-center justify-center rounded-md px-1.5 py-1 text-xs font-medium text-text-muted hover:bg-surface2 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus",
  collapseAction:
    "inline-flex h-9 w-9 shrink-0 items-center justify-center rounded border border-border/70 bg-surface2 text-text-muted hover:bg-surface hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus",
  inset: "rounded-md border border-border/60 bg-bg/70 px-2.5 py-2",
  compactInset: "rounded-md border border-border/60 bg-bg/70 px-2 py-1.5",
  emptyInset:
    "rounded-md border border-dashed border-border/70 bg-bg/60 px-2.5 py-2 text-xs text-text-muted",
  tag: "rounded border border-border/70 bg-surface2 px-2 py-0.5",
  inlineTag:
    "flex items-center gap-1 rounded border border-border/70 bg-surface2 px-2 py-0.5",
  pill: "max-w-full rounded-full border px-2 py-0.5 text-caption [overflow-wrap:anywhere] font-semibold",
  smallPill: "max-w-full [overflow-wrap:anywhere] rounded-full border px-1.5 py-0.5 text-caption",
};

export const cockpitRailDisabledActionClass = `${cockpitRailStyles.action} disabled:cursor-not-allowed disabled:opacity-55 disabled:hover:bg-surface2`;

export const cockpitRailToneClass = (tone: CockpitRailTone): string => {
  if (tone === "success") return "border-success/40 bg-success/10 text-text";
  if (tone === "warning") return "border-warn/40 bg-warn/10 text-text";
  if (tone === "danger") return "border-danger/40 bg-danger/10 text-text";
  if (tone === "info") return "border-primary/40 bg-primary/10 text-text";
  if (tone === "focus") return "border-focus/40 bg-focus/10 text-text";
  return "border-border bg-surface2 text-text-muted";
};
