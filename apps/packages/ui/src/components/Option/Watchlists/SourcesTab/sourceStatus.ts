import type { BadgeVariant } from "@/components/ui/primitives/Badge"
import type { WatchlistSource } from "@/types/watchlists"

export type SourceStatusIconToken =
  | "healthy"
  | "activity"
  | "attention"
  | "error"
  | "neutral"

export interface SourceStatusVisual {
  color: "green" | "blue" | "gold" | "red" | "default"
  label: string
  iconToken: SourceStatusIconToken
}

/** The part of i18next's `t` this module needs. */
type Translate = (key: string, text: string, vars?: Record<string, unknown>) => unknown

const English: Translate = (_key, text, vars) =>
  text.replace(/\{\{(\w+)\}\}/g, (_match, name) => String(vars?.[name] ?? ""))

type StatusEntry = Omit<SourceStatusVisual, "label"> & { key: string; text: string }

const entry = (
  key: string,
  text: string,
  color: SourceStatusVisual["color"],
  iconToken: SourceStatusIconToken
): StatusEntry => ({ key, text, color, iconToken })

const HEALTHY = entry("healthy", "Healthy", "green", "healthy")
const UNCHANGED = entry("unchanged", "No changes", "green", "healthy")
const ERROR = entry("error", "Error", "red", "error")

const SOURCE_STATUS_MAP: Record<string, StatusEntry> = {
  ok: HEALTHY,
  healthy: HEALTHY,
  ready: HEALTHY,
  running: entry("running", "Running", "blue", "activity"),
  pending: entry("pending", "Pending", "blue", "activity"),
  queued: entry("queued", "Queued", "blue", "activity"),
  backoff: entry("backoff", "Backoff", "gold", "attention"),
  deferred: entry("deferred", "Deferred", "gold", "attention"),
  stale: entry("stale", "Stale", "gold", "attention"),
  warning: entry("warning", "Warning", "gold", "attention"),
  error: ERROR,
  failed: entry("failed", "Failed", "red", "error"),
  unreachable: entry("unreachable", "Unreachable", "red", "error"),
  "not modified": UNCHANGED,
  "not modified backoff": UNCHANGED,
  "forum disabled": entry("forumsOff", "Forums turned off", "default", "neutral"),
  partial: entry("partial", "Some articles unreadable", "gold", "attention"),
  skipped: entry("skipped", "Skipped", "gold", "attention")
}

export const SOURCE_STATUS_BADGE: Record<SourceStatusVisual["color"], BadgeVariant> = {
  green: "success",
  blue: "info",
  gold: "warning",
  red: "danger",
  default: "secondary"
}

const label = (t: Translate, key: string, text: string, vars?: Record<string, unknown>): string =>
  String(t(`watchlists:sources.statusLabels.${key}`, text, vars))

/** Plain-language labels for the detail after "error:" (an HTTP code or a pipeline stage). */
const errorLabel = (detail: string, t: Translate): string => {
  if (detail === "processing" || detail === "extraction") return label(t, "unreadable", "Could not read articles")
  const code = Number(detail)
  if (code === 404 || code === 410) return label(t, "notFound", "Not found ({{code}})", { code: detail })
  if (code === 401 || code === 403) return label(t, "denied", "Access denied ({{code}})", { code: detail })
  if (code === 429) return label(t, "tooManyRequests", "Too many requests ({{code}})", { code: detail })
  if (code >= 500) return label(t, "serverError", "Server error ({{code}})", { code: detail })
  return code > 0
    ? label(t, "errorCode", "Error ({{code}})", { code: detail })
    : label(t, ERROR.key, ERROR.text)
}

const toTitleCase = (value: string): string =>
  value
    .split(" ")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ")

const normalizeStatus = (status: string): string =>
  status.trim().toLowerCase().replace(/[_-]+/g, " ").replace(/\s+/g, " ")

export type SourceHealthCategory = "healthy" | "paused" | "error" | "inactive"

/** Whether the server switched this feed off after repeated failed checks. */
export const isSourcePaused = (source: Pick<WatchlistSource, "active" | "status">): boolean =>
  !source.active && normalizeStatus(source.status ?? "").startsWith("paused")

/** Classifies a feed into one of the toolbar health filter buckets. */
export const getSourceHealthCategory = (
  source: Pick<WatchlistSource, "active" | "status" | "defer_until" | "consec_errors">
): SourceHealthCategory => {
  if (isSourcePaused(source)) return "paused"
  if (!source.active) return "inactive"
  const visual = getSourceStatusVisual(source.status, source.active)
  const normalized = normalizeStatus(source.status ?? "")
  const isQuietDeferral =
    (source.consec_errors ?? 0) === 0 &&
    (normalized.startsWith("not modified") || normalized.startsWith("304") || normalized === "deferred")
  const hasFutureBackoff =
    typeof source.defer_until === "string" && Date.parse(source.defer_until) > Date.now()
  if (isQuietDeferral) {
    return "healthy"
  }
  if (
    visual.color === "red" ||
    visual.color === "gold" ||
    hasFutureBackoff ||
    (source.consec_errors ?? 0) > 0
  ) {
    return "error"
  }
  return "healthy"
}

export const getSourceStatusVisual = (
  status: string | null | undefined,
  active: boolean,
  t: Translate = English
): SourceStatusVisual => {
  const normalized = normalizeStatus(status ?? "")
  // The pipeline qualifies a status after a colon: "error:404", "partial:extraction".
  const [base, detail = ""] = normalized.split(":", 2)

  if (base === "paused") {
    if (!active) {
      return {
        color: "gold",
        iconToken: "attention",
        label: detail
          ? label(t, "pausedReason", "Paused: {{reason}}", { reason: errorLabel(detail, t) })
          : label(t, "paused", "Paused after errors")
      }
    }
    return {
      color: "blue",
      iconToken: "activity",
      label: label(t, "pending", "Pending")
    }
  }

  if (!active) return { color: "default", iconToken: "neutral", label: label(t, "inactive", "Inactive") }
  if (!normalized) return { color: "default", iconToken: "neutral", label: label(t, "unknown", "Unknown") }

  const match = SOURCE_STATUS_MAP[normalized] ?? (detail ? SOURCE_STATUS_MAP[base] : undefined)
  if (!match) return { color: "default", iconToken: "neutral", label: toTitleCase(normalized) }

  return {
    color: match.color,
    iconToken: match.iconToken,
    label: match === ERROR ? errorLabel(detail, t) : label(t, match.key, match.text)
  }
}
