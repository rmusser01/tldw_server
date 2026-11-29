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

const SOURCE_STATUS_MAP: Record<string, SourceStatusVisual> = {
  ok: { color: "green", label: "Healthy", iconToken: "healthy" },
  healthy: { color: "green", label: "Healthy", iconToken: "healthy" },
  ready: { color: "green", label: "Healthy", iconToken: "healthy" },
  running: { color: "blue", label: "Running", iconToken: "activity" },
  pending: { color: "blue", label: "Pending", iconToken: "activity" },
  queued: { color: "blue", label: "Queued", iconToken: "activity" },
  backoff: { color: "gold", label: "Backoff", iconToken: "attention" },
  deferred: { color: "gold", label: "Deferred", iconToken: "attention" },
  stale: { color: "gold", label: "Stale", iconToken: "attention" },
  warning: { color: "gold", label: "Warning", iconToken: "attention" },
  error: { color: "red", label: "Error", iconToken: "error" },
  failed: { color: "red", label: "Failed", iconToken: "error" },
  unreachable: { color: "red", label: "Unreachable", iconToken: "error" },
  "not modified": { color: "green", label: "No changes", iconToken: "healthy" },
  "not modified backoff": { color: "green", label: "No changes", iconToken: "healthy" },
  "forum disabled": { color: "default", label: "Forums turned off", iconToken: "neutral" },
  partial: { color: "gold", label: "Some articles unreadable", iconToken: "attention" },
  skipped: { color: "gold", label: "Skipped", iconToken: "attention" }
}

/** Plain-language labels for the detail after "error:" (an HTTP code or a pipeline stage). */
const errorLabel = (detail: string): string => {
  if (detail === "processing") return "Could not read articles"
  if (detail === "extraction") return "Could not read articles"
  const code = Number(detail)
  if (code === 404 || code === 410) return `Not found (${code})`
  if (code === 401 || code === 403) return `Access denied (${code})`
  if (code === 429) return `Too many requests (${code})`
  if (code >= 500) return `Server error (${code})`
  return code > 0 ? `Error (${code})` : "Error"
}

const toTitleCase = (value: string): string =>
  value
    .split(" ")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ")

const normalizeStatus = (status: string): string =>
  status.trim().toLowerCase().replace(/[_-]+/g, " ").replace(/\s+/g, " ")

export const getSourceStatusVisual = (
  status: string | null | undefined,
  active: boolean
): SourceStatusVisual => {
  if (!active) {
    return { color: "default", label: "Inactive", iconToken: "neutral" }
  }

  if (!status || !status.trim()) {
    return { color: "default", label: "Unknown", iconToken: "neutral" }
  }

  const normalized = normalizeStatus(status)
  const mapped = SOURCE_STATUS_MAP[normalized]
  if (mapped) return mapped

  // The pipeline qualifies a status after a colon: "error:404", "partial:extraction".
  const [base, detail = ""] = normalized.split(":", 2)
  if (base === "error") return { ...SOURCE_STATUS_MAP.error, label: errorLabel(detail) }
  if (detail && SOURCE_STATUS_MAP[base]) return SOURCE_STATUS_MAP[base]

  return {
    color: "default",
    label: toTitleCase(normalized),
    iconToken: "neutral"
  }
}
