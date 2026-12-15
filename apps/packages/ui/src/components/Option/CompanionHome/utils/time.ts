export type FormattedRelativeTimestamp = {
  label: string
  dateTime?: string
  title?: string
}

const MINUTE_MS = 60_000
const HOUR_MS = 60 * MINUTE_MS
const DAY_MS = 24 * HOUR_MS

export function formatRelativeHomeTimestamp(
  value: string | null | undefined,
  nowMs: number = Date.now()
): FormattedRelativeTimestamp {
  if (!value) {
    return { label: "Recently" }
  }
  const timestamp = Date.parse(value)
  if (!Number.isFinite(timestamp)) {
    return { label: "Recently" }
  }

  const date = new Date(timestamp)
  const iso = date.toISOString()
  const title = new Intl.DateTimeFormat("en", {
    dateStyle: "medium",
    timeStyle: "short"
  }).format(date)
  const diffMs = nowMs - timestamp

  if (diffMs < 0) {
    const absMs = Math.abs(diffMs)
    if (absMs < HOUR_MS) {
      const mins = Math.max(1, Math.round(absMs / MINUTE_MS))
      return { label: `In ${mins}m`, dateTime: iso, title }
    }
    if (absMs < DAY_MS) {
      const hrs = Math.max(1, Math.round(absMs / HOUR_MS))
      return { label: `In ${hrs}h`, dateTime: iso, title }
    }
    return {
      label: new Intl.DateTimeFormat("en", { month: "short", day: "numeric" }).format(date),
      dateTime: iso,
      title
    }
  }

  if (diffMs < MINUTE_MS) {
    return { label: "Just now", dateTime: iso, title }
  }
  if (diffMs < HOUR_MS) {
    return { label: `${Math.floor(diffMs / MINUTE_MS)}m ago`, dateTime: iso, title }
  }
  if (diffMs < DAY_MS) {
    return { label: `${Math.floor(diffMs / HOUR_MS)}h ago`, dateTime: iso, title }
  }
  if (diffMs < 2 * DAY_MS) {
    return { label: "Yesterday", dateTime: iso, title }
  }
  if (diffMs < 7 * DAY_MS) {
    return { label: `${Math.floor(diffMs / DAY_MS)}d ago`, dateTime: iso, title }
  }

  return {
    label: new Intl.DateTimeFormat("en", { month: "short", day: "numeric" }).format(date),
    dateTime: iso,
    title
  }
}
