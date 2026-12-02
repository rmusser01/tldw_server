import type { TFunction } from "i18next"

interface FormatRelativeTimeOptions {
  compact?: boolean
  /** BCP 47 language for dates older than a week; the browser's when unset. */
  locale?: string
}

const CLOCK_SKEW_TOLERANCE_MS = 60_000

const formatFutureTime = (
  date: Date,
  aheadMs: number,
  t: TFunction,
  { compact = false, locale }: FormatRelativeTimeOptions
): string => {
  const mins = Math.round(aheadMs / (1000 * 60))
  const hours = Math.round(aheadMs / (1000 * 60 * 60))
  const days = Math.round(aheadMs / (1000 * 60 * 60 * 24))

  if (mins < 60) {
    return compact
      ? t("common:relativeTime.inMinutesShort", { count: mins, defaultValue: `in ${mins}m` })
      : t("common:relativeTime.inMinutes", {
          count: mins,
          defaultValue: `in ${mins} minute${mins !== 1 ? "s" : ""}`
        })
  }
  if (hours < 24) {
    return compact
      ? t("common:relativeTime.inHoursShort", { count: hours, defaultValue: `in ${hours}h` })
      : t("common:relativeTime.inHours", {
          count: hours,
          defaultValue: `in ${hours} hour${hours !== 1 ? "s" : ""}`
        })
  }
  if (days < 7) {
    return compact
      ? t("common:relativeTime.inDaysShort", { count: days, defaultValue: `in ${days}d` })
      : t("common:relativeTime.inDays", {
          count: days,
          defaultValue: `in ${days} day${days !== 1 ? "s" : ""}`
        })
  }
  return date.toLocaleDateString(locale)
}

export const formatRelativeTime = (
  isoString: string,
  t: TFunction,
  options: FormatRelativeTimeOptions = {}
): string => {
  const date = new Date(isoString)
  if (Number.isNaN(date.getTime())) {
    return t("common:relativeTime.unknown", "Unknown")
  }
  const { compact = false, locale } = options
  const now = new Date()
  const diffMs = now.getTime() - date.getTime()
  const diffMins = Math.floor(diffMs / (1000 * 60))
  const diffHours = Math.floor(diffMs / (1000 * 60 * 60))
  const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24))

  // Server clocks can run slightly ahead; so under a minute ahead still reads as now.
  if (diffMs < -CLOCK_SKEW_TOLERANCE_MS) {
    return formatFutureTime(date, -diffMs, t, { compact, locale })
  }

  if (diffMins < 1) {
    return t("common:relativeTime.justNow", "Just now")
  }

  if (compact) {
    const agoShort = t("common:relativeTime.agoShort", "ago")

    if (diffMins < 60) {
      return t("common:relativeTime.minutesAgoShort", {
        count: diffMins,
        defaultValue: `${diffMins}m ${agoShort}`
      })
    }

    if (diffHours < 24) {
      return t("common:relativeTime.hoursAgoShort", {
        count: diffHours,
        defaultValue: `${diffHours}h ${agoShort}`
      })
    }

    if (diffDays < 7) {
      return t("common:relativeTime.daysAgoShort", {
        count: diffDays,
        defaultValue: `${diffDays}d ${agoShort}`
      })
    }

    return date.toLocaleDateString(locale)
  }

  if (diffMins < 60) {
    const defaultLabel = `${diffMins} minute${diffMins !== 1 ? "s" : ""} ago`
    return t("common:relativeTime.minutesAgo", {
      count: diffMins,
      defaultValue: defaultLabel
    })
  }

  if (diffHours < 24) {
    const defaultLabel = `${diffHours} hour${diffHours !== 1 ? "s" : ""} ago`
    return t("common:relativeTime.hoursAgo", {
      count: diffHours,
      defaultValue: defaultLabel
    })
  }

  if (diffDays < 7) {
    const defaultLabel = `${diffDays} day${diffDays !== 1 ? "s" : ""} ago`
    return t("common:relativeTime.daysAgo", {
      count: diffDays,
      defaultValue: defaultLabel
    })
  }

  return date.toLocaleDateString(locale)
}
