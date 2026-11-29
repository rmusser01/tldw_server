import type { TFunction } from "i18next"
import { formatRelativeTime } from "@/utils/dateFormatters"

const GRACE_MS = 60_000

/** A scheduled time that has passed is a missed run, not the next one. */
export const isOverdue = (nextRunAt: string): boolean => Date.parse(nextRunAt) < Date.now() - GRACE_MS

export const describeNextRun = (nextRunAt: string, t: TFunction, options?: { compact?: boolean }): string => {
  const time = formatRelativeTime(nextRunAt, t, options)
  return isOverdue(nextRunAt)
    ? t("watchlists:schedule.overdue", "Overdue, was due {{time}}", { time })
    : t("watchlists:healthBar.nextRun", "Next run {{time}}", { time })
}
