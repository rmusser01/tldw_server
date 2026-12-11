import React from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import { Badge } from "@/components/ui/primitives/Badge"
import type { WatchlistSource } from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { isOverdue } from "../shared/next-run"
import { SOURCE_STATUS_BADGE, getSourceStatusVisual, isSourcePaused } from "./sourceStatus"

interface SourceHealthSummaryProps {
  source: WatchlistSource
  onResume: (source: WatchlistSource) => void
  onEdit?: (source: WatchlistSource) => void
}

/** What a feed's checks have been doing, and how to restart a paused one. */
export const SourceHealthSummary: React.FC<SourceHealthSummaryProps> = ({
  source,
  onResume,
  onEdit
}) => {
  const { t } = useTranslation(["watchlists"])
  const visual = getSourceStatusVisual(source.status, source.active, t)
  const paused = isSourcePaused(source)
  const errors = source.consec_errors ?? 0
  const when = (value: string | null | undefined) =>
    value ? formatRelativeTime(value, t) : t("watchlists:sources.never", "Never")
  const waiting = source.active && source.defer_until && !isOverdue(source.defer_until)

  const facts: Array<[string, string]> = [
    [t("watchlists:sources.health.lastSuccess", "Last successful check"), when(source.last_success_at)],
    [t("watchlists:sources.health.lastChecked", "Last checked"), when(source.last_scraped_at)]
  ]
  if (errors > 0) facts.push([t("watchlists:sources.health.failedChecks", "Failed checks in a row"), String(errors)])
  if (waiting) facts.push([t("watchlists:sources.health.nextCheck", "Next check"), when(source.defer_until)])

  return (
    <section className="mb-6 space-y-3" data-testid="watchlists-source-health">
      <Badge variant={SOURCE_STATUS_BADGE[visual.color]}>{visual.label}</Badge>
      {paused && (
        <p className="m-0 text-sm text-text">
          {t(
            "watchlists:sources.health.pausedHelp",
            "This feed failed {{count}} checks in a row, so it was paused. Fix its address, or resume to try again.",
            { count: errors }
          )}
        </p>
      )}
      <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
        {facts.map(([name, value]) => (
          <React.Fragment key={name}>
            <dt className="text-text-muted">{name}</dt>
            <dd className="m-0 text-text">{value}</dd>
          </React.Fragment>
        ))}
      </dl>
      {(paused || onEdit) && (
        <div className="flex flex-wrap items-center gap-2">
          {paused && (
            <Button type="primary" onClick={() => onResume(source)}>
              {t("watchlists:sources.resume", "Resume feed")}
            </Button>
          )}
          {onEdit && (
            <Button onClick={() => onEdit(source)}>
              {t("watchlists:runs.sources.edit", "Edit feed")}
            </Button>
          )}
        </div>
      )}
    </section>
  )
}
