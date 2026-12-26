import React from "react"
import type { RadarCheck, RadarMonitor } from "@/types/research-radar"
import { isRadarProvider, providerNames, radarStatus } from "../shared/radar-labels"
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

/** Academic coverage lives on the run and can be incomplete even with zero matches. */
export function AcademicCoverage({ check }: { check: RadarCheck }) {
  const { t } = useTranslation("watchlists")
  return (
    <div className="space-y-1 text-sm">
      <strong>{check.status === "partial"
        ? t("watchlists:radar.partial", "Partial coverage")
        : check.status !== "succeeded"
          ? t("watchlists:radar.checkFailed", "Search failed")
          : check.new_count === 0
            ? t("watchlists:radar.noPapers", "No new papers")
            : t("watchlists:radar.new", "{{total}} new papers", { total: check.new_count })}</strong>
      {Object.entries(check.providers).map(([name, coverage]) => (
        <p key={name} className="m-0">
          {isRadarProvider(name) ? providerNames[name] : name} · {radarStatus(coverage.status, t)}
          {coverage.start && coverage.end && ` · ${coverage.start} – ${coverage.end}`}
          {" · "}{t("watchlists:radar.counts", "{{added}} new from {{total}} records", {
            added: coverage.new_count, total: coverage.count
          })}
          {!!coverage.skipped && <> · {t("watchlists:radar.skipped", "Unreadable records skipped: {{total}}", {
            total: coverage.skipped
          })}</>}
          {coverage.baseline && <> · {t("watchlists:radar.baseline", "Initial history")}</>}
          {coverage.retry_at && <> · {t("watchlists:radar.retryAt", "Retry after {{time}}", {
            time: new Date(coverage.retry_at).toLocaleString()
          })}</>}
        </p>
      ))}
    </div>
  )
}

export function AcademicHealthSummary({ monitor }: { monitor: RadarMonitor }) {
  const { t } = useTranslation("watchlists")
  const { health, status, spec } = monitor
  const { timezone, local_time } = spec.schedule
  const active = status === "active"
  return (
    <div className="space-y-2 text-sm">
      <p className="m-0 text-text-muted">
        {status === "pending" ? t("watchlists:radar.pending", "Awaiting schedule")
          : status === "deleted" ? t("watchlists:radar.deleted", "Deleted")
          : status === "paused" ? t("watchlists:radar.paused", "Paused")
          : t("watchlists:radar.active", "Active")}
        {" · "}{spec.query.providers.map(name => providerNames[name]).join(", ")}
        {" · "}{local_time} {timezone} · {t("watchlists:radar.revision", "Revision {{number}}", { number: monitor.revision })}
      </p>
      {spec.citation && <p>{t("watchlists:radarCitation.coverage", "Direct citations of {{seed}} · One OpenAlex request per check · Up to {{limit}} papers", {
        seed: spec.citation.openalex_id, limit: spec.limits.works_per_run
      })}</p>}
      {active && health.overdue && <p role="alert" className="font-medium">{t("watchlists:radar.overdue", "Overdue since {{date}}. Catch-up is pending.", { date: health.overdue.slot })}</p>}
      {active && health.missed && !health.overdue && <p role="alert" className="font-medium">{t("watchlists:radar.missed", "Missed check on {{date}}. Check now to recover.", { date: health.missed.slot })}</p>}
      <p className="m-0">
        {active && monitor.next_run_at && <>{t("watchlists:radar.next", "Next check")} · {new Date(monitor.next_run_at).toLocaleString()} · </>}
        {t("watchlists:sources.health.lastSuccess", "Last successful check")} · {health.last_success
          ? new Date(health.last_success).toLocaleString()
          : t("watchlists:sources.never", "Never")}
      </p>
      {health.last_check && <AcademicCoverage check={health.last_check} />}
    </div>
  )
}
