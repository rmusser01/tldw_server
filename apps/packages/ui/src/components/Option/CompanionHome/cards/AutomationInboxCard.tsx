import { Link } from "react-router-dom"
import { useTranslation } from "react-i18next"
import type { AutomationHomeSourceStates } from "../hooks"

import type {
  ScheduledTaskAutomationHomeItem,
  ScheduledTaskResultSeverity
} from "../../ScheduledTasks/scheduled-task-results"
import { formatRelativeHomeTimestamp } from "../utils/time"

type AutomationInboxCardProps = {
  items: ScheduledTaskAutomationHomeItem[]
  loading: boolean
  partial: boolean
  error: string | null
  sourceStates?: AutomationHomeSourceStates
  maxItems?: number
  onRetry?: () => void
}

const severityClasses = (severity: ScheduledTaskResultSeverity): string => {
  if (severity === "error") {
    return "border-danger/40 bg-danger/10 text-text"
  }
  if (severity === "warning") {
    return "border-warn/40 bg-warn/15 text-text"
  }
  if (severity === "success") {
    return "border-success/40 bg-success/15 text-text"
  }
  return "border-primary/40 bg-primary/10 text-text"
}

export function AutomationInboxCard({
  items,
  loading,
  partial,
  error,
  sourceStates,
  maxItems = 4,
  onRetry
}: AutomationInboxCardProps) {
  const { t } = useTranslation()
  const visibleItems = items.slice(0, maxItems)
  const hasItems = visibleItems.length > 0
  const hasMore = items.length > visibleItems.length
  const deniedPermissions = [
    sourceStates?.tasks === "denied" || sourceStates?.results === "denied" ? "tasks.read" : null,
    sourceStates?.notifications === "denied" ? "notifications.read" : null
  ].filter(Boolean)
  const states = Object.values(sourceStates ?? {})
  const accessDescription = deniedPermissions.length
    ? t("companionHome.automationInbox.permissionRequired", {
        defaultValue: "Your account does not have the required permissions: {permissions}.",
        permissions: deniedPermissions.join(", ")
      })
    : states.includes("unsupported")
      ? t("companionHome.automationInbox.unsupported", {
          defaultValue: "Automation sources are not supported by this server."
        })
      : states.includes("unknown")
        ? t("companionHome.automationInbox.accessUnknown", {
            defaultValue: "Automation access could not be verified. Refresh to check again."
          })
        : null
  const accessLabel = deniedPermissions.length
    ? t("companionHome.automationInbox.accessRestricted", { defaultValue: "Automation access restricted" })
    : accessDescription
      ? t("companionHome.automationInbox.accessUnavailable", { defaultValue: "Automation access unavailable" })
      : null
  const isDegradedWithoutItems = !loading && !hasItems && Boolean(error || accessDescription)
  const signalCountLabel = `${items.length} signal${items.length === 1 ? "" : "s"}`
  const subtitle = loading && !hasItems
    ? t("companionHome.automationInbox.checking", { defaultValue: "Checking now" })
    : items.length > 0
      ? t("companionHome.automationInbox.signalCount", {
          count: items.length,
          defaultValue: signalCountLabel
        })
      : error || accessDescription
        ? t("companionHome.automationInbox.zeroSignals", { defaultValue: "0 signals" })
        : t(
            "companionHome.automationInbox.nothingNew",
            { defaultValue: "Nothing new from automations." }
          )
  const emptyLabel = loading
    ? t(
        "companionHome.automationInbox.loadingLabel",
        { defaultValue: "Loading automation signals" }
      )
    : accessLabel ?? (error && !hasItems
      ? error
      : t(
          "companionHome.automationInbox.emptyLabel",
          { defaultValue: "No automation results yet" }
        ))
  const emptyDescription = loading
    ? t(
        "companionHome.automationInbox.loadingDescription",
        { defaultValue: "Checking recent scheduled-task results and notifications." }
      )
    : accessDescription ?? (error && !hasItems
      ? t(
          "companionHome.automationInbox.errorDescription",
          {
            defaultValue:
              "Scheduled-task results are temporarily unavailable. Other Home cards remain available."
          }
        )
      : t(
          "companionHome.automationInbox.emptyDescription",
          {
            defaultValue:
              "Results and failures from scheduled tasks appear here after a run. Future scheduled questions and agent outputs appear here only when routed by task visibility policy."
          }
        ))

  return (
    <section className="flex min-w-0 flex-col rounded-xl border border-border bg-surface p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-base font-semibold text-text">
            {t("companionHome.automationInbox.title", {
              defaultValue: "Automation Inbox"
            })}
          </h2>
          <p className="mt-0.5 text-xs text-text-muted">{subtitle}</p>
        </div>
        <span className="shrink-0 rounded-full border border-border bg-surface2 px-2.5 py-0.5 text-xs font-semibold tabular-nums text-text-muted">
          {isDegradedWithoutItems ? "—" : items.length}
        </span>
      </div>

      {(error || accessDescription) && partial && hasItems ? (
        <div className="mt-3 flex flex-wrap items-start justify-between gap-2 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2.5">
          <div className="min-w-0 flex-1">
            <div className="text-xs font-semibold text-text">
              {t(
                "companionHome.automationInbox.partialTitle",
                { defaultValue: "Partial automation data" }
              )}
            </div>
            {accessDescription ? <p className="mt-0.5 text-xs leading-5 text-text-muted">{accessDescription}</p> : null}
            {error ? <p className="mt-0.5 text-xs leading-5 text-text-muted">{error}</p> : null}
          </div>
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="shrink-0 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2"
            >
              {t("common:retry", { defaultValue: "Retry" })}
            </button>
          ) : null}
        </div>
      ) : null}

      {hasItems ? (
        <ul className="mt-3 space-y-2">
          {visibleItems.map((item) => {
            const ts = formatRelativeHomeTimestamp(item.updatedAt)
            return (
              <li
                key={item.id}
                className="overflow-hidden rounded-lg border border-border/80 bg-bg/60 p-3 transition-colors hover:border-border-strong"
              >
                <Link
                  className="block min-w-0 rounded-md text-inherit no-underline focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  to={item.href}
                >
                  <div className="flex min-w-0 flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
                    <div className="min-w-0 flex-1">
                      <div className="break-words [overflow-wrap:anywhere] line-clamp-2 text-sm font-medium text-text">
                        {item.title}
                      </div>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold ${severityClasses(item.severity)}`}
                        >
                          {item.statusLabel}
                        </span>
                        <span className="rounded-full border border-border bg-surface px-2 py-0.5 text-[11px] font-medium text-text-muted">
                          {item.ownerLabel}
                        </span>
                      </div>
                    </div>
                    <time
                      dateTime={ts.dateTime}
                      title={ts.title}
                      className="shrink-0 whitespace-nowrap text-xs text-text-subtle"
                    >
                      {ts.label}
                    </time>
                  </div>
                  <p className="mt-1.5 break-words [overflow-wrap:anywhere] line-clamp-2 text-xs leading-5 text-text-muted">
                    {item.summary}
                  </p>
                </Link>
              </li>
            )
          })}
        </ul>
      ) : (
        <div className="mt-3 rounded-lg border border-dashed border-border bg-bg/50 p-4">
          <div className="text-sm font-medium text-text">{emptyLabel}</div>
          <p className="mt-1 text-xs leading-5 text-text-muted">{emptyDescription}</p>
          {accessDescription && error ? <p className="mt-1 text-xs leading-5 text-text-muted">{error}</p> : null}
          {isDegradedWithoutItems && onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 inline-flex items-center rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {t("common:retry", { defaultValue: "Retry" })}
            </button>
          ) : null}
        </div>
      )}

      {hasItems ? (
        <div className="mt-3 border-t border-border/70 pt-2.5">
          <Link
            to="/scheduled-tasks?tab=results"
            className="inline-flex items-center text-xs font-medium text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {hasMore
              ? t("companionHome.automationInbox.viewAllCount", {
                  count: items.length,
                  defaultValue: `View all ${items.length} in Scheduled Tasks`
                })
              : t("companionHome.automationInbox.openScheduledTasks", {
                  defaultValue: "Open Scheduled Tasks"
                })}
          </Link>
        </div>
      ) : null}
    </section>
  )
}
