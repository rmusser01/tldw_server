import React from "react"
import { Link } from "react-router-dom"
import {
  Check,
  CheckCheck,
  Clock,
  ExternalLink,
  RotateCcw,
  Undo2,
  X
} from "lucide-react"

import {
  type HomeTriageFilter,
  type HomeTriageItem,
  type PendingUndoAction,
  type SnoozePreset
} from "./hooks/useHomeTriageStream"
import { formatRelativeHomeTimestamp } from "./utils/time"

type ActionCenterPanelProps = {
  items: HomeTriageItem[]
  filter: HomeTriageFilter
  onFilterChange: (next: HomeTriageFilter) => void
  counts: {
    all: number
    urgent: number
    automations: number
    reflections: number
    unread: number
  }
  personaFilterLabel?: string | null
  onClearPersonaFilter?: () => void
  hasMore: boolean
  remainingCount: number
  onLoadMore: () => void
  loading?: boolean
  degradedMessage?: string | null
  onRetryLoad?: () => void
  busyIds: ReadonlySet<string>
  actionError?: string | null
  onClearActionError?: () => void
  statusNotice?: string | null
  onClearStatusNotice?: () => void
  pendingUndo?: PendingUndoAction | null
  onUndo?: () => void
  onMarkRead: (item: HomeTriageItem) => void
  onMarkAllRead: () => void
  onSnooze: (item: HomeTriageItem, preset: SnoozePreset) => void
  onDismiss: (item: HomeTriageItem) => void
  onRetryAutomation: (item: HomeTriageItem) => void
  onMarkAutomationReviewed: (item: HomeTriageItem) => void
  onResolveApproval: (item: HomeTriageItem, decision: "approve" | "reject") => void
  personalizationEnabled?: boolean
  canEnablePersonalization?: boolean
  enablingPersonalization?: boolean
  onEnablePersonalization?: () => void
}

const FILTER_TABS: Array<{ id: HomeTriageFilter; label: string }> = [
  { id: "all", label: "All" },
  { id: "urgent", label: "Urgent" },
  { id: "automations", label: "Automations" },
  { id: "reflections", label: "Reflections" }
]

const severityDotClass = (item: HomeTriageItem): string => {
  if (item.severity === "error") return "bg-danger"
  if (item.severity === "warning" || item.kind === "approval") return "bg-warn"
  if (item.severity === "success") return "bg-success"
  if (item.unread) return "bg-primary"
  return "bg-border"
}

export function ActionCenterPanel({
  items,
  filter,
  onFilterChange,
  counts,
  personaFilterLabel,
  onClearPersonaFilter,
  hasMore,
  remainingCount,
  onLoadMore,
  loading = false,
  degradedMessage,
  onRetryLoad,
  busyIds,
  actionError,
  onClearActionError,
  statusNotice,
  onClearStatusNotice,
  pendingUndo,
  onUndo,
  onMarkRead,
  onMarkAllRead,
  onSnooze,
  onDismiss,
  onRetryAutomation,
  onMarkAutomationReviewed,
  onResolveApproval,
  personalizationEnabled = true,
  canEnablePersonalization = false,
  enablingPersonalization = false,
  onEnablePersonalization
}: ActionCenterPanelProps) {
  const [openSnoozeItemId, setOpenSnoozeItemId] = React.useState<string | null>(null)

  React.useEffect(() => {
    if (!openSnoozeItemId) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpenSnoozeItemId(null)
    }
    document.addEventListener("keydown", onKeyDown)
    return () => document.removeEventListener("keydown", onKeyDown)
  }, [openSnoozeItemId])

  const showReflectionsOptIn =
    filter === "reflections" && !personalizationEnabled && items.length === 0

  return (
    <section
      className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-surface p-4"
      data-testid="home-action-center"
      aria-labelledby="home-action-center-heading"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <h2
            id="home-action-center-heading"
            className="m-0 text-base font-semibold text-text"
          >
            Action Center
          </h2>
          <span
            className="rounded-full border border-border bg-bg px-2 py-0.5 text-xs font-medium tabular-nums text-text-muted"
            data-testid="home-action-center-count"
          >
            {counts.all}
          </span>
          {counts.unread > 0 ? (
            <span className="text-xs text-text-subtle">
              {counts.unread} unread
            </span>
          ) : null}
        </div>
        {counts.unread > 0 ? (
          <button
            type="button"
            onClick={onMarkAllRead}
            data-testid="action-center-mark-all-read"
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg px-2.5 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <CheckCheck className="size-3.5" aria-hidden="true" />
            <span>Mark all read</span>
          </button>
        ) : null}
      </div>

      {/* Filter pills */}
      <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Action Center filters">
        {FILTER_TABS.map((tab) => {
          const isActive = filter === tab.id
          const tabCount = counts[tab.id]
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              data-testid={`action-center-filter-${tab.id}`}
              onClick={() => onFilterChange(tab.id)}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                isActive
                  ? "bg-primaryStrong text-primary-strong-foreground"
                  : "border border-border bg-bg text-text-muted hover:bg-surface2 hover:text-text"
              }`}
            >
              <span>{tab.label}</span>
              <span
                className={`tabular-nums text-[11px] ${
                  isActive ? "text-primary-strong-foreground/85" : "text-text-subtle"
                }`}
              >
                {tabCount}
              </span>
            </button>
          )
        })}

        {personaFilterLabel ? (
          <button
            type="button"
            onClick={onClearPersonaFilter}
            data-testid="action-center-clear-persona-filter"
            className="inline-flex items-center gap-1 rounded-md border border-primary/40 bg-primary/10 px-2 py-1 text-xs font-medium text-text hover:bg-primary/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <span>Companion: {personaFilterLabel}</span>
            <X className="size-3" aria-hidden="true" />
          </button>
        ) : null}
      </div>

      {/* Inline status / undo / error bars */}
      {pendingUndo ? (
        <div
          role="status"
          aria-live="polite"
          data-testid="action-center-undo-bar"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-bg px-3 py-2 text-xs text-text"
        >
          <span>{pendingUndo.message}</span>
          <button
            type="button"
            onClick={onUndo}
            data-testid="action-center-undo-button"
            className="inline-flex items-center gap-1 rounded-md bg-primaryStrong px-2.5 py-1 text-xs font-medium text-primary-strong-foreground hover:opacity-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <Undo2 className="size-3" aria-hidden="true" />
            <span>Undo</span>
          </button>
        </div>
      ) : null}

      {statusNotice ? (
        <div
          role="status"
          aria-live="polite"
          data-testid="action-center-status-notice"
          className="flex items-center justify-between gap-2 rounded-lg border border-border bg-bg px-3 py-2 text-xs text-text-muted"
        >
          <span>{statusNotice}</span>
          {onClearStatusNotice ? (
            <button
              type="button"
              onClick={onClearStatusNotice}
              aria-label="Dismiss notice"
              className="rounded p-0.5 text-text-subtle hover:bg-surface2 hover:text-text"
            >
              <X className="size-3.5" aria-hidden="true" />
            </button>
          ) : null}
        </div>
      ) : null}

      {actionError ? (
        <div
          role="alert"
          data-testid="action-center-error"
          className="flex items-center justify-between gap-2 rounded-lg border border-danger/45 bg-danger/10 px-3 py-2 text-xs text-text"
        >
          <span>{actionError}</span>
          {onClearActionError ? (
            <button
              type="button"
              onClick={onClearActionError}
              aria-label="Dismiss error"
              className="rounded p-0.5 text-text hover:bg-danger/15"
            >
              <X className="size-3.5" aria-hidden="true" />
            </button>
          ) : null}
        </div>
      ) : null}

      {degradedMessage ? (
        <div
          data-testid="action-center-degraded"
          className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warn/35 bg-warn/10 px-3 py-2 text-xs text-text"
        >
          <span className="text-text-muted">{degradedMessage}</span>
          {onRetryLoad ? (
            <button
              type="button"
              onClick={onRetryLoad}
              className="shrink-0 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              Retry
            </button>
          ) : null}
        </div>
      ) : null}

      {/* Triage list */}
      {loading && items.length === 0 ? (
        <div className="space-y-2 motion-safe:animate-pulse" aria-hidden="true">
          <div className="h-16 rounded-lg bg-surface2/80" />
          <div className="h-16 rounded-lg bg-surface2/80" />
        </div>
      ) : showReflectionsOptIn ? (
        <div
          className="rounded-lg border border-border bg-bg p-4"
          data-testid="action-center-reflections-opt-in"
        >
          <p className="m-0 text-sm font-medium text-text">
            Personalization is off
          </p>
          <p className="mb-0 mt-1 text-xs leading-5 text-text-muted">
            Enable Personalization to surface Companion reflections, derived goals, and proactive nudges here. Notifications and automations always work without it.
          </p>
          {canEnablePersonalization && onEnablePersonalization ? (
            <button
              type="button"
              disabled={enablingPersonalization}
              onClick={onEnablePersonalization}
              className="mt-3 rounded-md bg-primaryStrong px-3 py-1.5 text-xs font-medium text-primary-strong-foreground transition-opacity hover:opacity-95 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {enablingPersonalization ? "Enabling..." : "Enable Personalization"}
            </button>
          ) : null}
        </div>
      ) : items.length === 0 ? (
        <div
          className="rounded-lg border border-dashed border-border bg-bg px-4 py-6 text-center"
          data-testid="action-center-empty"
        >
          <p className="m-0 text-sm font-medium text-text">All caught up</p>
          <p className="mb-0 mt-1 text-xs text-text-muted">
            {filter === "all"
              ? "No unread alerts, automation failures, or items waiting for action."
              : `No ${filter} items right now.`}
          </p>
        </div>
      ) : (
        <ul className="m-0 flex list-none flex-col gap-2 p-0" data-testid="action-center-list">
          {items.map((item) => {
            const busy = busyIds.has(item.id)
            const timeInfo = formatRelativeHomeTimestamp(item.timestamp)
            const snoozeOpen = openSnoozeItemId === item.id

            return (
              <li
                key={item.id}
                data-testid={`triage-row-${item.id}`}
                className={`flex flex-col gap-2 rounded-lg border border-border p-3 transition-colors ${
                  item.unread ? "bg-bg" : "bg-surface2/35"
                }`}
              >
                <div className="flex min-w-0 items-start gap-2.5">
                  <span
                    aria-hidden="true"
                    className={`mt-1.5 size-2 shrink-0 rounded-full ${severityDotClass(item)}`}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-2">
                      {item.href ? (
                        <Link
                          to={item.href}
                          className={`min-w-0 break-words text-sm [overflow-wrap:anywhere] line-clamp-2 no-underline hover:underline sm:flex-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                            item.unread
                              ? "font-semibold text-text"
                              : "font-medium text-text-muted"
                          }`}
                        >
                          {item.title}
                        </Link>
                      ) : (
                        <span
                          className={`min-w-0 break-words text-sm [overflow-wrap:anywhere] line-clamp-2 sm:flex-1 ${
                            item.unread
                              ? "font-semibold text-text"
                              : "font-medium text-text-muted"
                          }`}
                        >
                          {item.title}
                        </span>
                      )}
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-text-subtle sm:shrink-0">
                        <span className="rounded border border-border bg-surface px-1.5 py-0.5 font-medium text-text-muted">
                          {item.sourceLabel}
                        </span>
                        {item.statusLabel ? (
                          <span
                            className={`rounded px-1.5 py-0.5 font-medium ${
                              item.severity === "error"
                                ? "border border-danger/40 bg-danger/10 text-text"
                                : item.severity === "warning"
                                  ? "border border-warn/40 bg-warn/15 text-text"
                                  : "bg-surface2 text-text-muted"
                            }`}
                          >
                            {item.statusLabel}
                          </span>
                        ) : null}
                        {timeInfo ? (
                          <time dateTime={timeInfo.dateTime} title={timeInfo.title}>
                            {timeInfo.label}
                          </time>
                        ) : null}
                      </div>
                    </div>

                    {item.summary ? (
                      <p className="mb-0 mt-1 line-clamp-2 break-words text-xs leading-5 text-text-muted [overflow-wrap:anywhere]">
                        {item.summary}
                      </p>
                    ) : null}
                  </div>
                </div>

                {/* Inline triage actions */}
                <div className="flex flex-wrap items-center gap-1.5 pl-4">
                  {item.canApprove ? (
                    <>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onResolveApproval(item, "approve")}
                        className="inline-flex items-center gap-1 rounded-md bg-primaryStrong px-2.5 py-1 text-xs font-medium text-primary-strong-foreground transition-opacity hover:opacity-95 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      >
                        <Check className="size-3" aria-hidden="true" />
                        <span>Approve</span>
                      </button>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onResolveApproval(item, "reject")}
                        className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      >
                        <X className="size-3" aria-hidden="true" />
                        <span>Reject</span>
                      </button>
                    </>
                  ) : null}

                  {item.canRetry ? (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onRetryAutomation(item)}
                      className="inline-flex items-center gap-1 rounded-md bg-primaryStrong px-2.5 py-1 text-xs font-medium text-primary-strong-foreground transition-opacity hover:opacity-95 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <RotateCcw className="size-3" aria-hidden="true" />
                      <span>Retry run</span>
                    </button>
                  ) : null}

                  {item.canMarkReviewed ? (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onMarkAutomationReviewed(item)}
                      className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <Check className="size-3" aria-hidden="true" />
                      <span>Mark reviewed</span>
                    </button>
                  ) : null}

                  {item.canMarkRead && item.unread ? (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onMarkRead(item)}
                      className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <Check className="size-3" aria-hidden="true" />
                      <span>Mark read</span>
                    </button>
                  ) : null}

                  {item.canSnooze ? (
                    <div className="relative">
                      <button
                        type="button"
                        disabled={busy}
                        aria-haspopup="menu"
                        aria-expanded={snoozeOpen}
                        onClick={() =>
                          setOpenSnoozeItemId(snoozeOpen ? null : item.id)
                        }
                        className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-xs font-medium text-text-muted transition-colors hover:bg-surface2 hover:text-text disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      >
                        <Clock className="size-3" aria-hidden="true" />
                        <span>Snooze</span>
                      </button>
                      {snoozeOpen ? (
                        <div
                          role="menu"
                          aria-label="Snooze duration"
                          className="absolute left-0 top-full z-20 mt-1 flex min-w-32 flex-col rounded-lg border border-border bg-surface p-1 shadow-md"
                        >
                          {(
                            [
                              { id: "15m", label: "15 minutes" },
                              { id: "1h", label: "1 hour" },
                              { id: "tomorrow", label: "Tomorrow 9 AM" }
                            ] as const
                          ).map((preset) => (
                            <button
                              key={preset.id}
                              type="button"
                              role="menuitem"
                              onClick={() => {
                                setOpenSnoozeItemId(null)
                                onSnooze(item, preset.id)
                              }}
                              className="rounded-md px-2.5 py-1.5 text-left text-xs text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                            >
                              {preset.label}
                            </button>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  ) : null}

                  {item.canDismiss ? (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onDismiss(item)}
                      className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-text-muted transition-colors hover:bg-surface2 hover:text-text disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <X className="size-3" aria-hidden="true" />
                      <span>Dismiss</span>
                    </button>
                  ) : null}

                  {item.href ? (
                    <Link
                      to={item.href}
                      className="ml-auto inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-text-muted no-underline transition-colors hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <span>Open</span>
                      <ExternalLink className="size-3" aria-hidden="true" />
                    </Link>
                  ) : null}
                </div>
              </li>
            )
          })}
        </ul>
      )}

      {/* Footer: Load more + Archive links */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2.5 text-xs">
        <div>
          {hasMore ? (
            <button
              type="button"
              onClick={onLoadMore}
              data-testid="action-center-load-more"
              className="rounded-md border border-border bg-bg px-2.5 py-1 font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              Load more ({remainingCount} remaining)
            </button>
          ) : null}
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Link
            to="/scheduled-tasks?tab=results"
            className="font-medium text-text-muted no-underline hover:text-text hover:underline"
          >
            Scheduled Tasks →
          </Link>
          <Link
            to="/notifications"
            className="font-medium text-primary no-underline hover:underline"
          >
            Open full Notifications archive &amp; preferences →
          </Link>
        </div>
      </div>
    </section>
  )
}
