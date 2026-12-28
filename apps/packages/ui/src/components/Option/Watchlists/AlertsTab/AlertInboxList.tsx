import React from "react"
import { Button, Checkbox, Empty, Pagination } from "antd"
import { CheckCircle2, ExternalLink, XCircle } from "lucide-react"
import type { TFunction } from "i18next"
import { Badge, type BadgeVariant } from "@/components/ui/primitives"
import { safeExternalUrl } from "@/utils/safe-external-url"
import type {
  WatchlistContentAlert,
  WatchlistContentAlertSeverity,
  WatchlistContentAlertStatus
} from "@/types/watchlists"
import { NotificationOutcome } from "./AlertLifecycle"

interface AlertInboxRowProps {
  alert: WatchlistContentAlert
  ruleName?: string
  isSelected: boolean
  isUpdating: boolean
  severityLabel: string
  statusLabel: string
  severityBadgeVariant: BadgeVariant
  formattedCreatedAt: string
  onToggleSelected: (alertId: number, checked: boolean) => void
  onNavigateToSource: (sourceName: string | null | undefined) => void
  onNavigateToItem: (alert: WatchlistContentAlert) => void
  onNavigateToRun: (alert: WatchlistContentAlert) => void
  onNavigateToMonitor: (alert: WatchlistContentAlert) => void
  onUpdateAlertStatus: (
    alert: WatchlistContentAlert,
    status: WatchlistContentAlertStatus
  ) => void
  t: TFunction<["watchlists", "common"]>
}

const AlertInboxRowInner: React.FC<AlertInboxRowProps> = ({
  alert,
  ruleName,
  isSelected,
  isUpdating,
  severityLabel,
  statusLabel,
  severityBadgeVariant,
  formattedCreatedAt,
  onToggleSelected,
  onNavigateToSource,
  onNavigateToItem,
  onNavigateToRun,
  onNavigateToMonitor,
  onUpdateAlertStatus,
  t
}) => {
  const sourceName = alert.evidence?.source_name || `Source ${alert.source_id}`
  const sourceUrl = safeExternalUrl(alert.evidence?.source_url)
  const itemUrl = safeExternalUrl(alert.evidence?.url)
  const nextReadStatus: WatchlistContentAlertStatus =
    alert.status === "read" ? "unread" : "read"

  return (
    <article
      className={`rounded-md border p-3 transition-colors ${
        isSelected ? "border-primary bg-primary/5" : "border-border bg-bg"
      }`}
      data-testid={`watchlists-alert-${alert.id}`}
    >
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div className="flex min-w-0 items-start gap-3">
          <div className="pt-0.5">
            <Checkbox
              checked={isSelected}
              aria-label={t(
                "watchlists:alerts.selectAlertAria",
                "Select alert: {{title}}",
                { title: alert.title || `#${alert.id}` }
              )}
              onChange={(event) => onToggleSelected(alert.id, event.target.checked)}
              data-testid={`watchlists-alert-select-${alert.id}`}
            />
          </div>
          <div className="min-w-0 space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant={severityBadgeVariant} size="sm">
                {severityLabel}
              </Badge>
              <Badge variant={alert.status === "unread" ? "primary" : "secondary"} size="sm">
                {statusLabel}
              </Badge>
              {ruleName && (
                <Badge variant="secondary" size="sm" outline>
                  {ruleName}
                </Badge>
              )}
              <span className="text-xs text-text-muted">
                {formattedCreatedAt}
              </span>
            </div>
            <h4 className="m-0 break-words text-base font-semibold text-text">
              {alert.title || t("watchlists:alerts.untitled", "Untitled alert")}
            </h4>
            <NotificationOutcome value={alert.evidence?.notification} />
            {alert.snippet && (
              <p className="m-0 max-w-4xl break-words text-sm text-text-muted">
                {alert.snippet}
              </p>
            )}
            <div className="flex flex-wrap items-center gap-2 text-sm text-text-muted">
              <button
                type="button"
                onClick={() => onNavigateToSource(alert.evidence?.source_name)}
                className="font-medium text-primary hover:underline"
                data-testid={`watchlists-alert-nav-source-${alert.id}`}
              >
                {sourceName}
              </button>
              {sourceUrl && (
                <a
                  href={sourceUrl}
                  target="_blank"
                  rel="noreferrer"
                  aria-label={t("watchlists:alerts.sourceLink", "Source")}
                  title={t("watchlists:alerts.sourceLink", "Source")}
                  className="inline-flex items-center gap-1 text-xs text-text-muted hover:text-primary"
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              )}
              {itemUrl && (
                <a
                  href={itemUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-xs text-primary hover:underline"
                >
                  {t("watchlists:alerts.itemLink", "Original article")}
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              )}
            </div>
            <div className="flex flex-wrap gap-3 text-xs text-text-muted">
              <button
                type="button"
                onClick={() => onNavigateToItem(alert)}
                className="text-primary hover:underline"
                data-testid={`watchlists-alert-nav-item-${alert.id}`}
              >
                {t("watchlists:alerts.ids.item", "Item #{{id}}", { id: alert.item_id })}
              </button>
              <button
                type="button"
                onClick={() => onNavigateToRun(alert)}
                className="text-primary hover:underline"
                data-testid={`watchlists-alert-nav-run-${alert.id}`}
              >
                {t("watchlists:alerts.ids.run", "Run #{{id}}", { id: alert.run_id })}
              </button>
              <button
                type="button"
                onClick={() => onNavigateToMonitor(alert)}
                className="text-primary hover:underline"
                data-testid={`watchlists-alert-nav-job-${alert.id}`}
              >
                {t("watchlists:alerts.ids.job", "Monitor #{{id}}", { id: alert.job_id })}
              </button>
            </div>
          </div>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2">
          <Button
            icon={
              alert.status === "read" ? (
                <XCircle className="h-4 w-4" />
              ) : (
                <CheckCircle2 className="h-4 w-4" />
              )
            }
            loading={isUpdating}
            onClick={() => onUpdateAlertStatus(alert, nextReadStatus)}
          >
            {alert.status === "read"
              ? t("watchlists:alerts.actions.markUnread", "Mark unread")
              : t("watchlists:alerts.actions.markRead", "Mark read")}
          </Button>
          {alert.status !== "dismissed" && (
            <Button
              loading={isUpdating}
              onClick={() => onUpdateAlertStatus(alert, "dismissed")}
            >
              {t("watchlists:alerts.actions.dismiss", "Dismiss")}
            </Button>
          )}
        </div>
      </div>
    </article>
  )
}

export const AlertInboxRow = React.memo(AlertInboxRowInner)

export interface AlertInboxListProps {
  alerts: WatchlistContentAlert[]
  alertsLoading: boolean
  alertsPage: number
  alertsPageSize: number
  alertsTotal: number
  hasNoRulesAtAll: boolean
  inboxFiltered: boolean
  hasError: boolean
  rulesTotal: number
  selectedAlertIdSet: ReadonlySet<number>
  updatingAlertId: number | null
  ruleNames: ReadonlyMap<number, string>
  severityLabels: Record<WatchlistContentAlertSeverity, string>
  statusLabels: Record<WatchlistContentAlertStatus, string>
  alertSeverityBadgeVariant: (severity: WatchlistContentAlertSeverity) => BadgeVariant
  formatTimestamp: (value: string | null | undefined) => string
  onToggleSelected: (alertId: number, checked: boolean) => void
  onShowAllAlerts: () => void
  onOpenActivityTab: () => void
  onNavigateToSource: (sourceName: string | null | undefined) => void
  onNavigateToItem: (alert: WatchlistContentAlert) => void
  onNavigateToRun: (alert: WatchlistContentAlert) => void
  onNavigateToMonitor: (alert: WatchlistContentAlert) => void
  onUpdateAlertStatus: (
    alert: WatchlistContentAlert,
    status: WatchlistContentAlertStatus
  ) => void
  onPageChange: (page: number) => void
  t: TFunction<["watchlists", "common"]>
}

export const AlertInboxList: React.FC<AlertInboxListProps> = ({
  alerts,
  alertsLoading,
  alertsPage,
  alertsPageSize,
  alertsTotal,
  hasNoRulesAtAll,
  inboxFiltered,
  hasError,
  rulesTotal,
  selectedAlertIdSet,
  updatingAlertId,
  ruleNames,
  severityLabels,
  statusLabels,
  alertSeverityBadgeVariant,
  formatTimestamp,
  onToggleSelected,
  onShowAllAlerts,
  onOpenActivityTab,
  onNavigateToSource,
  onNavigateToItem,
  onNavigateToRun,
  onNavigateToMonitor,
  onUpdateAlertStatus,
  onPageChange,
  t
}) => (
  <>
    <div className="mt-4 grid gap-3">
      {alerts.length === 0 && !alertsLoading ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description={
            hasNoRulesAtAll ? (
              t(
                "watchlists:alerts.emptyInboxNoRules",
                "Alerts appear here when an update matches one of your rules."
              )
            ) : (
              <div className="space-y-2 text-sm text-text">
                <p>
                  {inboxFiltered
                    ? t("watchlists:alerts.emptyInbox", "No content alerts match these filters.")
                    : t("watchlists:alerts.noRecordedAlerts", "No alerts recorded for this Watchlist.")}
                </p>
                {inboxFiltered && !hasError && (
                  <Button size="small" onClick={onShowAllAlerts}>
                    {t("watchlists:alerts.showAllAlerts", "Show all alerts")}
                  </Button>
                )}
                {!hasError && rulesTotal > 0 && (
                  <>
                    <p className="text-text-muted">
                      {t(
                        "watchlists:alerts.inboxZeroCalm",
                        "All clear — rules check new updates automatically as your monitors run."
                      )}
                    </p>
                    <Button size="small" onClick={onOpenActivityTab}>
                      {t("watchlists:alerts.checkActivity", "Review Activity")}
                    </Button>
                  </>
                )}
              </div>
            )
          }
        />
      ) : (
        alerts.map((alert) => (
          <AlertInboxRow
            key={alert.id}
            alert={alert}
            ruleName={ruleNames.get(alert.rule_id)}
            isSelected={selectedAlertIdSet.has(alert.id)}
            isUpdating={updatingAlertId === alert.id}
            severityLabel={severityLabels[alert.severity]}
            statusLabel={statusLabels[alert.status]}
            severityBadgeVariant={alertSeverityBadgeVariant(alert.severity)}
            formattedCreatedAt={formatTimestamp(alert.created_at)}
            onToggleSelected={onToggleSelected}
            onNavigateToSource={onNavigateToSource}
            onNavigateToItem={onNavigateToItem}
            onNavigateToRun={onNavigateToRun}
            onNavigateToMonitor={onNavigateToMonitor}
            onUpdateAlertStatus={onUpdateAlertStatus}
            t={t}
          />
        ))
      )}
    </div>
    {alertsTotal > alertsPageSize && (
      <Pagination
        className="mt-4"
        current={alertsPage}
        pageSize={alertsPageSize}
        total={alertsTotal}
        showSizeChanger={false}
        showTotal={(total) =>
          t("watchlists:alerts.totalItems", "{{total}} alerts", { total, count: total })
        }
        onChange={onPageChange}
      />
    )}
  </>
)
