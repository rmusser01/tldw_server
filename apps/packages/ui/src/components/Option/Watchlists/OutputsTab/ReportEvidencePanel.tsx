import React, { useCallback, useMemo, useState } from "react"
import { Button, Empty, Spin, Table } from "antd"
import type { ColumnsType } from "antd/es/table"
import { useTranslation } from "react-i18next"
import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { FrozenSelection } from "../ItemsTab/AcademicPaperCard"
import { Alert, Badge } from "@/components/ui/primitives"
import { tagColorToBadgeVariant } from "../shared/StatusTag"
import { getWatchlistOutputEvidence } from "@/services/watchlists"
import { useWatchlistsStore } from "@/store/watchlists"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import type {
  WatchlistOutputEvidenceResponse,
  WatchlistReportEvidenceItem,
  WatchlistReportExcludedItem
} from "@/types/watchlists"
import {
  createOutputMetadataLabels,
  getReadinessLabel,
  getReadinessTagColor
} from "./outputMetadata"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"

interface ReportEvidencePanelProps {
  outputId: number
  evidenceResponse?: WatchlistOutputEvidenceResponse | null
  compact?: boolean
  onOpenInUpdates?: () => void
}

const formatExcludedReason = (reason: string): string => {
  if (reason === "not_queued_for_report") return "Not queued for report"
  if (reason === "filtered_or_error") return "Filtered or errored"
  if (reason === "excluded_from_report") return "Excluded from report"
  return reason
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ")
}

const formatEvidenceTimestamp = (value: string | null | undefined): string => {
  if (!value) return "-"
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return value
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short"
  }).format(parsed)
}

export const ReportEvidencePanel: React.FC<ReportEvidencePanelProps> = ({
  outputId,
  evidenceResponse,
  compact = false,
  onOpenInUpdates
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const { isConstrained } = useWatchlistsViewport()
  const [constrainedPage, setConstrainedPage] = useState(1)
  const constrainedPageSize = 10
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setItemsSearchQuery = useWatchlistsStore((s) => s.setItemsSearchQuery)
  const setItemsSelectedSourceId = useWatchlistsStore((s) => s.setItemsSelectedSourceId)
  const jumpToWatchlistItem = useWatchlistsStore((s) => s.jumpToWatchlistItem)
  const outputMetadataLabels = useMemo(() => createOutputMetadataLabels(t), [t])
  const evidenceQuery = useWatchlistsQuery("output-evidence", outputId, ({ signal }) => getWatchlistOutputEvidence(outputId, signal), {
    enabled: !evidenceResponse
  })
  const response = evidenceResponse ?? evidenceQuery.data
  const loading = evidenceQuery.isFetching
  const error = !evidenceResponse && evidenceQuery.error
    ? sanitizeServerErrorMessage(
        evidenceQuery.error,
        t("watchlists:reports.evidence.errorFallback", "Evidence snapshot could not be loaded.")
      )
    : null

  const snapshot = response?.snapshot ?? null
  const readiness = response?.readiness ?? snapshot?.readiness ?? null
  const readinessWarnings = Array.isArray(readiness?.warnings) ? readiness.warnings : []

  const handleOpenInUpdates = useCallback(
    (item: WatchlistReportEvidenceItem) => {
      if (typeof jumpToWatchlistItem === "function") {
        jumpToWatchlistItem({
          itemId: item.id ?? null,
          sourceId: item.source_id ?? null,
          searchQuery: item.title || ""
        })
      } else {
        if (item.source_id != null) {
          setItemsSelectedSourceId(item.source_id)
        }
        if (item.title) {
          setItemsSearchQuery(item.title)
        }
        setActiveTab("items")
      }
      onOpenInUpdates?.()
    },
    [jumpToWatchlistItem, onOpenInUpdates, setActiveTab, setItemsSearchQuery, setItemsSelectedSourceId]
  )

  const renderAlertEvidence = useCallback(
    (item: WatchlistReportEvidenceItem) => (
      <div className="space-y-1">
        {item.alerts.length > 0 ? (
          item.alerts.map((alert) => {
            const snippet = alert.matched_text || alert.snippet
            return (
              <div key={alert.id} className="flex flex-wrap items-center gap-1.5">
                <Badge variant={alert.severity === "critical" ? "danger" : "warning"} size="sm">
                  {alert.severity}
                </Badge>
                {snippet ? (
                  <span className="text-xs text-text-muted break-words">{snippet}</span>
                ) : null}
              </div>
            )
          })
        ) : (
          <span className="text-text-subtle">-</span>
        )}
      </div>
    ),
    []
  )

  const renderReviewState = useCallback(
    (item: WatchlistReportEvidenceItem) => (
      <div className="flex flex-wrap gap-1">
        <Badge variant={item.reviewed ? "success" : "warning"} size="sm">
          {item.reviewed
            ? t("watchlists:reports.evidence.reviewed", "Reviewed")
            : t("watchlists:reports.evidence.needsReview", "Needs review")}
        </Badge>
        {item.queued_for_briefing && (
          <Badge variant="info" size="sm">{t("watchlists:reports.evidence.queued", "Queued")}</Badge>
        )}
      </div>
    ),
    [t]
  )
  const describeSource = useCallback((item: WatchlistReportEvidenceItem) => {
    const source = item.source_name || `Source #${item.source_id ?? "-"}`
    return item.run_id && item.job_id
      ? t("watchlists:reports.evidence.origin", "{{source}} · Run #{{run}} · Monitor #{{job}}", {
          source, run: item.run_id, job: item.job_id
        })
      : source
  }, [t])

  const includedColumns: ColumnsType<WatchlistReportEvidenceItem> = useMemo(
    () => [
      {
        title: t("watchlists:reports.evidence.columns.update", "Update"),
        key: "title",
        render: (_, item) => (
          <div className="space-y-1">
            <div className="font-medium text-text">{item.title || `Update #${item.id}`}</div>
            {item.summary && (
              <div className="text-xs text-text-muted line-clamp-2">{item.summary}</div>
            )}
          </div>
        )
      },
      {
        title: t("watchlists:reports.evidence.columns.source", "Source"),
        key: "source",
        render: (_, item) => describeSource(item)
      },
      {
        title: t("watchlists:reports.evidence.columns.published", "Published"),
        dataIndex: "published_at",
        key: "published_at",
        render: (value: string | null | undefined) => formatEvidenceTimestamp(value)
      },
      {
        title: t("watchlists:reports.evidence.columns.alerts", "Alert evidence"),
        key: "alerts",
        render: (_, item) => renderAlertEvidence(item)
      },
      {
        title: t("watchlists:reports.evidence.columns.state", "Review/queue state"),
        key: "state",
        render: (_, item) => renderReviewState(item)
      },
      {
        title: t("watchlists:reports.evidence.columns.link", "Link"),
        key: "link",
        render: (_, item) => {
          const safeUrl = safeExternalUrl(item.url)
          return (
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="link"
                size="small"
                className="px-0"
                data-testid={`report-evidence-open-updates-${item.id}`}
                onClick={() => handleOpenInUpdates(item)}
              >
                {t("watchlists:reports.evidence.openInUpdates", "Open in Updates")}
              </Button>
              {safeUrl ? (
                <a href={safeUrl} target="_blank" rel="noreferrer">
                  {t("watchlists:reports.evidence.openSource", "Open source")}
                </a>
              ) : null}
            </div>
          )
        }
      }
    ],
    [describeSource, handleOpenInUpdates, renderAlertEvidence, renderReviewState, t]
  )

  const renderConstrainedIncludedEvidence = (items: WatchlistReportEvidenceItem[]) => {
    const totalPages = Math.max(1, Math.ceil(items.length / constrainedPageSize))
    const safePage = Math.min(constrainedPage, totalPages)
    const pagedItems = items.slice((safePage - 1) * constrainedPageSize, safePage * constrainedPageSize)
    return (
    <div className="space-y-3" data-testid="report-evidence-included-constrained-list">
      {pagedItems.map((item) => {
        const safeUrl = safeExternalUrl(item.url)
        return (
          <article
            key={item.id}
            className="rounded-lg border border-border bg-surface p-3"
            data-testid={`report-evidence-included-card-${item.id}`}
          >
            <div className="space-y-1">
              <div className="font-medium text-text">{item.title || `Update #${item.id}`}</div>
              {item.summary && (
                <div className="text-xs text-text-muted line-clamp-2">{item.summary}</div>
              )}
            </div>

            <div className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:reports.evidence.columns.source", "Source")}
                </div>
                <span className="text-text-muted">
                  {describeSource(item)}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:reports.evidence.columns.published", "Published")}
                </div>
                <span className="text-text-muted">{formatEvidenceTimestamp(item.published_at)}</span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:reports.evidence.columns.alerts", "Alert evidence")}
                </div>
                {renderAlertEvidence(item)}
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:reports.evidence.columns.state", "Review/queue state")}
                </div>
                {renderReviewState(item)}
              </div>
            </div>

            <div className="mt-3 flex flex-wrap items-center gap-3">
              <Button
                type="link"
                size="small"
                className="min-h-11 px-0"
                data-testid={`report-evidence-open-updates-${item.id}`}
                onClick={() => handleOpenInUpdates(item)}
              >
                {t("watchlists:reports.evidence.openInUpdates", "Open in Updates")}
              </Button>
              {safeUrl ? (
                <a href={safeUrl} target="_blank" rel="noreferrer" className="text-sm !text-text underline underline-offset-2 hover:decoration-2 focus-visible:outline">
                  {t("watchlists:reports.evidence.openSource", "Open source")}
                </a>
              ) : null}
            </div>
          </article>
        )
      })}
      {totalPages > 1 && (
        <div className="flex items-center justify-between gap-2 pt-1 text-xs text-text-muted">
          <Button
            size="small"
            disabled={safePage <= 1}
            onClick={() => setConstrainedPage(Math.max(1, safePage - 1))}
          >
            {t("common:previous", "Previous")}
          </Button>
          <span className="tabular-nums">
            {t("watchlists:outputs.pageIndicator", "Page {{page}} of {{total}}", {
              page: safePage,
              total: totalPages
            })}
          </span>
          <Button
            size="small"
            disabled={safePage >= totalPages}
            onClick={() => setConstrainedPage(Math.min(totalPages, safePage + 1))}
          >
            {t("common:next", "Next")}
          </Button>
        </div>
      )}
    </div>
    )
  }

  if (loading && !response) {
    return (
      <div className="flex items-center justify-center py-6">
        <Spin />
      </div>
    )
  }

  if (error) {
    return (
      <Alert
        variant="error"
        title={t("watchlists:reports.evidence.errorTitle", "Evidence snapshot unavailable")}
        action={{
          label: t("common:retry", "Retry"),
          onClick: () => void evidenceQuery.refetch()
        }}
      >
        {error}
      </Alert>
    )
  }

  if (!response) {
    return (
      <Empty
        image={Empty.PRESENTED_IMAGE_SIMPLE}
        description={t("watchlists:reports.evidence.empty", "No report evidence available")}
      />
    )
  }

  if (!response.immutable_snapshot || !snapshot) {
    const warning = readinessWarnings[0]
    return (
      <Alert
        variant="info"
        title={t("watchlists:reports.evidence.legacyTitle", "No saved evidence")}
      >
        {warning?.message ||
          t(
            "watchlists:reports.evidence.legacyDescription",
            "This older report was created before evidence snapshots were available."
          )}
      </Alert>
    )
  }

  if (snapshot.academic_briefing) {
    return <FrozenSelection briefing={snapshot.academic_briefing} />
  }
  const uniqueSourceCount = Number(snapshot.source_summary?.unique_source_count ?? 0)
  const missingSourceCount = Number(snapshot.source_summary?.missing_source_count ?? 0)

  return (
    <div
      className={compact ? "space-y-3 text-sm" : "space-y-4"}
      data-testid="report-evidence-panel"
    >
      <div className="rounded-lg border border-border bg-surface p-3 space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-text">
            {t("watchlists:reports.evidence.title", "Evidence snapshot")}
          </span>
          {readiness && (
            <Badge variant={tagColorToBadgeVariant(getReadinessTagColor(readiness.state))} size="sm">
              {getReadinessLabel(readiness.state, outputMetadataLabels)}
            </Badge>
          )}
        </div>
        <div className="text-xs text-text-muted">
          {t(
            "watchlists:reports.evidence.capturedAt",
            "Immutable snapshot captured at {{time}}",
            { time: formatEvidenceTimestamp(snapshot.generated_at) }
          )}
        </div>
        <div className="flex flex-wrap gap-2 text-xs text-text-muted">
          <span>
            {t("watchlists:reports.evidence.uniqueSources", "Unique sources: {{count}}", {
              count: uniqueSourceCount
            })}
          </span>
          <span>
            {t("watchlists:reports.evidence.alertCount", "Alerts: {{count}}", {
              count: snapshot.alert_count
            })}
          </span>
          {missingSourceCount > 0 && (
            <span>
              {t("watchlists:reports.evidence.missingSources", "Missing provenance: {{count}}", {
                count: missingSourceCount
              })}
            </span>
          )}
        </div>
      </div>

      {readinessWarnings.length ? (
        <div className="space-y-2">
          {readinessWarnings.map((warning) => (
            <Alert
              key={`${warning.code}-${warning.message}`}
              variant={warning.severity === "blocking" ? "error" : "warning"}
              title={warning.message}
            />
          ))}
        </div>
      ) : null}

      {isConstrained ? (
        renderConstrainedIncludedEvidence(snapshot.included_items)
      ) : (
        <Table
          dataSource={snapshot.included_items}
          columns={includedColumns}
          rowKey="id"
          aria-label={t("watchlists:reports.evidence.tableAria", "Evidence table")}
          size="small"
          pagination={{ pageSize: 10, hideOnSinglePage: true, showSizeChanger: false }}
          scroll={{ x: "max-content" }}
        />
      )}

      <div className="rounded-lg border border-border bg-surface p-3 space-y-2">
        <div className="font-medium text-text">
          {t("watchlists:reports.evidence.excludedTrail", "Excluded trail")}
        </div>
        {snapshot.excluded_items.length > 0 ? (
          <div className="space-y-2">
            {snapshot.excluded_items.map((item: WatchlistReportExcludedItem) => (
              <div
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-2 text-sm"
              >
                <span>{item.title || `Update #${item.id}`}</span>
                <Badge variant="secondary" size="sm">{formatExcludedReason(item.reason)}</Badge>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-sm text-text-muted">
            {t("watchlists:reports.evidence.noExcluded", "No excluded updates captured.")}
          </div>
        )}
      </div>
    </div>
  )
}
