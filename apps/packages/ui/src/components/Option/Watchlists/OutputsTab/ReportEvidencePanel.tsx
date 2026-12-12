import React, { useCallback, useMemo } from "react"
import { Empty, Spin, Table, Tag, Tooltip } from "antd"
import type { ColumnsType } from "antd/es/table"
import { useTranslation } from "react-i18next"
import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { Alert } from "@/components/ui"
import { getWatchlistOutputEvidence } from "@/services/watchlists"
import { safeExternalUrl } from "@/utils/safe-external-url"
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

export const ReportEvidencePanel: React.FC<ReportEvidencePanelProps> = ({
  outputId,
  evidenceResponse,
  compact = false
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const { isConstrained } = useWatchlistsViewport()
  const outputMetadataLabels = useMemo(() => createOutputMetadataLabels(t), [t])
  const evidenceQuery = useWatchlistsQuery("output-evidence", outputId, ({ signal }) => getWatchlistOutputEvidence(outputId, signal), {
    enabled: !evidenceResponse
  })
  const response = evidenceResponse ?? evidenceQuery.data
  const loading = evidenceQuery.isFetching
  const error = !evidenceResponse && evidenceQuery.error
    ? evidenceQuery.error.message || "evidence_unavailable"
    : null

  const snapshot = response?.snapshot ?? null
  const readiness = response?.readiness ?? snapshot?.readiness ?? null
  const readinessWarnings = Array.isArray(readiness?.warnings) ? readiness.warnings : []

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
        render: (value) => value || "-"
      },
      {
        title: t("watchlists:reports.evidence.columns.alerts", "Alert evidence"),
        key: "alerts",
        render: (_, item) => (
          <div className="flex flex-wrap gap-1">
            {item.alerts.length > 0 ? (
              item.alerts.map((alert) => (
                <Tooltip key={alert.id} title={alert.matched_text || alert.snippet}>
                  <Tag color={alert.severity === "critical" ? "red" : "gold"}>
                    {alert.severity}
                  </Tag>
                </Tooltip>
              ))
            ) : (
              <span className="text-text-subtle">-</span>
            )}
          </div>
        )
      },
      {
        title: t("watchlists:reports.evidence.columns.state", "Review/queue state"),
        key: "state",
        render: (_, item) => (
          <div className="flex flex-wrap gap-1">
            <Tag color={item.reviewed ? "green" : "gold"}>
              {item.reviewed
                ? t("watchlists:reports.evidence.reviewed", "Reviewed")
                : t("watchlists:reports.evidence.needsReview", "Needs review")}
            </Tag>
            {item.queued_for_briefing && (
              <Tag color="blue">{t("watchlists:reports.evidence.queued", "Queued")}</Tag>
            )}
          </div>
        )
      },
      {
        title: t("watchlists:reports.evidence.columns.link", "Link"),
        key: "link",
        render: (_, item) => {
          const safeUrl = safeExternalUrl(item.url)
          return safeUrl ? (
          <a href={safeUrl} target="_blank" rel="noreferrer">
            {t("watchlists:reports.evidence.openSource", "Open source")}
          </a>
        ) : "-"
        }
      }
    ],
    [describeSource, t]
  )

  const renderAlertEvidence = (item: WatchlistReportEvidenceItem) => (
    <div className="flex flex-wrap gap-1">
      {item.alerts.length > 0 ? (
        item.alerts.map((alert) => (
          <Tooltip key={alert.id} title={alert.matched_text || alert.snippet}>
            <Tag color={alert.severity === "critical" ? "red" : "gold"}>
              {alert.severity}
            </Tag>
          </Tooltip>
        ))
      ) : (
        <span className="text-text-subtle">-</span>
      )}
    </div>
  )

  const renderReviewState = (item: WatchlistReportEvidenceItem) => (
    <div className="flex flex-wrap gap-1">
      <Tag color={item.reviewed ? "green" : "gold"}>
        {item.reviewed
          ? t("watchlists:reports.evidence.reviewed", "Reviewed")
          : t("watchlists:reports.evidence.needsReview", "Needs review")}
      </Tag>
      {item.queued_for_briefing && (
        <Tag color="blue">{t("watchlists:reports.evidence.queued", "Queued")}</Tag>
      )}
    </div>
  )

  const renderConstrainedIncludedEvidence = (items: WatchlistReportEvidenceItem[]) => (
    <div className="space-y-3" data-testid="report-evidence-included-constrained-list">
      {items.map((item) => {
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
              <span className="text-text-muted">{item.published_at || "-"}</span>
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

          {safeUrl ? (
            <div className="mt-3">
              <a href={safeUrl} target="_blank" rel="noreferrer" className="text-sm !text-text underline underline-offset-2 hover:decoration-2 focus-visible:outline">
                {t("watchlists:reports.evidence.openSource", "Open source")}
              </a>
            </div>
          ) : null}
        </article>
        )
      })}
    </div>
  )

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
            <Tag color={getReadinessTagColor(readiness.state)}>
              {getReadinessLabel(readiness.state, outputMetadataLabels)}
            </Tag>
          )}
        </div>
        <div className="text-xs text-text-muted">
          {t(
            "watchlists:reports.evidence.capturedAt",
            "Immutable snapshot captured at {{time}}",
            { time: snapshot.generated_at }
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
          pagination={false}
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
                <Tag>{formatExcludedReason(item.reason)}</Tag>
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
