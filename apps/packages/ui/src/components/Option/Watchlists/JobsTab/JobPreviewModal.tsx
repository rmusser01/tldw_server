import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { Modal, Spin, Table } from "antd"
import type { ColumnsType } from "antd/es/table"
import { ExternalLink } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives/Alert"
import { Badge, type BadgeVariant } from "@/components/ui/primitives/Badge"
import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { previewWatchlistJob } from "@/services/watchlists"
import type { PreviewItem, WatchlistJob } from "@/types/watchlists"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { buildWatchlistsModalChrome, useWatchlistsViewport } from "../shared"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"

interface JobPreviewModalProps {
  job: WatchlistJob | null
  open: boolean
  onClose: () => void
  sourceNamesById?: Record<number, string>
}

type PreviewDecisionFilter = "all" | "ingest" | "filtered"

const PREVIEW_PARAMS = { limit: 50, per_source: 10 }

const getActionBadgeVariant = (action: string | null | undefined): BadgeVariant => {
  if (action === "include") return "success"
  if (action === "exclude") return "danger"
  if (action === "flag") return "warning"
  return "info"
}

export const JobPreviewModal: React.FC<JobPreviewModalProps> = ({
  job,
  open,
  onClose,
  sourceNamesById
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [decisionFilter, setDecisionFilter] = useState<PreviewDecisionFilter>("all")
  const jobId = job?.id
  const { data: preview, isFetching: loading, isError, refetch } = useWatchlistsQuery(
    "job-preview",
    { jobId, ...PREVIEW_PARAMS },
    ({ signal }) => jobId == null ? Promise.resolve(null) : previewWatchlistJob(jobId, PREVIEW_PARAMS, signal),
    { enabled: open && Boolean(jobId) }
  )
  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)
  const { isConstrained } = useWatchlistsViewport()
  const modalChrome = buildWatchlistsModalChrome(isConstrained, 800)

  useEffect(() => {
    setDecisionFilter("all")
  }, [jobId, open])

  const filteredItems = useMemo(() => {
    const allItems = preview?.items || []
    if (decisionFilter === "all") return allItems
    return allItems.filter((item) => item.decision === decisionFilter)
  }, [decisionFilter, preview?.items])

  const previewPillCounts = useMemo(() => {
    const allItems = preview?.items || []
    const ingest = allItems.filter((item) => item.decision === "ingest").length
    const filtered = allItems.length - ingest
    return {
      all: allItems.length,
      ingest,
      filtered
    }
  }, [preview?.items])

  const formatSourceLabel = (sourceId: number): string =>
    sourceNamesById?.[sourceId] || `#${sourceId}`

  const formatPreviewReason = (item: PreviewItem): string => {
    const reasonType = item.matched_filter_type ? String(item.matched_filter_type) : ""
    const reasonId = item.matched_filter_id != null ? `#${item.matched_filter_id}` : ""
    const reasonKey = item.matched_filter_key ?? ""
    return [reasonType, reasonId, reasonKey].filter(Boolean).join(" ")
  }

  useLayoutEffect(() => {
    if (open) {
      if (!wasOpenRef.current) {
        restoreFocusTargetRef.current = getFocusableActiveElement()
      }
      wasOpenRef.current = true
      return
    }

    if (wasOpenRef.current) {
      wasOpenRef.current = false
      restoreFocusToElement(restoreFocusTargetRef.current)
    }
  }, [open])

  const columns: ColumnsType<PreviewItem> = [
    {
      title: t("watchlists:jobs.preview.columns.title", "Title"),
      dataIndex: "title",
      key: "title",
      ellipsis: true,
      render: (title: string | null, record) => {
        const label = title || record.url || "-"
        const safeUrl = safeExternalUrl(record.url)
        if (!safeUrl) return label
        return (
          <a
            href={safeUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-primary hover:underline"
          >
            <span className="truncate">{label}</span>
            <ExternalLink className="h-3 w-3 shrink-0" aria-hidden />
          </a>
        )
      }
    },
    {
      title: t("watchlists:jobs.preview.columns.decision", "Decision"),
      dataIndex: "decision",
      key: "decision",
      width: 120,
      render: (decision: string) => (
        <Badge variant={decision === "ingest" ? "success" : "danger"}>
          {decision}
        </Badge>
      )
    },
    {
      title: t("watchlists:jobs.preview.columns.action", "Action"),
      dataIndex: "matched_action",
      key: "matched_action",
      width: 120,
      render: (action: string | null | undefined) =>
        action ? <Badge variant={getActionBadgeVariant(action)}>{action}</Badge> : "-"
    },
    {
      title: t("watchlists:jobs.preview.columns.reason", "Reason"),
      key: "reason",
      width: 220,
      render: (_, record) => {
        return formatPreviewReason(record) || "-"
      }
    },
    {
      title: t("watchlists:jobs.preview.columns.source", "Source"),
      dataIndex: "source_id",
      key: "source_id",
      width: 160,
      ellipsis: true,
      render: (sourceId: number) => formatSourceLabel(sourceId)
    }
  ]

  const renderPreviewItems = () => {
    const items = filteredItems
    if (isConstrained) {
      return (
        <div className="space-y-2" data-testid="job-preview-constrained-list">
          {items.map((item, index) => {
            const title = item.title || item.url || "-"
            const safeUrl = safeExternalUrl(item.url)
            const reason = formatPreviewReason(item)
            return (
              <div
                key={`${item.source_id}-${item.url ?? index}`}
                className="rounded-md border border-border bg-surface p-3"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="line-clamp-2 text-sm font-medium">
                      {safeUrl ? (
                        <a
                          href={safeUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-primary hover:underline"
                        >
                          <span>{title}</span>
                          <ExternalLink className="h-3 w-3 shrink-0" aria-hidden />
                        </a>
                      ) : (
                        title
                      )}
                    </div>
                    {item.url ? (
                      <div className="mt-1 break-all text-xs text-text-muted">
                        {item.url}
                      </div>
                    ) : null}
                  </div>
                  <Badge variant={item.decision === "ingest" ? "success" : "danger"}>
                    {item.decision}
                  </Badge>
                </div>
                <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-text-muted">
                  <span>
                    {t("watchlists:jobs.preview.columns.source", "Source")}:{" "}
                    {formatSourceLabel(item.source_id)}
                  </span>
                  {item.matched_action ? (
                    <Badge variant={getActionBadgeVariant(item.matched_action)} size="sm">
                      {item.matched_action}
                    </Badge>
                  ) : null}
                  {reason ? <span>{reason}</span> : null}
                </div>
              </div>
            )
          })}
        </div>
      )
    }

    return (
      <Table
        dataSource={items}
        columns={columns}
        rowKey={(item, idx) => `${item.source_id}-${item.url ?? idx ?? ""}`}
        aria-label={t("watchlists:jobs.preview.tableAria", "Monitor preview items table")}
        pagination={false}
        scroll={{ x: "max-content" }}
        size="small"
      />
    )
  }

  return (
    <Modal
      rootClassName="watchlists-portal"
      title={t("watchlists:jobs.preview.title", "Monitor Preview")}
      open={open}
      onCancel={onClose}
      footer={null}
      data-testid="job-preview-modal"
      width={modalChrome.width}
      style={modalChrome.style}
      styles={modalChrome.styles}
    >
      {loading ? (
        <div className="flex items-center justify-center py-12">
          <Spin size="large" />
        </div>
      ) : isError ? (
        <Alert
          variant="error"
          title={t("watchlists:jobs.preview.loadError", "Could not load the monitor preview.")}
          action={{ label: t("common:retry", "Retry"), onClick: () => void refetch() }}
        />
      ) : preview ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="space-y-0.5">
              <div className="text-sm text-text-muted">
                {t(
                  "watchlists:jobs.preview.summary",
                  "{{total}} candidates: {{ingestable}} ingestable, {{filtered}} filtered",
                  {
                    total: preview.total,
                    ingestable: preview.ingestable,
                    filtered: preview.filtered
                  }
                )}
              </div>
              {preview.total > previewPillCounts.all && previewPillCounts.all > 0 && (
                <div
                  className="text-xs text-text-subtle"
                  data-testid="job-preview-sample-cap-note"
                >
                  {t(
                    "watchlists:jobs.preview.showingSample",
                    "Showing {{shown}} of {{total}} candidates in preview.",
                    {
                      shown: previewPillCounts.all,
                      total: preview.total
                    }
                  )}
                </div>
              )}
            </div>
            <div
              className="inline-flex items-center gap-1 rounded-md border border-border bg-surface p-0.5 text-xs"
              role="group"
              aria-label="Filter preview by decision"
              data-testid="job-preview-decision-filter"
            >
              {(
                [
                  { key: "all", label: `All (${previewPillCounts.all})` },
                  { key: "ingest", label: `Ingest (${previewPillCounts.ingest})` },
                  { key: "filtered", label: `Filtered (${previewPillCounts.filtered})` }
                ] as const
              ).map((option) => (
                <button
                  key={option.key}
                  type="button"
                  aria-pressed={decisionFilter === option.key}
                  data-testid={`job-preview-filter-${option.key}`}
                  onClick={() => setDecisionFilter(option.key)}
                  className={
                    decisionFilter === option.key
                      ? "rounded px-2 py-1 font-medium bg-primary text-primary-foreground"
                      : "rounded px-2 py-1 text-text-muted hover:text-text"
                  }
                >
                  {option.label}
                </button>
              ))}
            </div>
          </div>
          {renderPreviewItems()}
        </div>
      ) : (
        <div className="text-center text-sm text-text-muted py-8">
          {t("watchlists:jobs.preview.empty", "No preview data available")}
        </div>
      )}
    </Modal>
  )
}
