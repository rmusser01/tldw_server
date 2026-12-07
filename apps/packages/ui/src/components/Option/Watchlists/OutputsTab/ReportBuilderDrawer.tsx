import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { Button, Checkbox, Drawer, Empty, Input, Select, Spin, Tag, message } from "antd"
import { useTranslation } from "react-i18next"
import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import {
  createWatchlistOutput,
  fetchScrapedItems,
  fetchWatchlistJobs,
  fetchWatchlistRuns,
  fetchWatchlistTemplates
} from "@/services/watchlists"
import type {
  ScrapedItem,
  WatchlistContainer,
  WatchlistOutput,
  WatchlistReportPreset,
  WatchlistRun
} from "@/types/watchlists"
import { Alert } from "@/components/ui"
import { Badge } from "@/components/ui/primitives/Badge"
import { READY_STATE_LABEL } from "@/design-system/states"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import { getTemplateDisplay } from "../TemplatesTab/template-display"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"

interface ReportBuilderDrawerProps {
  open: boolean
  selectedWatchlist: WatchlistContainer | null | undefined
  defaultRunId?: number | null
  onClose: () => void
  onCreated: (output: WatchlistOutput) => void
  /** Leave for Updates, where items are queued for a report. */
  onOpenUpdates?: () => void
}

interface PreflightWarning {
  code: string
  label: string
  severity: "warning" | "blocking"
}

const DEFAULT_PAGE_SIZE = 200
const EMPTY_ITEMS: ScrapedItem[] = []

const presetForWatchlist = (
  watchlist: WatchlistContainer | null | undefined
): WatchlistReportPreset => {
  if (watchlist?.domain === "cti_osint") return "cti_osint"
  if (watchlist?.domain === "news") return "news_briefing"
  return "general_research"
}

const buildPreflightWarnings = (
  preset: WatchlistReportPreset,
  selectedItems: ScrapedItem[],
  options: { requireReviewedItems: boolean; allowWeakEvidence: boolean }
): PreflightWarning[] => {
  const warnings: PreflightWarning[] = []
  if (selectedItems.length === 0) {
    return [
      {
        code: "no_included_updates",
        label: "No included updates",
        severity: "blocking"
      }
    ]
  }

  const uniqueSources = new Set(selectedItems.map((item) => item.source_id).filter(Boolean))
  if (uniqueSources.size <= 1) {
    warnings.push({
      code: "single_source",
      label: "Only one source is represented.",
      severity: options.allowWeakEvidence ? "warning" : "blocking"
    })
  }

  if (preset === "cti_osint" && selectedItems.every((item) => !item.alert_summary?.total)) {
    warnings.push({
      code: "no_alert_evidence",
      label: "No alert evidence",
      severity: options.allowWeakEvidence ? "warning" : "blocking"
    })
  }

  if (selectedItems.some((item) => !item.reviewed)) {
    warnings.push({
      code: "unreviewed_updates",
      label: "One or more queued updates are unread.",
      severity: options.requireReviewedItems ? "blocking" : "warning"
    })
  }

  return warnings
}

export const ReportBuilderDrawer: React.FC<ReportBuilderDrawerProps> = ({
  open,
  selectedWatchlist,
  defaultRunId,
  onClose,
  onCreated,
  onOpenUpdates
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const { isConstrained } = useWatchlistsViewport()
  const [preset, setPreset] = useState<WatchlistReportPreset>(() => presetForWatchlist(selectedWatchlist))
  const [runSelection, setRunSelection] = useState<{
    watchlistId: number | undefined
    defaultRunId: number | null | undefined
    runId: number
  } | null>(null)
  const [templateName, setTemplateName] = useState<string | null>(null)
  const [title, setTitle] = useState("")
  const [format, setFormat] = useState<"md" | "html">("md")
  const [includeEvidenceTable, setIncludeEvidenceTable] = useState(true)
  const [includeExcludedItems, setIncludeExcludedItems] = useState(true)
  const [requireReviewedItems, setRequireReviewedItems] = useState(false)
  const [allowWeakEvidence, setAllowWeakEvidence] = useState(true)
  const [deselectedItemIds, setDeselectedItemIds] = useState<Set<number>>(new Set())
  const [generating, setGenerating] = useState(false)

  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)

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

  useEffect(() => {
    if (!open) return
    setPreset(presetForWatchlist(selectedWatchlist))
    setTitle("")
    setFormat("md")
    setIncludeEvidenceTable(true)
    setIncludeExcludedItems(true)
    setRequireReviewedItems(false)
    setAllowWeakEvidence(true)
    setDeselectedItemIds(new Set())
    setTemplateName(null)
  }, [open, selectedWatchlist])

  const watchlistId = selectedWatchlist?.id
  const runsParams = { watchlist_id: watchlistId, page: 1, size: 100 }
  const runsQuery = useWatchlistsQuery("runs", runsParams, ({ signal }) => fetchWatchlistRuns(runsParams, signal), {
    enabled: open
  })
  const { data: templatePage } = useWatchlistsQuery("templates", null, ({ signal }) => fetchWatchlistTemplates(signal), {
    enabled: open
  })
  const jobsParams = { watchlist_id: watchlistId, page: 1, size: 200 }
  const { data: jobsPage } = useWatchlistsQuery("jobs", jobsParams, ({ signal }) => fetchWatchlistJobs(jobsParams, signal), {
    enabled: open
  })
  const runs = runsQuery.data?.items ?? []
  const describeRun = (run: WatchlistRun): string => {
    const monitor = jobsPage?.items.find((job) => job.id === run.job_id)?.name ??
      t("watchlists:overview.failedRuns.jobFallback", "Monitor #{{id}}", { id: run.job_id })
    return t("watchlists:reports.builder.runLabel", "{{monitor}}, {{time}} (run #{{id}})", {
      monitor,
      time: run.started_at ? formatRelativeTime(run.started_at, t) : t("watchlists:reports.builder.notStarted", "not started"),
      id: run.id
    })
  }
  const templates = templatePage?.items ?? []
  const loadingRuns = runsQuery.isLoading
  const choiceMatchesScope = runSelection &&
    runSelection.watchlistId === watchlistId &&
    runSelection.defaultRunId === defaultRunId
  const fallbackRunId = runsQuery.data ? defaultRunId ?? runs[0]?.id ?? null : null
  const selectedRunId = choiceMatchesScope ? runSelection.runId : fallbackRunId

  useEffect(() => {
    if (!open) {
      setRunSelection(null)
    } else if (!choiceMatchesScope && fallbackRunId != null) {
      setRunSelection({ watchlistId, defaultRunId, runId: fallbackRunId })
    }
  }, [choiceMatchesScope, defaultRunId, fallbackRunId, open, watchlistId])

  useEffect(() => {
    setDeselectedItemIds(new Set())
  }, [selectedRunId])

  const itemsParams = {
    watchlist_id: watchlistId,
    run_id: selectedRunId ?? undefined,
    include_alert_summary: true,
    page: 1,
    size: DEFAULT_PAGE_SIZE
  }
  const queuedParams = { ...itemsParams, queued_for_briefing: true }
  const enabled = open && selectedRunId != null
  const queuedItemsQuery = useWatchlistsQuery("items", queuedParams, ({ signal }) => fetchScrapedItems(queuedParams, signal), { enabled })
  const allItemsQuery = useWatchlistsQuery("items", itemsParams, ({ signal }) => fetchScrapedItems(itemsParams, signal), { enabled })
  const loadingQueue = queuedItemsQuery.isLoading || allItemsQuery.isLoading
  const queueFailed = queuedItemsQuery.isError || allItemsQuery.isError
  const queueErrorMessage = queueFailed
    ? sanitizeServerErrorMessage(
        queuedItemsQuery.error || allItemsQuery.error,
        t("watchlists:reports.builder.queueLoadError", "Could not load queued updates for this run.")
      )
    : null
  const queueLoaded = enabled && !loadingQueue && !queueFailed
  const queuedItems = queueLoaded ? (queuedItemsQuery.data?.items ?? EMPTY_ITEMS) : EMPTY_ITEMS
  const allRunItems = queueLoaded ? (allItemsQuery.data?.items ?? EMPTY_ITEMS) : EMPTY_ITEMS

  const includedQueuedItems = useMemo(
    () => queuedItems.filter((item) => !deselectedItemIds.has(item.id)),
    [deselectedItemIds, queuedItems]
  )

  const preflightWarnings = useMemo(
    () =>
      !queueLoaded || loadingQueue
        ? []
        : buildPreflightWarnings(preset, includedQueuedItems, {
            requireReviewedItems,
            allowWeakEvidence
          }),
    [allowWeakEvidence, includedQueuedItems, loadingQueue, preset, queueLoaded, requireReviewedItems]
  )
  const hasBlockingWarning = preflightWarnings.some((warning) => warning.severity === "blocking")
  const hasNonBlockingWarnings = preflightWarnings.some((warning) => warning.severity === "warning")
  const excludedItems = useMemo(
    () => allRunItems.filter((item) => !includedQueuedItems.some((queued) => queued.id === item.id)),
    [allRunItems, includedQueuedItems]
  )
  const sourceCount = useMemo(
    () => new Set(includedQueuedItems.map((item) => item.source_id).filter(Boolean)).size,
    [includedQueuedItems]
  )

  const toggleItemSelection = useCallback((itemId: number, checked: boolean) => {
    setDeselectedItemIds((prev) => {
      const next = new Set(prev)
      if (checked) {
        next.delete(itemId)
      } else {
        next.add(itemId)
      }
      return next
    })
  }, [])

  const handleRetryQueueLoad = useCallback(() => {
    void queuedItemsQuery.refetch()
    void allItemsQuery.refetch()
  }, [allItemsQuery, queuedItemsQuery])

  const handleGenerate = useCallback(async () => {
    if (selectedRunId == null) {
      message.error(t("watchlists:reports.builder.runRequired", "Select a run to generate a report."))
      return
    }
    if (queueFailed || includedQueuedItems.length === 0) return
    setGenerating(true)
    try {
      const created = await createWatchlistOutput({
        run_id: selectedRunId,
        item_ids: includedQueuedItems.map((item) => item.id),
        title: title.trim() || undefined,
        format,
        report_preset: preset,
        include_evidence_table: includeEvidenceTable,
        include_excluded_items: includeExcludedItems,
        allow_weak_evidence: allowWeakEvidence,
        require_reviewed_items: requireReviewedItems,
        template_name: templateName || undefined
      })
      message.success(t("watchlists:reports.builder.created", "Report generated."))
      onCreated(created)
    } catch (err) {
      console.error("Failed to create Watchlist report:", err)
      message.error(t("watchlists:reports.builder.createError", "Failed to generate report."))
    } finally {
      setGenerating(false)
    }
  }, [
    allowWeakEvidence,
    format,
    includeEvidenceTable,
    includeExcludedItems,
    includedQueuedItems,
    onCreated,
    preset,
    queueFailed,
    requireReviewedItems,
    selectedRunId,
    t,
    templateName,
    title
  ])

  const generateLabel = hasNonBlockingWarnings
    ? t("watchlists:reports.builder.proceedWithWarnings", "Proceed with warnings")
    : t("watchlists:reports.builder.generate", "Generate report")

  return (
    <Drawer
      title={t("watchlists:reports.builder.title", "Create report")}
      placement="right"
      open={open}
      onClose={onClose}
      width={isConstrained ? "100%" : 720}
      extra={(
        <Button
          type="primary"
          onClick={handleGenerate}
          loading={generating}
          disabled={selectedRunId == null || hasBlockingWarning || loadingQueue || queueFailed}
        >
          {generateLabel}
        </Button>
      )}
    >
      <div
        className={isConstrained ? "space-y-4" : "grid grid-cols-[minmax(0,1fr)_260px] gap-4"}
        data-testid="report-builder-layout"
        data-layout={isConstrained ? "stacked" : "wide"}
      >
        <div className="space-y-4">
          <div className="grid gap-3">
            <label className="block min-w-0 space-y-1">
              <span className="text-xs font-medium text-text-muted">
                {t("watchlists:reports.builder.preset", "Report preset")}
              </span>
              <Select
                data-testid="report-builder-preset"
                value={preset}
                onChange={(value) => setPreset(value as WatchlistReportPreset)}
                className="w-full"
                options={[
                  { value: "cti_osint", label: t("watchlists:reports.presets.cti", "CTI / OSINT") },
                  { value: "news_briefing", label: t("watchlists:reports.presets.news", "News briefing") },
                  { value: "general_research", label: t("watchlists:reports.presets.general", "General research") }
                ]}
              />
            </label>
            <label className="block min-w-0 space-y-1">
              <span className="text-xs font-medium text-text-muted">
                {t("watchlists:reports.builder.run", "Run")}
              </span>
              <Select
                data-testid="report-builder-run"
                value={selectedRunId ?? undefined}
                onChange={(value) => {
                  setRunSelection({ watchlistId, defaultRunId, runId: value })
                }}
                loading={loadingRuns}
                className="w-full"
                options={runs.map((run) => ({
                  value: run.id,
                  label: describeRun(run)
                }))}
              />
            </label>
          </div>

          <label className="space-y-1 block">
            <span className="text-xs font-medium text-text-muted">
              {t("watchlists:reports.builder.reportTitle", "Report title")}
            </span>
            <Input
              data-testid="report-builder-title"
              value={title}
              onChange={(event) => setTitle(event.target.value)}
              placeholder={t("watchlists:reports.builder.titlePlaceholder", "Optional title")}
            />
          </label>

          <div className="grid gap-3 sm:grid-cols-2">
            <label className="block min-w-0 space-y-1">
              <span className="text-xs font-medium text-text-muted">
                {t("watchlists:reports.builder.format", "Format")}
              </span>
              <Select
                data-testid="report-builder-format"
                className="w-full"
                value={format}
                onChange={(value) => setFormat(value === "html" ? "html" : "md")}
                options={[
                  { value: "md", label: "Markdown" },
                  { value: "html", label: "HTML" }
                ]}
              />
            </label>
            <label className="block min-w-0 space-y-1">
              <span className="text-xs font-medium text-text-muted">
                {t("watchlists:reports.builder.template", "Template")}
              </span>
              <Select
                data-testid="report-builder-template"
                className="w-full"
                placeholder={t("watchlists:reports.builder.templateDefault", "Standard layout")}
                value={templateName ?? undefined}
                onChange={(value) => setTemplateName(typeof value === "string" && value ? value : null)}
                allowClear
                options={templates.map((template) => ({
                  value: template.name,
                  label: getTemplateDisplay(template, t).name
                }))}
              />
            </label>
          </div>

          <div className="flex flex-wrap gap-3">
            <Checkbox
              checked={includeEvidenceTable}
              onChange={(event) => setIncludeEvidenceTable(Boolean(event.target.checked))}
            >
              {t("watchlists:reports.builder.includeEvidence", "Include evidence table")}
            </Checkbox>
            <Checkbox
              checked={includeExcludedItems}
              onChange={(event) => setIncludeExcludedItems(Boolean(event.target.checked))}
            >
              {t("watchlists:reports.builder.includeExcluded", "Include excluded trail")}
            </Checkbox>
            <Checkbox
              checked={requireReviewedItems}
              data-testid="report-builder-require-reviewed"
              onChange={(event) => setRequireReviewedItems(Boolean(event.target.checked))}
            >
              {t("watchlists:reports.builder.requireReviewed", "Require read updates")}
            </Checkbox>
            <Checkbox
              checked={allowWeakEvidence}
              data-testid="report-builder-allow-weak-evidence"
              onChange={(event) => setAllowWeakEvidence(Boolean(event.target.checked))}
            >
              {t("watchlists:reports.builder.allowWeakEvidence", "Allow weak evidence")}
            </Checkbox>
          </div>

          {queueFailed ? (
            <Alert
              variant="error"
              data-testid="report-builder-queue-error"
              title={t("watchlists:reports.builder.queueErrorTitle", "Failed to load queued updates")}
              action={{
                label: t("common:retry", "Retry"),
                onClick: handleRetryQueueLoad
              }}
            >
              {queueErrorMessage}
            </Alert>
          ) : loadingRuns || loadingQueue || (selectedRunId != null && !queueLoaded) ? (
            <div className="py-6 text-center"><Spin /></div>
          ) : queuedItems.length > 0 ? (
            <div className="rounded-lg border border-border bg-surface p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <div className="font-medium text-text">
                  {t("watchlists:reports.builder.includedUpdates", "Included updates")}
                </div>
                <span className="text-xs text-text-muted">
                  {t("watchlists:reports.builder.selectedOfTotal", "{{selected}} of {{total}} selected", {
                    selected: includedQueuedItems.length,
                    total: queuedItems.length
                  })}
                </span>
              </div>
              <div className="max-h-72 overflow-y-auto space-y-2 pr-1">
                {queuedItems.map((item) => {
                  const isIncluded = !deselectedItemIds.has(item.id)
                  return (
                    <div
                      key={item.id}
                      className="flex flex-wrap items-center justify-between gap-2 text-sm"
                      data-testid={`report-builder-queued-item-${item.id}`}
                    >
                      <Checkbox
                        checked={isIncluded}
                        onChange={(event) =>
                          toggleItemSelection(item.id, Boolean(event.target.checked))
                        }
                      >
                        <span>{item.title || `Update #${item.id}`}</span>
                      </Checkbox>
                      <div className="flex flex-wrap gap-1">
                        {item.reviewed ? <Tag color="green">Read</Tag> : <Tag color="gold">Unread</Tag>}
                        {item.alert_summary?.total ? <Tag color="red">Alert evidence</Tag> : null}
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          ) : (
            <Empty
              image={Empty.PRESENTED_IMAGE_SIMPLE}
              description={t("watchlists:reports.builder.emptyQueue", "No queued updates found for this run.")}
            >
              {onOpenUpdates && (
                <Button onClick={onOpenUpdates}>
                  {t("watchlists:reports.builder.openUpdates", "Choose updates to include")}
                </Button>
              )}
            </Empty>
          )}
        </div>

        <aside className="space-y-3">
          <div className="rounded-lg border border-border bg-surface p-3 space-y-2">
            <div className="font-medium text-text">
              {t("watchlists:reports.builder.readiness", "Report readiness")}
            </div>
            {selectedRunId == null && (
              <Alert
                variant="warning"
                title={t("watchlists:reports.builder.runRequired", "Select a run to generate a report.")}
              />
            )}
            <div className="text-sm text-text-muted">
              {queueFailed
                ? t("watchlists:reports.builder.queueUnavailable", "Queued updates unavailable")
                : loadingRuns || loadingQueue || (selectedRunId != null && !queueLoaded)
                  ? t("watchlists:reports.builder.loadingQueue", "Loading queued updates")
                  : t("watchlists:reports.builder.queuedCount", "{{count}} queued updates", { count: includedQueuedItems.length })}
            </div>
            <div className="text-sm text-text-muted">
              {t("watchlists:reports.builder.sourceCount", "{{count}} sources", { count: sourceCount })}
            </div>
            {queueFailed ? null : preflightWarnings.length > 0 ? (
              <div className="space-y-2">
                {preflightWarnings.map((warning) => (
                  <Alert
                    key={warning.code}
                    variant={warning.severity === "blocking" ? "error" : "warning"}
                    title={warning.label}
                  />
                ))}
              </div>
            ) : (
              <Badge variant="success">{t("watchlists:reports.builder.ready", READY_STATE_LABEL)}</Badge>
            )}
          </div>

          <div className="rounded-lg border border-border bg-surface p-3 space-y-2">
            <div className="font-medium text-text">
              {t("watchlists:reports.builder.excludedTrail", "Excluded trail")}
            </div>
            {excludedItems.length > 0 ? (
              <div className="text-sm text-text-muted">
                {t("watchlists:reports.builder.excludedCount", "{{count}} updates not queued", { count: excludedItems.length })}
              </div>
            ) : (
              <div className="text-sm text-text-muted">
                {t("watchlists:reports.builder.noExcluded", "No excluded updates in this run.")}
              </div>
            )}
          </div>
        </aside>
      </div>
    </Drawer>
  )
}
