import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { Button, Checkbox, Drawer, Empty, Input, Select, Spin } from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useTranslation } from "react-i18next"
import { useAssertCurrentWatchlistsAccount, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import {
  createWatchlistOutput,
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
import { loadReportInputs, reportFailure, ReportInputsChanged, reportsOnly } from "./reportInputs"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import { useWatchlistDraft } from "../shared/useWatchlistDraft"
import { useWatchlistDraftGuard } from "../shared/useWatchlistDraftGuard"
import { getTemplateDisplay } from "../TemplatesTab/template-display"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"

interface ReportBuilderDrawerProps {
  open: boolean
  selectedWatchlist: WatchlistContainer | null | undefined
  checkedItems?: ScrapedItem[]
  fixedItemIds?: number[]
  combinedItems?: ScrapedItem[]
  scopeId?: number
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

const EMPTY_EXCLUSIONS = new Set<number>()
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

  if (selectedItems.some(item => !safeExternalUrl(item.url) || !item.source_id)) {
    warnings.push({
      code: "missing_source_provenance",
      label: "One or more updates are missing source provenance.",
      severity: options.allowWeakEvidence ? "warning" : "blocking"
    })
  }

  if (preset === "news_briefing") {
    const newest = selectedItems.reduce((latest, item) => {
      const published = Date.parse(item.published_at ?? "")
      return Number.isFinite(published) ? Math.max(latest, published) : latest
    }, -Infinity)
    // Match NEWS_STALE_AFTER_DAYS in Watchlists/report_evidence.py.
    if (Number.isFinite(newest) && Date.now() - newest >= 7 * 86400000) {
      warnings.push({
        code: "stale_updates",
        label: "The newest dated update is at least seven days old.",
        severity: options.allowWeakEvidence ? "warning" : "blocking"
      })
    }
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
      label: "One or more included updates have not been reviewed.",
      severity: options.requireReviewedItems ? "blocking" : "warning"
    })
  }

  return warnings
}

export const ReportBuilderDrawer: React.FC<ReportBuilderDrawerProps> = ({
  open,
  selectedWatchlist,
  checkedItems,
  fixedItemIds: directIds,
  combinedItems: directCombined,
  scopeId,
  defaultRunId,
  onClose,
  onCreated,
  onOpenUpdates
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const { isConstrained } = useWatchlistsViewport()
  const [preset, setPreset] = useState<WatchlistReportPreset>(() => presetForWatchlist(selectedWatchlist))
  const [runSelection, setRunSelection] = useState<{
    watchlistId: number | undefined
    defaultRunId: number | null | undefined
    runId: number
  } | null>(null)
  const [templateName, setTemplateName] = useState<string | null>(null)
  const [title, setTitle] = useState("")
  useWatchlistDraftGuard(open && !!title.trim())
  const [format, setFormat] = useState<"md" | "html">("md")
  const [includeEvidenceTable, setIncludeEvidenceTable] = useState(true)
  const [includeExcludedItems, setIncludeExcludedItems] = useState(true)
  const [requireReviewedItems, setRequireReviewedItems] = useState(false)
  const [allowWeakEvidence, setAllowWeakEvidence] = useState(true)
  const [exclusions, setExclusions] = useState<Record<string, Set<number>>>({})
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const [failure, setFailure] = useState<ReturnType<typeof reportFailure> | null>(null)
  const [source, setSource] = useState<"checked" | "queue" | null>(null)
  const needsChoice = !!checkedItems?.length && source === null
  const checked = source === "checked" && checkedItems?.length ? checkedItems : undefined
  const fixedItemIds = useMemo(() => checked?.map(item => item.id) ?? directIds, [checked, directIds])
  const combinedItems = checked?.some(item => item.run_id !== checked[0].run_id) ? checked : directCombined
  const [expanded, setExpanded] = useState(false)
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
  }, [open, selectedWatchlist])

  const watchlistId = scopeId ?? selectedWatchlist?.id
  useEffect(() => {
    if (!open) return
    setSource(null)
    setTitle("")
    setFormat("md")
    setIncludeEvidenceTable(true)
    setIncludeExcludedItems(true)
    setRequireReviewedItems(false)
    setAllowWeakEvidence(true)
    setExclusions({})
    setTemplateName(null)
  }, [open, watchlistId])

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
  const fallbackRunId = defaultRunId ?? runs[0]?.id ?? null
  const queueRunId = choiceMatchesScope ? runSelection.runId : fallbackRunId
  const selectedRunId = checked?.[0]?.run_id ?? queueRunId

  useEffect(() => {
    if (!open) {
      setRunSelection(null)
    } else if (!choiceMatchesScope && fallbackRunId != null) {
      setRunSelection({ watchlistId, defaultRunId, runId: fallbackRunId })
    }
  }, [choiceMatchesScope, defaultRunId, fallbackRunId, open, watchlistId])

  const requiresWatchlist = !!combinedItems && watchlistId == null
  const enabled = open && selectedRunId != null && !requiresWatchlist
  const queue = useWatchlistsQuery("items", { reportRun: queueRunId, watchlistId },
    ({ signal }) => loadReportInputs(queueRunId!, watchlistId, undefined, signal),
    { enabled: open && !!checkedItems?.length && queueRunId != null, gcTime: 0 })
  const selectionInputs = useWatchlistsQuery("items", { reportRun: selectedRunId, watchlistId, fixedItemIds },
    ({ signal }) => loadReportInputs(selectedRunId!, watchlistId, fixedItemIds, signal),
    { enabled: enabled && !combinedItems && (!checkedItems?.length || !!checked), gcTime: 0 })
  const inputs = checkedItems?.length && !checked ? queue : selectionInputs
  const loadingQueue = inputs.isFetching
  const queueLoaded = enabled && (!!combinedItems || inputs.isSuccess) && !loadingQueue
  const queuedItems = queueLoaded ? combinedItems ?? inputs.data.included : EMPTY_ITEMS
  // Keep each reviewed membership isolated, including when both sources use the same run.
  const checkedSource = !!(fixedItemIds || combinedItems)
  const scope = useMemo(() => JSON.stringify([
    watchlistId, selectedRunId, checkedSource ? "checked" : "queue",
    queuedItems.map(item => item.id).sort((a, b) => a - b)
  ]), [watchlistId, selectedRunId, checkedSource, queuedItems])
  const deselectedItemIds = exclusions[scope] ?? EMPTY_EXCLUSIONS
  const includedQueuedItems = useMemo(
    () => queuedItems.filter((item) => !deselectedItemIds.has(item.id)),
    [deselectedItemIds, queuedItems]
  )

  const contributingRuns = [...new Set(includedQueuedItems.map(item => item.run_id))]
  const primaryRunId = combinedItems ? includedQueuedItems[0]?.run_id : selectedRunId
  const excludedCount = (inputs.data?.excluded ?? 0) + queuedItems.length - includedQueuedItems.length
  const queueFailed = !combinedItems && inputs.isError
  const queueErrorMessage = !queueFailed ? null : inputs.error instanceof ReportInputsChanged
    ? t("watchlists:reports.changed", "Report inputs changed or could not be loaded. Review the full selection before generating.")
    : sanitizeServerErrorMessage(inputs.error, t("watchlists:reports.builder.queueLoadError", "Could not load queued updates for this run."))
  const textCount = includedQueuedItems.filter(item => item.content?.trim()).length
  const summaries = includedQueuedItems.filter(item => !item.content?.trim() && item.summary?.trim()).length
  const missingOrigin = includedQueuedItems.filter(item => !safeExternalUrl(item.url)).length
  useEffect(() => {
    setFailure(null)
    setExpanded(false)
  }, [open, selectedRunId, watchlistId, source])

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
  const sourceCount = useMemo(
    () => new Set(includedQueuedItems.map((item) => item.source_id).filter(Boolean)).size,
    [includedQueuedItems]
  )

  const toggleItemSelection = useCallback((itemId: number, checked: boolean) => {
    setExclusions(prev => {
      const next = new Set(prev[scope])
      if (checked) {
        next.delete(itemId)
      } else {
        next.add(itemId)
      }
      return { ...prev, [scope]: next }
    })
  }, [scope])

  const selection = combinedItems?.map(item => item.id) ?? fixedItemIds
  const { controls: reportDraft, discard: discardReportDraft } = useWatchlistDraft({
    open: open && !needsChoice && selectedRunId != null,
    watchlistId,
    editor: "reports",
    recordId: selection ? "checked:" + [...selection].sort((a, b) => a - b).join(",") : "queue:" + selectedRunId,
    busy: generating || !queueLoaded,
    getDraft: () => ({
      title, templateName, format, preset, includeEvidenceTable, includeExcludedItems,
      requireReviewedItems, allowWeakEvidence, deselected: [...deselectedItemIds]
    }),
    restore: saved => {
      if (typeof saved.title !== "string" ||
          (saved.templateName !== null && typeof saved.templateName !== "string") ||
          !["md", "html"].includes(saved.format) ||
          !["auto", "general_research", "cti_osint", "news_briefing"].includes(saved.preset) ||
          typeof saved.includeEvidenceTable !== "boolean" || typeof saved.includeExcludedItems !== "boolean") return false
      if ((saved.requireReviewedItems != null && typeof saved.requireReviewedItems !== "boolean") ||
          (saved.allowWeakEvidence != null && typeof saved.allowWeakEvidence !== "boolean") ||
          (saved.deselected != null && (!Array.isArray(saved.deselected) || !saved.deselected.every(Number.isSafeInteger)))) return false
      setRequireReviewedItems(saved.requireReviewedItems ?? false)
      setAllowWeakEvidence(saved.allowWeakEvidence ?? true)
      setExclusions(prev => ({ ...prev, [scope]: new Set<number>(saved.deselected ?? []) }))
      setTitle(saved.title)
      setTemplateName(saved.templateName)
      setFormat(saved.format)
      setPreset(saved.preset)
      setIncludeEvidenceTable(saved.includeEvidenceTable)
      setIncludeExcludedItems(saved.includeExcludedItems)
      setFailure(null)
    }
  })

  const handleGenerate = useCallback(async () => {
    if (selectedRunId == null) {
      message.error(t("watchlists:reports.builder.runRequired", "Select a run to generate a report."))
      return
    }
    if (generating || needsChoice || !queueLoaded || hasBlockingWarning || primaryRunId == null || !includedQueuedItems.length) return
    setGenerating(true)
    setFailure(null)
    try {
      // Combined selections are frozen page records. The server validates the entire
      // selection in the user's Watchlist before creating an artifact.
      if (!combinedItems) {
        const fresh = await loadReportInputs(selectedRunId, watchlistId, fixedItemIds)
        const reviewed = new Set(queuedItems.map(item => item.id))
        if (fresh.included.length !== reviewed.size || fresh.included.some(item => !reviewed.has(item.id))) {
          throw new ReportInputsChanged()
        }
      }
      assertCurrent()
      const created = await createWatchlistOutput({
        ...reportsOnly,
        selection_watchlist_id: combinedItems && contributingRuns.length > 1 ? watchlistId : undefined,
        run_id: primaryRunId,
        item_ids: includedQueuedItems.map((item) => item.id),
        title: title.trim() || undefined,
        format,
        report_preset: preset,
        include_evidence_table: includeEvidenceTable,
        include_excluded_items: combinedItems ? false : includeExcludedItems,
        allow_weak_evidence: allowWeakEvidence,
        require_reviewed_items: requireReviewedItems,
        template_name: templateName || undefined
      })
      assertCurrent()
      message.success(t("watchlists:reports.builder.created", "Report generated."))
      discardReportDraft()
      onCreated(created)
    } catch (err) {
      setFailure(reportFailure(err))
    } finally {
      setGenerating(false)
    }
  }, [
    allowWeakEvidence,
    assertCurrent,
    discardReportDraft,
    needsChoice,
    combinedItems,
    generating,
    fixedItemIds,
    watchlistId,
    format,
    includeEvidenceTable,
    includeExcludedItems,
    includedQueuedItems,
    onCreated,
    preset,
    queueLoaded,
    hasBlockingWarning,
    primaryRunId,
    contributingRuns.length,
    queuedItems,
    requireReviewedItems,
    selectedRunId,
    t,
    templateName,
    title
  ])

  const selectedLabel = (count: number) => t("watchlists:reports.fixedCount", "{{count}} selected updates", { count })
  const queueLabel = (count: number) => t("watchlists:reports.builder.queuedCount", "{{count}} queued updates", { count })
  const generateLabel = hasNonBlockingWarnings
    ? t("watchlists:reports.builder.proceedWithWarnings", "Proceed with warnings")
    : t("watchlists:reports.builder.generate", "Generate report")

  return (
    <Drawer
      rootClassName="watchlists-portal"
      title={t("watchlists:reports.builder.title", "Create report")}
      placement="right"
      open={open}
      onClose={generating ? undefined : onClose}
      closable={!generating}
      size={isConstrained ? "100%" : 720}
      extra={(
        <div className="flex max-w-[52vw] flex-col items-end gap-1 whitespace-normal text-end">
          {queueLoaded && !needsChoice && <span role="status" data-testid="report-submit-scope" className="text-sm font-medium text-text">
            {fixedItemIds || deselectedItemIds.size ? selectedLabel(includedQueuedItems.length) : queueLabel(queuedItems.length)}
          </span>}
          <Button
            type="primary"
            className="h-auto max-w-full whitespace-normal"
            onClick={handleGenerate}
            loading={generating}
            disabled={needsChoice || !queueLoaded || hasBlockingWarning || failure === "inputs"}
          >
            {generateLabel}
          </Button>
        </div>
      )}
    >
      <div
        className={"text-text " + (isConstrained ? "space-y-4" : "grid grid-cols-[minmax(0,1fr)_260px] gap-4")}
        data-testid="report-builder-layout"
        data-layout={isConstrained ? "stacked" : "wide"}
      >
        <div className="space-y-4">
          {!!checkedItems?.length && (
            <fieldset disabled={generating} className="space-y-1 rounded-lg border border-border p-3">
              <legend className="px-1 font-medium">{t("watchlists:reports.sourceChoice", "Which updates should this report include?")}</legend>
              <label className="flex min-h-11 cursor-pointer items-center gap-2">
                <input type="radio" name="report-source" checked={source === "checked"} onChange={() => setSource("checked")} />
                {selectedLabel(checkedItems.length)}
              </label>
              <label className="flex min-h-11 cursor-pointer items-center gap-2">
                <input type="radio" name="report-source" checked={source === "queue"} onChange={() => setSource("queue")} />
                {queue.data ? queueLabel(queue.data.included.length) : t("watchlists:items.reportQueue", "Report queue")}
              </label>
            </fieldset>
          )}
          {reportDraft && <div>
            {reportDraft}
            <p className="text-xs text-text-muted">{t("watchlists:draft.reportFields", "Saves title and report settings. Reopen this run or check the same articles to resume. Review the current inputs before generating.")}</p>
          </div>}
          <p role="status">{t("watchlists:reports.only", "Save to Reports only. Email, Chatbook and audio are off.")}</p>
          {failure === "template" && <p role="alert">{t("watchlists:reports.templateMissing", "Template unavailable. Choose another template or restore the selected version.")}</p>}
          {failure === "unknown" && <p role="alert">{t("watchlists:reports.uncertain", "Generation could not be confirmed. Check Reports before retrying.")}</p>}
          {failure === "inputs" && !queueFailed && (
            <div role="alert">
              {t("watchlists:reports.changed", "Report inputs changed or could not be loaded. Review the full selection before generating.")}
              {combinedItems ? (
                <Button onClick={onOpenUpdates ?? onClose}>{t("watchlists:reports.reviewSelection", "Review selection in Updates")}</Button>
              ) : <Button onClick={() => { setFailure(null); void inputs.refetch() }}>
                {t("watchlists:reports.refreshInputs", "Reload updates")}
              </Button>}
            </div>
          )}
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
            {combinedItems ? (
              <p role="status" className="text-sm">
                {requiresWatchlist
                  ? t("watchlists:items.batch.chooseScope", "Choose a Watchlist before combining updates across runs.")
                  : contributingRuns.length <= 1
                    ? primaryRunId != null && t("watchlists:reports.itemRun", "Run #{{id}}", { id: primaryRunId })
                    : t("watchlists:reports.combined", "{{count}} runs ({{runs}}). Saved under run #{{primary}}. Only checked articles are included.", {
                  count: contributingRuns.length,
                  runs: contributingRuns.map(id => `#${id}`).join(", "),
                  primary: primaryRunId
                })}
              </p>
            ) : (
              <label className="block min-w-0 space-y-1">
                <span className="text-xs font-medium text-text-muted">
                  {t("watchlists:reports.builder.run", "Run")}
                </span>
                <Select
                  disabled={!!fixedItemIds || generating}
                  data-testid="report-builder-run"
                  showSearch
                  optionFilterProp="label"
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
                {typeof runsQuery.data?.total === "number" &&
                  runsQuery.data.total > runs.length && (
                    <span
                      className="block text-xs text-text-muted"
                      data-testid="report-builder-runs-truncation"
                    >
                      {t(
                        "watchlists:reports.builder.showingRunsOfTotal",
                        "Showing {{shown}} of {{total}} recent runs.",
                        { shown: runs.length, total: runsQuery.data.total }
                      )}
                    </span>
                  )}
              </label>
            )}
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
                showSearch
                optionFilterProp="label"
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
            {!combinedItems && <Checkbox
              checked={includeExcludedItems}
              onChange={(event) => setIncludeExcludedItems(Boolean(event.target.checked))}
            >
              {t("watchlists:reports.builder.includeExcluded", "Include excluded trail")}
            </Checkbox>}
            <Checkbox
              checked={requireReviewedItems}
              data-testid="report-builder-require-reviewed"
              onChange={(event) => setRequireReviewedItems(Boolean(event.target.checked))}
            >
              {t("watchlists:reports.builder.requireReviewed", "Require reviewed updates")}
            </Checkbox>
            <Checkbox
              checked={allowWeakEvidence}
              data-testid="report-builder-allow-weak-evidence"
              onChange={(event) => setAllowWeakEvidence(Boolean(event.target.checked))}
            >
              {t("watchlists:reports.builder.allowWeakEvidence", "Allow weak evidence")}
            </Checkbox>
          </div>

          {needsChoice || requiresWatchlist ? null : queueFailed ? (
            <Alert
              variant="error"
              data-testid="report-builder-queue-error"
              title={t("watchlists:reports.builder.queueErrorTitle", "Failed to load queued updates")}
              action={{
                label: t("common:retry", "Retry"),
                onClick: () => { void inputs.refetch() }
              }}
            >
              {queueErrorMessage}
            </Alert>
          ) : loadingRuns || loadingQueue ? (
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
              <p role="status">{t("watchlists:reports.sample", "Showing {{shown}} of {{total}}", {
                shown: expanded ? queuedItems.length : Math.min(8, queuedItems.length), total: queuedItems.length
              })}</p>
              {queuedItems.length > 8 && (
                <Button aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
                  {expanded ? t("watchlists:reports.less", "Show first eight") : t("watchlists:reports.all", "Show all updates")}
                </Button>
              )}
              <ul className="max-h-72 overflow-y-auto space-y-2 pr-1">
                {(expanded ? queuedItems : queuedItems.slice(0, 8)).map(item => {
                  const url = safeExternalUrl(item.url)
                  const label = item.title || `Update #${item.id}`
                  return (
                    <li key={item.id} data-testid={`report-builder-queued-item-${item.id}`} className="flex flex-wrap items-center justify-between gap-2 text-sm">
                      <Checkbox
                        data-testid={`report-builder-checkbox-${item.id}`}
                        aria-label={label}
                        disabled={generating}
                        checked={!deselectedItemIds.has(item.id)}
                        onChange={event => toggleItemSelection(item.id, event.target.checked)}
                      />
                      {url ? <a className="!text-text underline underline-offset-2 hover:decoration-2 focus-visible:outline" href={url} target="_blank" rel="noreferrer">{label}</a> : label}
                      <div className="flex flex-wrap gap-1">
                        {combinedItems && <Badge variant="secondary" size="sm">{t("watchlists:reports.itemRun", "Run #{{id}}", { id: item.run_id })}</Badge>}
                        {item.reviewed ? <Badge variant="success" size="sm">{t("watchlists:reader.reviewedState", "Reviewed")}</Badge> : <Badge variant="warning" size="sm">{t("watchlists:reader.needsReview", "Needs review")}</Badge>}
                        {item.alert_summary?.total ? <Badge variant="danger" size="sm">Alert evidence</Badge> : null}
                      </div>
                    </li>
                  )
                })}
              </ul>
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
            {queueLoaded && !needsChoice && (
              <>
                <div className="text-sm text-text-muted">
                  {t("watchlists:reports.builder.sourceCount", "{{count}} sources", { count: sourceCount })}
                </div>
                <p className="text-sm">{t("watchlists:reports.coverage", "Article text available {{text}} · Summary only {{summaries}} · No text {{missing}} · Missing URL {{origin}}", {
                  text: textCount, summaries, missing: includedQueuedItems.length - textCount - summaries, origin: missingOrigin
                })}</p>
                <p className="text-xs">{t("watchlists:reports.unverified", "Check the evidence snapshot after generation. Claims have not been verified.")}</p>
                {preflightWarnings.length > 0 ? (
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
                  <Badge variant="success">{t("watchlists:reports.basicChecks", "Basic checks passed")}</Badge>
                )}
              </>
            )}
          </div>

          {queueLoaded && !needsChoice && !combinedItems && (
            <div className="rounded-lg border border-border bg-surface p-3 space-y-2">
              <div className="font-medium text-text">
                {t("watchlists:reports.builder.excludedTrail", "Excluded trail")}
              </div>
              {excludedCount > 0 ? (
                <div className="text-sm text-text-muted">
                  {fixedItemIds || deselectedItemIds.size
                    ? t("watchlists:reports.otherUpdates", "{{count}} outside selection", { count: excludedCount })
                    : t("watchlists:reports.builder.excludedCount", "{{count}} updates not queued", { count: excludedCount })}
                </div>
              ) : (
                <div className="text-sm text-text-muted">
                  {t("watchlists:reports.builder.noExcluded", "No excluded updates in this run.")}
                </div>
              )}
            </div>
          )}
        </aside>
      </div>
    </Drawer>
  )
}
