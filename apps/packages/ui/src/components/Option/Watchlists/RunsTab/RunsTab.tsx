import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Dropdown,
  Pagination,
  Popconfirm,
  Progress,
  Select,
  Space,
  Table,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import type { ColumnsType } from "antd/es/table"
import { Alert } from "@/components/ui/primitives"
import { ChevronDown, Eye, FileText, RefreshCw } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useInvalidateWatchlists, useWatchlistsAccountGeneration, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useWatchlistsStore } from "@/store/watchlists"
import {
  fetchJobRuns,
  cancelWatchlistRun,
  exportRunsCsv,
  fetchWatchlistJobs,
  fetchWatchlistRuns
} from "@/services/watchlists"
import type { PaginatedResponse, WatchlistRun } from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { StatusTag } from "../shared"
import {
  isWatchlistRunSuccessful,
  normalizeWatchlistRunStatus,
  toBackendRunStatus
} from "../shared/runStatus"
import { RunDetailDrawer } from "./RunDetailDrawer"
import { Download, Square } from "lucide-react"
import { mapWatchlistsError } from "../shared/watchlists-error"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import {
  getRunFailureHint,
  resolveStalledRunNotification
} from "./run-notifications"
import { matchesRunStatusFilter } from "./runs-filter-fetch"
import { hasActiveWatchlistRuns } from "./polling-utils"
import { usePatchRunLists } from "./usePatchRunLists"

const POLL_INTERVAL_MS = 5000
const DEFAULT_RUNS_CSV_SERVER_THRESHOLD = 2000
const RUNS_API_PAGE_SIZE = 200
const RUNS_CSV_SERVER_PAGE_SIZE = 1000
const RUNS_ADVANCED_FILTERS_STORAGE_KEY = "watchlists:runs:advanced-filters:v1"
const RUN_STALLED_THRESHOLD_MS = 45 * 60_000
const EMPTY_RUNS: WatchlistRun[] = []
type RunsPage = PaginatedResponse<WatchlistRun> & { activeOutsidePage?: boolean }
type RunsCsvTalliesMode = "none" | "per_run" | "aggregate"

const toStatusDefaultLabel = (status: string): string =>
  status
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\b\w/g, (char) => char.toUpperCase())

const resolveRunsCsvServerThreshold = (): number => {
  const raw = process.env.NEXT_PUBLIC_RUNS_CSV_SERVER_THRESHOLD
  if (!raw || !raw.trim()) return DEFAULT_RUNS_CSV_SERVER_THRESHOLD
  const parsed = Number(raw)
  if (!Number.isFinite(parsed) || parsed < 0) return DEFAULT_RUNS_CSV_SERVER_THRESHOLD
  return Math.floor(parsed)
}

const escapeCsvCell = (value: unknown): string => {
  const text = value == null ? "" : String(value)
  if (/[",\n]/.test(text)) {
    return `"${text.replace(/"/g, "\"\"")}"`
  }
  return text
}

const downloadCsv = (content: string, filename: string): void => {
  const blob = new Blob([content], { type: "text/csv;charset=utf-8" })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement("a")
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  document.body.removeChild(anchor)
  URL.revokeObjectURL(url)
}

const toBackendRunStatusParam = (status: string | undefined): string | undefined => {
  if (!status) return undefined
  return status
    .split(",")
    .map((part) => toBackendRunStatus(part.trim()) || part.trim())
    .filter(Boolean)
    .join(",")
}

const hasExplicitBriefingOutput = (run: WatchlistRun): boolean => {
  const stats = run.stats
  if (!stats || typeof stats !== "object") return false
  if (stats.auto_output_id != null && String(stats.auto_output_id).trim().length > 0) {
    return true
  }
  const occ =
    stats.briefing_occurrence && typeof stats.briefing_occurrence === "object"
      ? (stats.briefing_occurrence as Record<string, unknown>)
      : null
  if (!occ) return false
  if (occ.output_id != null && String(occ.output_id).trim().length > 0) {
    return true
  }
  return occ.artifact_status === "ready"
}

const computeRunProgressPercent = (stats: WatchlistRun["stats"]): number => {
  const found = Number(stats?.items_found || 0)
  if (!Number.isFinite(found) || found <= 0) return 0
  const ingested = Number(stats?.items_ingested || 0)
  const filtered = Number(stats?.items_filtered || 0)
  const duplicates = Number(stats?.items_duplicates ?? stats?.items_duplicate ?? 0)
  const errored = Number(stats?.items_errored || 0)
  const handled = Math.max(0, ingested + filtered + duplicates + errored)
  return Math.min(100, Math.round((handled / found) * 100))
}

const readStoredDisclosureState = (key: string): boolean | null => {
  if (typeof window === "undefined") return null
  try {
    const raw = window.localStorage.getItem(key)
    if (raw === "1") return true
    if (raw === "0") return false
  } catch {
    // Ignore storage access errors and fall back to defaults.
  }
  return null
}

const persistDisclosureState = (key: string, value: boolean): void => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(key, value ? "1" : "0")
  } catch {
    // Ignore storage access errors; disclosure defaults still work.
  }
}

export const RunsTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const { isConstrained } = useWatchlistsViewport()

  // Store state
  const activeTab = useWatchlistsStore((s) => s.activeTab)
  const runsPage = useWatchlistsStore((s) => s.runsPage)
  const runsPageSize = useWatchlistsStore((s) => s.runsPageSize)
  const runsJobFilter = useWatchlistsStore((s) => s.runsJobFilter)
  const runsStatusFilter = useWatchlistsStore((s) => s.runsStatusFilter)
  const runDetailOpen = useWatchlistsStore((s) => s.runDetailOpen)
  const selectedRunId = useWatchlistsStore((s) => s.selectedRunId)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const [exportingRunsCsv, setExportingRunsCsv] = useState(false)
  const [runsCsvTalliesMode, setRunsCsvTalliesMode] = useState<RunsCsvTalliesMode>("none")
  const [cancellingRunIds, setCancellingRunIds] = useState<number[]>([])
  const [failedCancelRunIds, setFailedCancelRunIds] = useState<number[]>([])
  const [runsLiveAnnouncement, setRunsLiveAnnouncement] = useState("")
  const [showAdvancedFilters, setShowAdvancedFilters] = useState<boolean>(() => {
    const stored = readStoredDisclosureState(RUNS_ADVANCED_FILTERS_STORAGE_KEY)
    return stored ?? false
  })
  const [documentVisible, setDocumentVisible] = useState<boolean>(() => {
    if (typeof document === "undefined") return true
    return document.visibilityState !== "hidden"
  })

  // Store actions
  const setRunsPage = useWatchlistsStore((s) => s.setRunsPage)
  const setRunsPageSize = useWatchlistsStore((s) => s.setRunsPageSize)
  const setRunsJobFilter = useWatchlistsStore((s) => s.setRunsJobFilter)
  const setRunsStatusFilter = useWatchlistsStore((s) => s.setRunsStatusFilter)
  const setOutputsJobFilter = useWatchlistsStore((s) => s.setOutputsJobFilter)
  const setOutputsRunFilter = useWatchlistsStore((s) => s.setOutputsRunFilter)
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setPollingActive = useWatchlistsStore((s) => s.setPollingActive)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const closeRunDetail = useWatchlistsStore((s) => s.closeRunDetail)

  const previousVisibleRunsStatusRef = useRef<Map<number, string>>(new Map())

  const invalidateWatchlists = useInvalidateWatchlists()
  const patchRunLists = usePatchRunLists()
  const accountGeneration = useWatchlistsAccountGeneration()
  const pagination = { page: runsPage, size: runsPageSize }
  const status = runsStatusFilter || undefined
  const backendStatus = toBackendRunStatusParam(status)
  const watchlistId = selectedWatchlistId ?? undefined
  const globalParams = { ...pagination, watchlist_id: watchlistId, status: backendStatus }
  const runsParams = runsJobFilter
    ? { ...pagination, job_id: runsJobFilter, status: backendStatus }
    : globalParams
  const runsQuery = useWatchlistsQuery<RunsPage>("runs", runsParams, async ({ signal }) => {
    if (!runsJobFilter) return fetchWatchlistRuns(globalParams, signal)
    return fetchJobRuns(
      runsJobFilter,
      { ...pagination, status: backendStatus },
      signal
    )
  }, {
    refetchInterval: (query) =>
      activeTab === "runs" && documentVisible &&
      (query.state.data?.activeOutsidePage || hasActiveWatchlistRuns(query.state.data?.items))
        ? POLL_INTERVAL_MS
        : false
  })
  const runs = runsQuery.data?.items ?? EMPTY_RUNS
  const runsTotal = runsQuery.data?.total || runs.length
  const pollingActive = Boolean(runsQuery.data?.activeOutsidePage || hasActiveWatchlistRuns(runs))
  const runsLoading = runsQuery.isLoading
  const [refreshingRuns, setRefreshingRuns] = useState(false)
  const lastRefreshedAt = runsQuery.dataUpdatedAt
    ? new Date(runsQuery.dataUpdatedAt).toISOString()
    : null
  const runsLoadError = runsQuery.error ? mapWatchlistsError(runsQuery.error, {
    t,
    context: t("watchlists:runs.title", "Activity"),
    fallbackMessage: t("watchlists:runs.fetchError", "Failed to load runs")
  }) : null

  const jobsParams = { watchlist_id: watchlistId, page: 1, size: 200 }
  const { data: jobsPage } = useWatchlistsQuery("jobs", jobsParams, ({ signal }) => fetchWatchlistJobs(jobsParams, signal))

  const refreshRuns = async () => {
    setRefreshingRuns(true)
    try {
      await runsQuery.refetch()
    } finally {
      setRefreshingRuns(false)
    }
  }

  useEffect(() => {
    setPollingActive(pollingActive)
  }, [pollingActive, setPollingActive])

  useEffect(() => () => setPollingActive(false), [setPollingActive])

  useEffect(() => {
    if (runsJobFilter && runsCsvTalliesMode === "aggregate") {
      setRunsCsvTalliesMode("per_run")
    }
  }, [runsJobFilter, runsCsvTalliesMode])

  useEffect(() => {
    persistDisclosureState(RUNS_ADVANCED_FILTERS_STORAGE_KEY, showAdvancedFilters)
  }, [showAdvancedFilters])

  useEffect(() => {
    if (typeof document === "undefined") return
    const handleVisibilityChange = () => {
      setDocumentVisible(document.visibilityState !== "hidden")
    }
    document.addEventListener("visibilitychange", handleVisibilityChange)
    return () => {
      document.removeEventListener("visibilitychange", handleVisibilityChange)
    }
  }, [])

  const getRunStatusLabel = useCallback((status: string) => {
    const normalized = normalizeWatchlistRunStatus(status)
    if (!normalized) {
      return t("watchlists:runs.statusLabels.unknown", "Unknown")
    }
    return t(
      `watchlists:runs.statusLabels.${normalized}`,
      toStatusDefaultLabel(normalized)
    )
  }, [t])

  useEffect(() => {
    previousVisibleRunsStatusRef.current = new Map()
    setRunsLiveAnnouncement("")
  }, [accountGeneration, selectedWatchlistId])

  useEffect(() => {
    const visibleRuns = Array.isArray(runs) ? runs : []
    const nextStatuses = new Map<number, string>()
    visibleRuns.forEach((run) => {
      nextStatuses.set(run.id, normalizeWatchlistRunStatus(run.status))
    })

    const changedRuns = visibleRuns.filter((run) => {
      const previousStatus = previousVisibleRunsStatusRef.current.get(run.id)
      const currentStatus = normalizeWatchlistRunStatus(run.status)
      return Boolean(previousStatus) && previousStatus !== currentStatus
    })

    if (changedRuns.length === 1) {
      const changedRun = changedRuns[0]
      setRunsLiveAnnouncement(
        t("watchlists:runs.live.statusChangedSingle", "Run #{{id}} status changed to {{status}}.", {
          id: changedRun.id,
          status: getRunStatusLabel(changedRun.status)
        })
      )
    } else if (changedRuns.length > 1) {
      setRunsLiveAnnouncement(
        t("watchlists:runs.live.statusChangedMultiple", "{{count}} runs changed status.", {
          count: changedRuns.length
        })
      )
    }

    previousVisibleRunsStatusRef.current = nextStatuses
  }, [getRunStatusLabel, runs, t])

  useEffect(() => {
    if (!runsQuery.error) return
    setRunsLiveAnnouncement(
      t("watchlists:runs.live.loadError", "Activity refresh failed.")
    )
  }, [runsQuery.error, t])

  const handleCancelRun = async (runId: number) => {
    if (cancellingRunIds.includes(runId)) return
    setCancellingRunIds((prev) => [...prev, runId])
    setFailedCancelRunIds((prev) => prev.filter((id) => id !== runId))
    try {
      const result = await cancelWatchlistRun(runId)
      if (!result?.cancelled) {
        setFailedCancelRunIds((prev) => [...prev, runId])
        message.error(t("watchlists:runs.cancelRunError", "Failed to cancel run"))
        return
      }
      patchRunLists(runId, {
        status: "cancelled",
        finished_at: new Date().toISOString(),
        error_msg: "cancelled_by_user"
      })
      void invalidateWatchlists("runs", "run-detail", "jobs", "overview")
      message.success(t("watchlists:runs.cancelRunSuccess", "Run cancelled"))
      setRunsLiveAnnouncement(
        t("watchlists:runs.live.cancelRunSuccess", "Run #{{id}} cancelled.", { id: runId })
      )
    } catch (err) {
      console.error("Failed to cancel run:", err)
      setFailedCancelRunIds((prev) => [...prev, runId])
      message.error(t("watchlists:runs.cancelRunError", "Failed to cancel run"))
      setRunsLiveAnnouncement(
        t("watchlists:runs.live.cancelRunError", "Failed to cancel run #{{id}}.", { id: runId })
      )
    } finally {
      setCancellingRunIds((prev) => prev.filter((id) => id !== runId))
    }
  }

  // Get job name by ID
  const getJobName = useCallback(
    (jobId: number) => {
      const job = jobsPage?.items?.find((j) => j.id === jobId)
      return (
        job?.name ||
        t("watchlists:runs.monitorFallback", "Monitor #{{id}}", { id: jobId })
      )
    },
    [jobsPage, t]
  )

  // Calculate duration
  const calculateDuration = (run: WatchlistRun): string => {
    if (!run.started_at) return "-"
    const start = new Date(run.started_at)
    const end = run.finished_at ? new Date(run.finished_at) : new Date()
    const durationMs = end.getTime() - start.getTime()

    if (durationMs < 1000) return "<1s"
    if (durationMs < 60000) return `${Math.round(durationMs / 1000)}s`
    if (durationMs < 3600000) return `${Math.round(durationMs / 60000)}m`
    return `${Math.round(durationMs / 3600000)}h`
  }

  const fetchAllRunsForClientCsv = useCallback(async (): Promise<WatchlistRun[]> => {
    const useClientFilter = Boolean(runsJobFilter && runsStatusFilter)
    let page = 1
    const collected: WatchlistRun[] = []
    let hasMore = true
    while (hasMore) {
      const result = runsJobFilter
        ? await fetchJobRuns(runsJobFilter, { page, size: RUNS_API_PAGE_SIZE })
        : await fetchWatchlistRuns({
            watchlist_id: selectedWatchlistId ?? undefined,
            status: toBackendRunStatusParam(runsStatusFilter || undefined),
            page,
            size: RUNS_API_PAGE_SIZE
          })
      const items = Array.isArray(result.items) ? result.items : []
      if (!items.length) break
      collected.push(...items)
      if (typeof result.has_more === "boolean") {
        hasMore = result.has_more
      } else {
        hasMore = items.length >= RUNS_API_PAGE_SIZE
      }
      page += 1
    }
    if (useClientFilter && runsStatusFilter) {
      return collected.filter((run) => matchesRunStatusFilter(run.status, runsStatusFilter))
    }
    return collected
  }, [runsJobFilter, runsStatusFilter, selectedWatchlistId])

  const toRunsCsv = useCallback((items: WatchlistRun[]): string => {
    const rows = [
      [
        "id",
        "job_id",
        "status",
        "started_at",
        "finished_at",
        "items_found",
        "items_ingested",
        "items_filtered",
        "items_duplicates",
        "items_errored",
        "filters_include",
        "filters_exclude",
        "filters_flag"
      ].join(",")
    ]
    items.forEach((run) => {
      const stats = run.stats || {}
      const filtersActionsRaw = (stats as Record<string, unknown>)?.filters_actions
      const filtersActions =
        filtersActionsRaw && typeof filtersActionsRaw === "object"
          ? (filtersActionsRaw as Record<string, number>)
          : {}
      rows.push(
        [
          run.id,
          run.job_id,
          run.status,
          run.started_at || "",
          run.finished_at || "",
          stats?.items_found ?? 0,
          stats?.items_ingested ?? 0,
          stats?.items_filtered ?? 0,
          stats?.items_duplicates ?? stats?.items_duplicate ?? 0,
          stats?.items_errored ?? 0,
          filtersActions.include ?? 0,
          filtersActions.exclude ?? 0,
          filtersActions.flag ?? 0
        ]
          .map(escapeCsvCell)
          .join(",")
      )
    })
    return `${rows.join("\n")}\n`
  }, [])

  const fetchServerRunsCsvMerged = useCallback(async (mode: RunsCsvTalliesMode): Promise<string> => {
    const scope: "global" | "job" = runsJobFilter ? "job" : "global"
    const statusParam = !runsJobFilter && runsStatusFilter
      ? toBackendRunStatusParam(runsStatusFilter)
      : undefined
    const talliesMode: RunsCsvTalliesMode =
      runsJobFilter && mode === "aggregate"
        ? "per_run"
        : mode
    if (scope === "global" && talliesMode === "aggregate") {
      return exportRunsCsv({
        scope,
        watchlist_id: selectedWatchlistId ?? undefined,
        status: statusParam,
        include_tallies: true,
        tallies_mode: "aggregate"
      })
    }
    let page = 1
    let header = ""
    const dataRows: string[] = []
    const includeTallies = talliesMode === "per_run"

    // Merge paginated CSV chunks into a single downloadable CSV.
    while (true) {
      const csvChunk = await exportRunsCsv({
        scope,
        watchlist_id: selectedWatchlistId ?? undefined,
        job_id: runsJobFilter || undefined,
        status: statusParam,
        page,
        size: RUNS_CSV_SERVER_PAGE_SIZE,
        include_tallies: includeTallies,
        tallies_mode: includeTallies ? "per_run" : undefined
      })
      const lines = csvChunk.split("\n")
      if (!header) {
        header = lines[0] || ""
      }
      const rows = lines.slice(1).filter((line) => line.trim().length > 0)
      if (!rows.length) break
      const filteredRows =
        runsJobFilter && runsStatusFilter
          ? rows.filter((line) => {
              const cols = line.split(",")
              return matchesRunStatusFilter(cols[2] || "", runsStatusFilter)
            })
          : rows
      dataRows.push(...filteredRows)
      if (rows.length < RUNS_CSV_SERVER_PAGE_SIZE) break
      page += 1
      if (page > 200) break
    }
    if (!header) return ""
    return `${[header, ...dataRows].join("\n")}\n`
  }, [runsJobFilter, runsStatusFilter, selectedWatchlistId])

  const handleExportRunsCsv = useCallback(async (modeOverride?: RunsCsvTalliesMode) => {
    try {
      setExportingRunsCsv(true)
      const threshold = resolveRunsCsvServerThreshold()
      const rowEstimate = Math.max(Number(runsTotal || 0), Array.isArray(runs) ? runs.length : 0)
      const selectedMode = modeOverride ?? runsCsvTalliesMode
      const talliesMode: RunsCsvTalliesMode =
        runsJobFilter && selectedMode === "aggregate"
          ? "per_run"
          : selectedMode
      const preferServerCsv = talliesMode !== "none" || rowEstimate >= threshold
      const csv = preferServerCsv
        ? await fetchServerRunsCsvMerged(selectedMode)
        : toRunsCsv(await fetchAllRunsForClientCsv())
      if (!csv || !csv.trim()) {
        message.warning(t("watchlists:runs.exportEmpty", "No runs available to export"))
        return
      }
      const filenameSuffix = runsJobFilter ? `job_${runsJobFilter}` : "global"
      const filename =
        talliesMode === "aggregate"
          ? `watchlists_runs_global_tallies_${Date.now()}.csv`
          : talliesMode === "per_run"
            ? `watchlists_runs_${filenameSuffix}_with_tallies_${Date.now()}.csv`
            : `watchlists_runs_${filenameSuffix}_${Date.now()}.csv`
      downloadCsv(csv, filename)
      message.success(t("watchlists:runs.exported", "Runs CSV exported"))
    } catch (err) {
      console.error("Failed to export runs CSV:", err)
      message.error(t("watchlists:runs.exportError", "Failed to export runs CSV"))
    } finally {
      setExportingRunsCsv(false)
    }
  }, [
    fetchAllRunsForClientCsv,
    fetchServerRunsCsvMerged,
    runs,
    runsCsvTalliesMode,
    runsJobFilter,
    runsTotal,
    t,
    toRunsCsv
  ])

  const exportModeOptions: Array<{
    value: RunsCsvTalliesMode
    label: string
    disabled?: boolean
  }> = [
    { value: "none", label: t("watchlists:runs.exportMode.standard", "Standard CSV") },
    { value: "per_run", label: t("watchlists:runs.exportMode.perRun", "Per-run tallies") },
    {
      value: "aggregate",
      label: t("watchlists:runs.exportMode.aggregate", "Global tallies summary"),
      disabled: Boolean(runsJobFilter)
    }
  ]

  const activeExportModeLabel = (
    exportModeOptions.find((option) => option.value === runsCsvTalliesMode && !option.disabled)?.label ||
    exportModeOptions[0].label
  )
  const exportCsvLabel = t("watchlists:runs.exportCsv", "Export CSV")
  const exportCsvModeLabel = t("watchlists:runs.exportCsvWithMode", "{{label}} ({{mode}})", {
    label: exportCsvLabel,
    mode: activeExportModeLabel
  })

  // Table columns
  const allColumns: ColumnsType<WatchlistRun> = [
    {
      title: t("watchlists:runs.columns.job", "Monitor"),
      key: "job",
      width: 200,
      ellipsis: true,
      render: (_, record) => (
        <span className="font-medium">{getJobName(record.job_id)}</span>
      )
    },
    {
      title: t("watchlists:runs.columns.status", "Status"),
      dataIndex: "status",
      key: "status",
      width: 120,
      render: (status: string, record) => {
        const statusNormalized = normalizeWatchlistRunStatus(status)
        const hasBriefingOutputSignal =
          (isWatchlistRunSuccessful(status) || statusNormalized === "partial") &&
          hasExplicitBriefingOutput(record)
        const progressPercent = computeRunProgressPercent(record.stats)
        return (
          <div className="flex items-center gap-2">
            <StatusTag status={status} />
            {statusNormalized === "running" && (
              <Progress
                percent={progressPercent}
                size="small"
                showInfo={false}
                className="w-16"
                aria-label={t("watchlists:runs.progressAria", "Run ingestion progress {{percent}} percent", {
                  percent: progressPercent
                })}
              />
            )}
            {hasBriefingOutputSignal && (
              <span
                className="text-xs text-text-muted"
                data-testid={`watchlists-run-briefing-included-${record.id}`}
              >
                {t("watchlists:runs.includedInBriefing", "Included in briefing")}
              </span>
            )}
          </div>
        )
      }
    },
    {
      title: t("watchlists:runs.columns.started", "Started"),
      dataIndex: "started_at",
      key: "started_at",
      width: 140,
      render: (date: string | null) =>
        date ? (
          <span className="text-sm text-text-muted">
            {formatRelativeTime(date, t)}
          </span>
        ) : (
          <span className="text-sm text-text-subtle">-</span>
        )
    },
    {
      title: t("watchlists:runs.columns.duration", "Duration"),
      key: "duration",
      width: 80,
      render: (_, record) => (
        <span className="text-sm tabular-nums text-text-muted">
          {calculateDuration(record)}
        </span>
      )
    },
    {
      title: t("watchlists:runs.columns.itemsFound", "Found"),
      key: "items_found",
      width: 80,
      align: "center",
      render: (_, record) => (
        <span className="text-sm tabular-nums">
          {record.stats?.items_found ?? "-"}
        </span>
      )
    },
    {
      title: t("watchlists:runs.columns.itemsProcessed", "Processed"),
      key: "items_processed",
      width: 100,
      align: "center",
      render: (_, record) => (
        <span className="text-sm tabular-nums">
          {record.stats?.items_ingested ?? "-"}
        </span>
      )
    },
    {
      title: t("watchlists:runs.columns.itemsFiltered", "Filtered"),
      key: "items_filtered",
      width: 100,
      align: "center",
      render: (_, record) => (
        <span className="text-sm tabular-nums">
          {record.stats?.items_filtered ?? "-"}
        </span>
      )
    },
    {
      title: t("watchlists:runs.columns.itemsErrored", "Errors"),
      key: "items_errored",
      width: 90,
      align: "center",
      render: (_, record) => (
        <span className="text-sm tabular-nums">
          {record.stats?.items_errored ?? "-"}
        </span>
      )
    },
    {
      title: t("watchlists:runs.columns.actions", "Actions"),
      key: "actions",
      width: 140,
      align: "center",
      render: (_, record) => {
        const status = String(record.status || "").toLowerCase()
        const isCancellable = status === "running" || status === "pending" || status === "queued"
        const cancelling = cancellingRunIds.includes(record.id)
        const cancelFailed = failedCancelRunIds.includes(record.id)
        return (
          <Space size={4}>
            <Tooltip title={t("watchlists:runs.viewDetails", "View Details")}>
              <Button
                type="text"
                size="small"
                aria-label={t("watchlists:runs.viewDetailsAria", "View details for run #{{id}}", { id: record.id })}
                icon={<Eye className="h-4 w-4" />}
                onClick={() => openRunDetail(record.id)}
              />
            </Tooltip>
            <Tooltip title={t("watchlists:runs.openReports", "Open Reports")}>
              <Button
                type="text"
                size="small"
                aria-label={t("watchlists:runs.openReportsAria", "Open reports for run #{{id}}", { id: record.id })}
                icon={<FileText className="h-4 w-4" />}
                data-testid={`watchlists-run-open-outputs-${record.id}`}
                onClick={() => openRunOutputs(record.id, record.job_id)}
              />
            </Tooltip>
            {isCancellable && (
              <Popconfirm
                title={t("watchlists:runs.cancelRun", "Cancel run")}
                description={t("watchlists:runs.cancelRunConfirm", "Stop this active run now?")}
                onConfirm={() => void handleCancelRun(record.id)}
                okText={t("watchlists:runs.cancelRun", "Cancel run")}
                okButtonProps={{ danger: true }}
                cancelText={t("common:cancel", "Cancel")}
              >
                <Tooltip
                  title={
                    cancelling
                      ? t("watchlists:runs.cancelling", "Cancelling...")
                      : cancelFailed
                        ? t("watchlists:runs.cancelFailedRetry", "Cancel failed. Retry.")
                        : t("watchlists:runs.cancelRun", "Cancel run")
                  }
                >
                  <Button
                    type="text"
                    size="small"
                    danger
                    loading={cancelling}
                    aria-label={
                      cancelling
                        ? t("watchlists:runs.cancellingAria", "Cancelling run #{{id}}", { id: record.id })
                        : cancelFailed
                          ? t("watchlists:runs.cancelFailedRetryAria", "Cancel failed for run #{{id}}. Retry.", { id: record.id })
                          : t("watchlists:runs.cancelRunAria", "Cancel run #{{id}}", { id: record.id })
                    }
                    icon={!cancelling ? <Square className="h-4 w-4" /> : undefined}
                    data-testid={`watchlists-run-cancel-${record.id}`}
                  />
                </Tooltip>
              </Popconfirm>
            )}
          </Space>
        )
      }
    }
  ]
  const resolveColumnKey = (column: ColumnsType<WatchlistRun>[number]): string => {
    if (column.key != null) return String(column.key)
    if ("dataIndex" in column && column.dataIndex != null) {
      return Array.isArray(column.dataIndex)
        ? column.dataIndex.map((entry) => String(entry)).join(".")
        : String(column.dataIndex)
    }
    return ""
  }
  const defaultColumnKeys = new Set(["job", "status", "started_at", "actions"])
  const columns = showAdvancedFilters
    ? allColumns
    : allColumns.filter((column) => defaultColumnKeys.has(resolveColumnKey(column)))

  // Status options for filter
  const statusOptions = useMemo(() => ([
    { value: "pending", label: getRunStatusLabel("pending") },
    { value: "running", label: getRunStatusLabel("running") },
    { value: "completed", label: getRunStatusLabel("completed") },
    { value: "partial", label: getRunStatusLabel("partial") },
    { value: "failed", label: getRunStatusLabel("failed") },
    { value: "failed,partial", label: t("watchlists:runs.statusFailedPartial", "Failed & partial") },
    { value: "cancelled", label: getRunStatusLabel("cancelled") }
  ]), [getRunStatusLabel])

  const runsAttention = useMemo(() => {
    const runItems = Array.isArray(runs) ? runs : []
    const failedRuns = runItems.filter(
      (run) => normalizeWatchlistRunStatus(run.status) === "failed"
    )
    const partialRuns = runItems.filter(
      (run) => normalizeWatchlistRunStatus(run.status) === "partial"
    )
    const stalledPairs = runItems
      .map((run) => ({
        run,
        event: resolveStalledRunNotification(
          run,
          Date.now(),
          RUN_STALLED_THRESHOLD_MS,
          t
        )
      }))
      .filter((entry): entry is { run: WatchlistRun; event: NonNullable<typeof entry.event> } =>
        Boolean(entry.event)
      )

    if (!failedRuns.length && !partialRuns.length && !stalledPairs.length) return null

    const newestFailedOrPartialRun =
      [...failedRuns, ...partialRuns].sort((a, b) => b.id - a.id)[0] || null
    const newestStalledRun =
      stalledPairs.map((entry) => entry.run).sort((a, b) => b.id - a.id)[0] || null
    const newestProblemRun = newestFailedOrPartialRun || newestStalledRun
    const failedHint = newestFailedOrPartialRun
      ? getRunFailureHint(newestFailedOrPartialRun.error_msg, t)
      : null
    const fallbackHint = stalledPairs[0]?.event.hint || null

    return {
      failedCount: failedRuns.length,
      partialCount: partialRuns.length,
      stalledCount: stalledPairs.length,
      newestProblemRunId: newestProblemRun?.id ?? null,
      description: [
        failedRuns.length > 0 && t("watchlists:runs.attention.failed", "{{count}} failed.", { count: failedRuns.length }),
        partialRuns.length > 0 &&
          t("watchlists:runs.attention.partial", "{{count}} partly completed.", {
            count: partialRuns.length
          }),
        stalledPairs.length > 0 && t("watchlists:runs.attention.stalled", "{{count}} stalled.", { count: stalledPairs.length })
      ].filter(Boolean).join(" "),
      hint: failedHint || fallbackHint
    }
  }, [runs, t])

  const openRunOutputs = useCallback((runId: number, jobId: number) => {
    setOutputsJobFilter(jobId)
    setOutputsRunFilter(runId)
    setActiveTab("outputs")
  }, [setActiveTab, setOutputsJobFilter, setOutputsRunFilter])

  const renderRunsEmptyState = () => (
    <div
      className="space-y-2.5 rounded-lg border border-border bg-surface p-6 text-center"
      data-testid="watchlists-runs-empty"
    >
      <p className="m-0 text-sm text-text-muted">
        {runsJobFilter != null || runsStatusFilter != null
          ? t("watchlists:runs.emptyFiltered", "No activity runs match your current filters.")
          : t("watchlists:runs.empty", "No monitor activity yet. Run a monitor to see results here.")}
      </p>
      <div className="flex flex-wrap items-center justify-center gap-2">
        {runsJobFilter != null || runsStatusFilter != null ? (
          <Button
            size="small"
            onClick={() => {
              setRunsJobFilter(null)
              setRunsStatusFilter(null)
              setRunsPage(1)
            }}
          >
            {t("watchlists:jobs.clearFilters", "Clear filters")}
          </Button>
        ) : (
          <Button size="small" onClick={() => setActiveTab("jobs")}>
            {t("watchlists:overview.openMonitors", "Open Monitors")}
          </Button>
        )}
      </div>
    </div>
  )

  const renderConstrainedRunList = () => (
    <div className="space-y-3" data-testid="watchlists-runs-constrained-list">
      {!runsLoading && (!Array.isArray(runs) || runs.length === 0)
        ? renderRunsEmptyState()
        : null}
      {(Array.isArray(runs) ? runs : []).map((run) => {
        const status = String(run.status || "").toLowerCase()
        const isCancellable = status === "running" || status === "pending" || status === "queued"
        const cancelling = cancellingRunIds.includes(run.id)
        const cancelFailed = failedCancelRunIds.includes(run.id)
        const progressPercent = computeRunProgressPercent(run.stats)
        return (
          <article
            key={run.id}
            className="rounded-lg border border-border bg-surface p-3"
            data-testid={`watchlists-run-card-${run.id}`}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0 space-y-1">
                <div className="font-medium text-text">{getJobName(run.job_id)}</div>
                <div className="flex flex-wrap items-center gap-2">
                  <StatusTag status={run.status} />
                  {status === "running" && (
                    <Progress
                      percent={progressPercent}
                      size="small"
                      showInfo={false}
                      className="w-20"
                      aria-label={t("watchlists:runs.progressAria", "Run ingestion progress {{percent}} percent", {
                        percent: progressPercent
                      })}
                    />
                  )}
                </div>
              </div>
              <span className="shrink-0 text-xs text-text-muted">
                #{run.id}
              </span>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-2 text-sm">
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.columns.started", "Started")}
                </div>
                <span className="text-text-muted">
                  {run.started_at ? formatRelativeTime(run.started_at, t) : "-"}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.columns.duration", "Duration")}
                </div>
                <span className="tabular-nums text-text-muted">{calculateDuration(run)}</span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.columns.itemsFound", "Found")}
                </div>
                <span className="tabular-nums">{run.stats?.items_found ?? "-"}</span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.columns.itemsProcessed", "Processed")}
                </div>
                <span className="tabular-nums">{run.stats?.items_ingested ?? "-"}</span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.columns.itemsFiltered", "Filtered")}
                </div>
                <span className="tabular-nums">{run.stats?.items_filtered ?? "-"}</span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.columns.itemsErrored", "Errors")}
                </div>
                <span className="tabular-nums">{run.stats?.items_errored ?? "-"}</span>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap justify-end gap-2">
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:runs.viewDetailsAria", "View details for run #{{id}}", { id: run.id })}
                icon={<Eye className="h-4 w-4" />}
                onClick={() => openRunDetail(run.id)}
              />
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:runs.openReportsAria", "Open reports for run #{{id}}", { id: run.id })}
                icon={<FileText className="h-4 w-4" />}
                data-testid={`watchlists-run-open-outputs-${run.id}`}
                onClick={() => openRunOutputs(run.id, run.job_id)}
              />
              {isCancellable && (
                <Popconfirm
                  title={t("watchlists:runs.cancelRun", "Cancel run")}
                  description={t("watchlists:runs.cancelRunConfirm", "Stop this active run now?")}
                  onConfirm={() => void handleCancelRun(run.id)}
                  okText={t("watchlists:runs.cancelRun", "Cancel run")}
                  okButtonProps={{ danger: true }}
                  cancelText={t("common:cancel", "Cancel")}
                >
                  <Button
                    type="text"
                    size="small"
                    className="min-h-11 min-w-11"
                    danger
                    loading={cancelling}
                    aria-label={
                      cancelling
                        ? t("watchlists:runs.cancellingAria", "Cancelling run #{{id}}", { id: run.id })
                        : cancelFailed
                          ? t("watchlists:runs.cancelFailedRetryAria", "Cancel failed for run #{{id}}. Retry.", { id: run.id })
                          : t("watchlists:runs.cancelRunAria", "Cancel run #{{id}}", { id: run.id })
                    }
                    icon={!cancelling ? <Square className="h-4 w-4" /> : undefined}
                    data-testid={`watchlists-run-cancel-${run.id}`}
                  />
                </Popconfirm>
              )}
            </div>
          </article>
        )
      })}
      <div className="text-xs text-text-subtle">
        {t("watchlists:runs.totalItems", "{{total}} runs", { total: runsTotal, count: runsTotal })}
      </div>
      {runsTotal > runsPageSize && (
        <Pagination
          current={runsPage}
          pageSize={runsPageSize}
          total={runsTotal}
          showSizeChanger
          showTotal={(total) => t("watchlists:runs.totalItems", "{{total}} runs", { total, count: total })}
          onChange={(page, pageSize) => {
            setRunsPage(page)
            if (pageSize !== runsPageSize) {
              setRunsPageSize(pageSize)
            }
          }}
        />
      )}
    </div>
  )

  return (
    <div className="space-y-4">
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="sr-only"
        data-testid="watchlists-runs-live-region"
      >
        {runsLiveAnnouncement}
      </div>

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <Select
            data-testid="watchlists-runs-job-filter"
            aria-label={t("watchlists:runs.filterByJob", "Filter by monitor")}
            placeholder={t("watchlists:runs.filterByJob", "Filter by monitor")}
            value={runsJobFilter}
            onChange={setRunsJobFilter}
            allowClear
            className="w-48"
            options={(jobsPage?.items ?? []).map((j) => ({
              label: j.name,
              value: j.id
            }))}
          />
          <Select
            data-testid="watchlists-runs-status-filter"
            aria-label={t("watchlists:runs.filterByStatus", "Filter by status")}
            placeholder={t("watchlists:runs.filterByStatus", "Filter by status")}
            value={runsStatusFilter}
            onChange={setRunsStatusFilter}
            allowClear
            className="w-40"
            options={statusOptions}
          />
          <Button
            type={showAdvancedFilters ? "default" : "dashed"}
            size="small"
            data-testid="watchlists-runs-advanced-toggle"
            onClick={() => setShowAdvancedFilters((prev) => !prev)}
          >
            {showAdvancedFilters
              ? t("watchlists:runs.hideAdvancedColumns", "Hide advanced columns")
              : t("watchlists:runs.showAdvancedColumns", "Show advanced columns")}
          </Button>
        </div>
        <div
          className="flex flex-wrap items-center justify-start gap-2 min-w-0 max-w-full"
          data-testid="watchlists-runs-toolbar-actions"
        >
          {lastRefreshedAt && (
            <Tooltip title={new Date(lastRefreshedAt).toLocaleString()}>
              <span className="text-sm text-text-muted">
                {t("watchlists:runs.lastRefreshed", "Last refreshed {{time}}", {
                  time: formatRelativeTime(lastRefreshedAt, t, { compact: true })
                })}
              </span>
            </Tooltip>
          )}
          <span
            role="status"
            aria-live="polite"
            className="text-sm text-primary flex items-center gap-1"
          >
            {pollingActive && (
              <>
                <span className="relative flex h-2 w-2" aria-hidden="true">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-primary opacity-75" />
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-primary" />
                </span>
                {t("watchlists:runs.autoRefreshing", "Auto-refreshing")}
              </>
            )}
          </span>
          <Button
            icon={<RefreshCw className="h-4 w-4" />}
            onClick={() => void refreshRuns()}
            loading={runsLoading || refreshingRuns}
          >
            {t("common:refresh", "Refresh")}
          </Button>
          <div className="inline-flex items-center">
            <Button
              icon={<Download className="h-4 w-4" />}
              onClick={() => void handleExportRunsCsv()}
              loading={exportingRunsCsv}
              aria-label={exportCsvModeLabel}
              data-testid="runs-csv-export-button"
            >
              {isConstrained ? exportCsvLabel : exportCsvModeLabel}
            </Button>
            <Dropdown
              menu={{
                items: exportModeOptions.map((option) => ({
                  key: option.value,
                  label: option.label,
                  disabled: option.disabled
                })),
                onClick: ({ key }) => {
                  const nextMode = String(key) as RunsCsvTalliesMode
                  setRunsCsvTalliesMode(nextMode)
                  void handleExportRunsCsv(nextMode)
                }
              }}
              trigger={["click"]}
            >
              <Button
                aria-label={t("watchlists:runs.exportOptions", "Export options")}
                icon={<ChevronDown className="h-4 w-4" />}
                loading={exportingRunsCsv}
                data-testid="runs-csv-export-options"
              />
            </Dropdown>
          </div>
        </div>
      </div>

      {/* Description */}
      <div className="text-sm text-text-muted">
        {t("watchlists:runs.description", "View execution history and logs for your watchlist monitors.")}
      </div>

      {runsAttention && (
        <Alert
          variant="warning"
          title={t("watchlists:runs.attention.title", "Some runs need attention")}
          action={runsAttention.newestProblemRunId != null
            ? {
                label: t("watchlists:runs.attention.viewNewestProblemRun", "View newest problem run"),
                onClick: () => openRunDetail(runsAttention.newestProblemRunId as number)
              }
            : undefined}
          secondaryAction={
            (runsAttention.failedCount > 0 || runsAttention.partialCount > 0) &&
            runsStatusFilter !== "failed,partial"
              ? {
                  label: t("watchlists:runs.attention.showFailedPartial", "Show failed & partial"),
                  onClick: () => setRunsStatusFilter("failed,partial")
                }
              : runsAttention.failedCount === 0 &&
                  runsAttention.partialCount === 0 &&
                  runsAttention.stalledCount > 0 &&
                  runsStatusFilter !== "running"
                ? {
                    label: t("watchlists:runs.attention.showActive", "Show active runs"),
                    onClick: () => setRunsStatusFilter("running")
                  }
                : undefined
          }
        >
          {`${runsAttention.description}${runsAttention.hint ? ` ${runsAttention.hint}` : ""}`.trim()}
        </Alert>
      )}

      {runsLoadError && (
        <Alert
          variant={runsLoadError.severity}
          title={runsLoadError.title}
          action={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void refreshRuns(),
            loading: runsLoading || refreshingRuns
          }}
        >
          {runsLoadError.description}
        </Alert>
      )}

      {isConstrained ? (
        renderConstrainedRunList()
      ) : (
        <Table
          dataSource={Array.isArray(runs) ? runs : []}
          columns={columns}
          rowKey="id"
          aria-label={t("watchlists:runs.tableAria", "Activity runs table")}
          loading={runsLoading || refreshingRuns}
          locale={{ emptyText: renderRunsEmptyState() }}
          pagination={{
            current: runsPage,
            pageSize: runsPageSize,
            total: runsTotal,
            showSizeChanger: true,
            showTotal: (total) =>
              t("watchlists:runs.totalItems", "{{total}} runs", { total, count: total }),
            onChange: (page, pageSize) => {
              setRunsPage(page)
              if (pageSize !== runsPageSize) {
                setRunsPageSize(pageSize)
              }
            }
          }}
          size="middle"
          scroll={{ x: showAdvancedFilters ? 1100 : 800 }}
        />
      )}

      {/* Run Detail Drawer */}
      <RunDetailDrawer
        runId={selectedRunId}
        getMonitorName={getJobName}
        open={runDetailOpen}
        onClose={closeRunDetail}
      />
    </div>
  )
}
