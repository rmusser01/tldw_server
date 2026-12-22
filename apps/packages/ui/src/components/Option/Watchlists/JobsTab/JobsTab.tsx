import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Pagination,
  Space,
  Switch,
  Table,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useAntdModal } from "@/hooks/useAntdModal"
import type { ColumnsType } from "antd/es/table"
import { Copy, Edit2, ExternalLink, Eye, Play, Plus, RefreshCw, Trash2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { Alert, Badge } from "@/components/ui/primitives"
import { useUndoNotification } from "@/hooks/useUndoNotification"
import { useFetchWatchlistsQuery, useInvalidateWatchlists, useIsCurrentWatchlistsAccount, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useWatchlistsStore } from "@/store/watchlists"
import {
  deleteWatchlistJob,
  fetchJobRuns,
  fetchWatchlistGroups,
  fetchWatchlistJobs,
  fetchWatchlistSources,
  createWatchlistJob,
  getWatchlistJob,
  restoreWatchlistJob,
  triggerWatchlistRun,
  updateWatchlistJob
} from "@/services/watchlists"
import type { WatchlistJob } from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { CronDisplay } from "../shared"
import { AcademicMonitors } from "./AcademicMonitors"
import { JobFormModal } from "./JobFormModal"
import {
  JOB_DELETE_UNDO_WINDOW_SECONDS,
  resolveJobUndoWindowSeconds,
  toJobRestoreId
} from "./job-undo"
import {
  buildScopeTooltipLines,
  summarizeFilters,
  summarizeOutputLinkage,
  summarizeScopeCounts
} from "./job-summaries"
import { JobPreviewModal } from "./JobPreviewModal"
import { createWatchlistsUndoScopeChangedError, mapWatchlistsError, toWatchlistsUndoError } from "../shared/watchlists-error"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import { buildClonedWatchlistJobPayload } from "./clone-utils"

const EMPTY_JOBS: WatchlistJob[] = []
const SCOPE_CATALOG_PARAMS = { page: 1, size: 200 }
const JOBS_ADVANCED_COLUMNS_STORAGE_KEY = "watchlists:jobs:advanced-columns:v1"

const readStoredDisclosureState = (key: string): boolean | null => {
  if (typeof window === "undefined") return null
  try {
    const raw = window.localStorage.getItem(key)
    if (raw === "1") return true
    if (raw === "0") return false
  } catch {
    // Ignore storage access errors and keep defaults.
  }
  return null
}

const persistDisclosureState = (key: string, value: boolean): void => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(key, value ? "1" : "0")
  } catch {
    // Ignore storage access errors and keep UI functional.
  }
}

const isAudioBriefingEnabled = (outputPrefs: unknown): boolean => {
  if (!outputPrefs || typeof outputPrefs !== "object" || Array.isArray(outputPrefs)) {
    return false
  }
  const prefs = outputPrefs as Record<string, unknown>
  const pipeline = prefs.briefing_pipeline
  if (pipeline && typeof pipeline === "object" && !Array.isArray(pipeline)) {
    const audio = (pipeline as Record<string, unknown>).audio
    if (audio && typeof audio === "object" && !Array.isArray(audio)) {
      if (typeof (audio as Record<string, unknown>).enabled === "boolean") {
        return (audio as Record<string, unknown>).enabled === true
      }
    }
  }
  return prefs.generate_audio === true
}

const useSafeNavigate = () => {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

export const JobsTab: React.FC = () => {
  const navigate = useSafeNavigate()
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const modal = useAntdModal()
  const { showUndoNotification } = useUndoNotification()
  const { isConstrained } = useWatchlistsViewport()

  // Store state
  const jobsPage = useWatchlistsStore((s) => s.jobsPage)
  const jobsPageSize = useWatchlistsStore((s) => s.jobsPageSize)
  const jobFormOpen = useWatchlistsStore((s) => s.jobFormOpen)
  const jobFormEditId = useWatchlistsStore((s) => s.jobFormEditId)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)

  // Store actions
  const setJobsPage = useWatchlistsStore((s) => s.setJobsPage)
  const setJobsPageSize = useWatchlistsStore((s) => s.setJobsPageSize)
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const closeJobForm = useWatchlistsStore((s) => s.closeJobForm)

  // Local state
  const [jobsSearch, setJobsSearch] = useState("")
  const [jobsStatusFilter, setJobsStatusFilter] = useState<"all" | "active" | "inactive">("all")
  const [triggeringJobId, setTriggeringJobId] = useState<number | null>(null)
  const cloningJobIdsRef = useRef<Set<number>>(new Set())
  const [cloningJobIds, setCloningJobIds] = useState<Set<number>>(() => new Set())
  const [previewJobId, setPreviewJobId] = useState<number | null>(null)
  const [showAdvancedColumns, setShowAdvancedColumns] = useState<boolean>(() => {
    const stored = readStoredDisclosureState(JOBS_ADVANCED_COLUMNS_STORAGE_KEY)
    return stored ?? false
  })
  const invalidateWatchlists = useInvalidateWatchlists()
  const isCurrentAccount = useIsCurrentWatchlistsAccount()
  const fetchWatchlistsQuery = useFetchWatchlistsQuery()
  const trimmedSearch = jobsSearch.trim()
  const activeFilterParam =
    jobsStatusFilter === "active" ? true : jobsStatusFilter === "inactive" ? false : undefined
  const jobsParams = {
    watchlist_id: selectedWatchlistId ?? undefined,
    ...(trimmedSearch ? { q: trimmedSearch } : {}),
    ...(activeFilterParam !== undefined ? { active: activeFilterParam } : {}),
    page: jobsPage,
    size: jobsPageSize
  }
  const jobsQuery = useWatchlistsQuery("jobs", jobsParams, ({ signal }) => fetchWatchlistJobs(jobsParams, signal))
  const jobs = jobsQuery.data?.items?.filter(job => !job.scope?.academic_monitor_id) ?? EMPTY_JOBS
  const jobsLoading = jobsQuery.isFetching
  const jobsTotal = jobsQuery.data?.total ?? jobs.length
  const jobsLoadError = jobsQuery.error
    ? mapWatchlistsError(jobsQuery.error, {
        t,
        context: t("watchlists:jobs.title", "Monitors"),
        fallbackMessage: t("watchlists:jobs.fetchError", "Failed to load monitors")
      })
    : null
  const { refetch: loadJobs } = jobsQuery

  const sourceParams = {
    ...SCOPE_CATALOG_PARAMS,
    watchlist_id: selectedWatchlistId ?? undefined
  }
  const { data: sourceCatalog } = useWatchlistsQuery("sources", sourceParams, ({ signal }) =>
    fetchWatchlistSources(sourceParams, signal)
  )
  const { data: groupCatalog } = useWatchlistsQuery("groups", SCOPE_CATALOG_PARAMS, ({ signal }) =>
    fetchWatchlistGroups(SCOPE_CATALOG_PARAMS, signal)
  )
  const sourceNamesById = useMemo(
    () => Object.fromEntries(sourceCatalog?.items?.map((source) => [source.id, source.name]) ?? []),
    [sourceCatalog]
  )
  const groupNamesById = useMemo(
    () => Object.fromEntries(groupCatalog?.items?.map((group) => [group.id, group.name]) ?? []),
    [groupCatalog]
  )
  const previewJob = jobs.find((job) => job.id === previewJobId) ?? null

  useEffect(() => {
    persistDisclosureState(JOBS_ADVANCED_COLUMNS_STORAGE_KEY, showAdvancedColumns)
  }, [showAdvancedColumns])

  // Handle toggle active
  const handleToggleActive = async (job: WatchlistJob) => {
    try {
      await updateWatchlistJob(job.id, { active: !job.active })
      void invalidateWatchlists("jobs", "job-preview", "overview")
      message.success(
        job.active
          ? t("watchlists:jobs.disabled", "Monitor disabled")
          : t("watchlists:jobs.enabled", "Monitor enabled")
      )
    } catch (err) {
      console.error("Failed to toggle job:", err)
      message.error(t("watchlists:jobs.toggleError", "Failed to update monitor"))
    }
  }

  // Handle delete with impact assessment
  const executeDelete = async (jobId: number) => {
    if (!isCurrentAccount()) return
    const deletedJob = jobs.find((job) => job.id === jobId)
    try {
      const deleteResult = await deleteWatchlistJob(jobId)
      if (!isCurrentAccount()) return
      void invalidateWatchlists("jobs", "job-preview", "overview")
      if (!deletedJob) {
        message.success(t("watchlists:jobs.deleted", "Monitor deleted"))
        return
      }
      const undoWindowSeconds = resolveJobUndoWindowSeconds(
        deleteResult?.restore_window_seconds,
        JOB_DELETE_UNDO_WINDOW_SECONDS
      )

      showUndoNotification({
        title: t("watchlists:jobs.undoDeleteTitle", "Monitor deleted"),
        description: t(
          "watchlists:jobs.undoDeleteDescription",
          "Undo restores this monitor's schedule, feed scope, and delivery settings for {{seconds}} seconds.",
          { seconds: undoWindowSeconds }
        ),
        duration: undoWindowSeconds,
        onUndo: async () => {
          if (!isCurrentAccount()) throw createWatchlistsUndoScopeChangedError()
          try {
            await restoreWatchlistJob(toJobRestoreId(deletedJob))
          } catch (error) {
            throw toWatchlistsUndoError(error, t, t("watchlists:jobs.title", "Monitors"))
          } finally {
            await invalidateWatchlists("jobs", "job-preview", "overview")
          }
        }
      })
    } catch (err) {
      console.error("Failed to delete job:", err)
      message.error(t("watchlists:jobs.deleteError", "Failed to delete monitor"))
    }
  }

  const requestDeleteConfirmation = async (job: WatchlistJob) => {
    const warnings: string[] = []

    try {
      const params = { page: 1, size: 10 }
      const runsResult = await fetchWatchlistsQuery("runs", { jobId: job.id, ...params }, ({ signal }) =>
        fetchJobRuns(job.id, params, signal)
      )
      const activeRuns = (runsResult.items || []).filter(
        (run) => {
          const normalized = String(run.status || "").toLowerCase()
          return normalized === "running" || normalized === "pending" || normalized === "queued"
        }
      )
      if (activeRuns.length > 0) {
        warnings.push(
          t(
            "watchlists:jobs.deleteConfirmActiveRunsWarning",
            "This monitor has {{count}} active or pending runs. Deleting it will not cancel in-progress runs.",
            { count: activeRuns.length }
          )
        )
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return
      // Non-critical: proceed with delete confirmation without run info.
    }

    if (!isCurrentAccount()) return
    const outputPrefs = job.output_prefs as Record<string, unknown> | undefined
    const hasDelivery =
      outputPrefs &&
      (Array.isArray(outputPrefs.email_recipients) && (outputPrefs.email_recipients as unknown[]).length > 0 ||
        outputPrefs.chatbook_path)
    if (hasDelivery) {
      warnings.push(
        t(
          "watchlists:jobs.deleteConfirmDeliveryWarning",
          "This monitor has configured delivery settings (email, chatbook). Deleting it removes scheduled deliveries."
        )
      )
    }

    modal.confirm({
      rootClassName: "watchlists-portal",
      title: t("watchlists:jobs.deleteConfirm", "Delete this monitor?"),
      content: warnings.length > 0 ? (
        <div className="space-y-2">
          {warnings.map((warning, index) => (
            <p key={index} className="text-sm text-warn">
              {warning}
            </p>
          ))}
          <p className="text-sm text-text-muted">
            {t(
              "watchlists:jobs.deleteConfirmDescription",
              "You can undo this deletion for {{seconds}} seconds.",
              { seconds: JOB_DELETE_UNDO_WINDOW_SECONDS }
            )}
          </p>
        </div>
      ) : (
        <p className="text-sm text-text-muted">
          {t(
            "watchlists:jobs.deleteConfirmDescription",
            "You can undo this deletion for {{seconds}} seconds.",
            { seconds: JOB_DELETE_UNDO_WINDOW_SECONDS }
          )}
        </p>
      ),
      okText: t("common:delete", "Delete"),
      okButtonProps: { danger: true },
      cancelText: t("common:cancel", "Cancel"),
      onCancel: () => undefined,
      onOk: () => executeDelete(job.id)
    })
  }

  // Handle manual run trigger
  const handleTriggerRun = async (jobId: number) => {
    setTriggeringJobId(jobId)
    try {
      await triggerWatchlistRun(jobId)
      void invalidateWatchlists("jobs", "job-preview", "runs", "overview", "items", "outputs")
      message.success({
        content: (
          <span>
            {t("watchlists:jobs.runTriggered", "Run triggered")}{" "}
            <Button
              type="link"
              size="small"
              className="px-0"
              onClick={() => setActiveTab?.("runs")}
            >
              {t("watchlists:jobs.viewActivity", "View Activity")}
            </Button>
          </span>
        )
      })
    } catch (err) {
      console.error("Failed to trigger run:", err)
      message.error(t("watchlists:jobs.runError", "Failed to trigger run"))
    } finally {
      setTriggeringJobId(null)
    }
  }

  const startCloningJob = useCallback((jobId: number) => {
    if (cloningJobIdsRef.current.has(jobId)) {
      return false
    }
    const next = new Set(cloningJobIdsRef.current)
    next.add(jobId)
    cloningJobIdsRef.current = next
    setCloningJobIds(next)
    return true
  }, [])

  const finishCloningJob = useCallback((jobId: number) => {
    if (!cloningJobIdsRef.current.has(jobId)) {
      return
    }
    const next = new Set(cloningJobIdsRef.current)
    next.delete(jobId)
    cloningJobIdsRef.current = next
    setCloningJobIds(next)
  }, [])

  const handleCloneJob = async (job: WatchlistJob) => {
    if (!startCloningJob(job.id)) return
    try {
      await createWatchlistJob(buildClonedWatchlistJobPayload(job))
      message.success(
        t(
          "watchlists:jobs.cloneReview",
          "Paused copy created with the same scope, filters, schedule and output. Email recipients were cleared and email and Chatbook delivery are off. Review before enabling."
        )
      )
      void invalidateWatchlists("jobs", "overview")
    } catch (err) {
      console.error("Failed to clone job:", err)
      message.error(t("watchlists:jobs.cloneError", "Failed to clone monitor"))
    } finally {
      finishCloningJob(job.id)
    }
  }

  const needsJobDetail = jobFormOpen && jobFormEditId != null
  const editingJobQuery = useWatchlistsQuery(
    "jobs",
    { jobId: jobFormEditId },
    ({ signal }) => jobFormEditId == null ? Promise.resolve(null) : getWatchlistJob(jobFormEditId, signal),
    { enabled: needsJobDetail }
  )
  const editingJob = editingJobQuery.data ?? undefined
  const editLoadError = needsJobDetail && editingJobQuery.error
    ? mapWatchlistsError(editingJobQuery.error, {
        t,
        context: t("watchlists:jobs.title", "Monitors"),
        fallbackMessage: t("watchlists:jobs.fetchError", "Failed to load monitors")
      })
    : null

  // Table columns
  const allColumns: ColumnsType<WatchlistJob> = [
    {
      title: t("watchlists:jobs.columns.name", "Name"),
      dataIndex: "name",
      key: "name",
      ellipsis: true,
      render: (name: string, record) => (
        <div>
          <span className="inline-flex items-center gap-2">
            <span className="font-medium">{name}</span>
            {isAudioBriefingEnabled(record.output_prefs) && (
              <Badge variant="info" size="sm" data-testid={`job-audio-enabled-chip-${record.id}`}>
                {t("watchlists:jobs.audioEnabledChip", "Audio on")}
              </Badge>
            )}
          </span>
          {record.description && (
            <div className="text-xs text-text-muted truncate">
              {record.description}
            </div>
          )}
          {!showAdvancedColumns && (
            <div className="text-xs text-text-muted mt-1" data-testid={`job-compact-summary-${record.id}`}>
              {t("watchlists:jobs.compactSummary", "{{scope}} • {{filters}} filters", {
                scope: summarizeScopeCounts(record.scope, t),
                filters: summarizeFilters(record.job_filters?.filters, t).count
              })}
            </div>
          )}
          <div
            className="text-xs text-text-muted mt-1"
            data-testid={`job-output-linkage-${record.id}`}
          >
            {t("watchlists:jobs.outputLinkage.label", "Output linkage")}:{" "}
            {summarizeOutputLinkage(record.output_prefs, t)}
          </div>
        </div>
      )
    },
    {
      title: t("watchlists:jobs.columns.schedule", "Schedule"),
      dataIndex: "schedule_expr",
      key: "schedule_expr",
      width: 180,
      render: (schedule: string | null) => <CronDisplay expression={schedule} />
    },
    {
      title: t("watchlists:jobs.columns.scope", "Feeds"),
      key: "scope",
      width: 220,
      render: (_, record) => {
        const scopeSummary = summarizeScopeCounts(record.scope, t)
        const tooltipLines = buildScopeTooltipLines(
          record.scope,
          { sources: sourceNamesById, groups: groupNamesById },
          t
        )
        return (
          <Tooltip
            title={
              <div className="max-w-[340px]">
                {tooltipLines.map((line, index) => (
                  <div key={`${record.id}-scope-line-${index}`}>{line}</div>
                ))}
              </div>
            }
          >
            <span
              className="text-sm text-text-muted cursor-help"
              data-testid={`job-scope-summary-${record.id}`}
            >
              {scopeSummary}
            </span>
          </Tooltip>
        )
      }
    },
    {
      title: t("watchlists:jobs.columns.filters", "Filters"),
      key: "filters",
      width: 260,
      render: (_, record) => {
        const summary = summarizeFilters(record.job_filters?.filters, t)
        if (summary.count === 0) {
          return <span className="text-text-subtle">-</span>
        }

        return (
          <Tooltip
            title={
              <div className="max-w-[340px]">
                {summary.tooltipLines.map((line, index) => (
                  <div key={`${record.id}-filter-line-${index}`}>{line}</div>
                ))}
              </div>
            }
          >
            <div
              className="flex items-center gap-2"
              data-testid={`job-filters-summary-${record.id}`}
            >
              <Badge variant="secondary" size="sm">{summary.count}</Badge>
              <span className="text-sm text-text-muted truncate">
                {summary.preview}
              </span>
            </div>
          </Tooltip>
        )
      }
    },
    {
      title: t("watchlists:jobs.columns.lastRun", "Last Run"),
      dataIndex: "last_run_at",
      key: "last_run_at",
      width: 140,
      render: (date: string | null) =>
        date ? (
          <span className="text-sm text-text-muted">
            {formatRelativeTime(date, t)}
          </span>
        ) : (
          <span className="text-sm text-text-subtle">
            {t("watchlists:jobs.never", "Never")}
          </span>
        )
    },
    {
      title: t("watchlists:jobs.columns.nextRun", "Next Run"),
      dataIndex: "next_run_at",
      key: "next_run_at",
      width: 150,
      render: (date: string | null, record) => {
        if (!date) {
          return (
            <span className="text-sm text-text-subtle">
              {record.schedule_expr
                ? t("watchlists:jobs.pending", "Pending")
                : t("watchlists:jobs.notScheduled", "Not scheduled")}
            </span>
          )
        }

        return (
          <Tooltip title={new Date(date).toLocaleString()}>
            <span className="text-sm text-text-muted">
              {formatRelativeTime(date, t)}
            </span>
          </Tooltip>
        )
      }
    },
    {
      title: t("watchlists:jobs.columns.active", "Active"),
      dataIndex: "active",
      key: "active",
      width: 140,
      align: "center",
      render: (active: boolean, record) => (
        <span className="inline-flex items-center gap-2">
          <Switch
            checked={active}
            size="small"
            aria-label={t("watchlists:jobs.toggleActiveAria", "Toggle active for {{name}}", { name: record.name })}
            onChange={() => handleToggleActive(record)}
          />
          <span className="text-xs text-text-muted">
            {active
              ? t("common:enabled", "Enabled")
              : t("common:disabled", "Disabled")}
          </span>
        </span>
      )
    },
    {
      title: t("watchlists:jobs.columns.actions", "Actions"),
      key: "actions",
      width: 190,
      align: "center",
      render: (_, record) => {
        const runNowTooltip = record.active
          ? t("watchlists:jobs.runNow", "Run Now")
          : t("watchlists:jobs.runNowDisabledHint", "Activate this monitor to run it manually")
        const runNowAria = record.active
          ? t("watchlists:jobs.runNowAria", "Run {{name}} now", { name: record.name })
          : t("watchlists:jobs.runNowDisabledAria", "Activate {{name}} to run it manually", { name: record.name })
        return (
        <Space size="small">
          <Tooltip title={runNowTooltip}>
            <Button
              type="text"
              size="small"
              aria-label={runNowAria}
              icon={<Play className="h-4 w-4" />}
              onClick={() => handleTriggerRun(record.id)}
              loading={triggeringJobId === record.id}
              disabled={!record.active}
            />
          </Tooltip>
          <Tooltip title={t("watchlists:jobs.preview.button", "Preview")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:jobs.previewMonitorAria", "Preview {{name}}", { name: record.name })}
              icon={<Eye className="h-4 w-4" />}
              onClick={() => {
                setPreviewJobId(record.id)
              }}
            />
          </Tooltip>
          <Tooltip title={t("common:edit", "Edit")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:jobs.editMonitorAria", "Edit {{name}}", { name: record.name })}
              icon={<Edit2 className="h-4 w-4" />}
              onClick={() => openJobForm(record.id)}
            />
          </Tooltip>
          <Tooltip title={t("watchlists:jobs.clone", "Clone")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:jobs.cloneMonitorAria", "Clone {{name}}", { name: record.name })}
              icon={<Copy className="h-4 w-4" />}
              onClick={() => handleCloneJob(record)}
              loading={cloningJobIds.has(record.id)}
            />
          </Tooltip>
          <Tooltip title={t("common:delete", "Delete")}>
            <Button
              type="text"
              size="small"
              danger
              aria-label={t("watchlists:jobs.deleteMonitorAria", "Delete {{name}}", { name: record.name })}
              icon={<Trash2 className="h-4 w-4" />}
              onClick={() => requestDeleteConfirmation(record)}
            />
          </Tooltip>
        </Space>
      )}
    }
  ]
  const resolveColumnKey = (column: ColumnsType<WatchlistJob>[number]): string => {
    if (column.key != null) return String(column.key)
    if ("dataIndex" in column && column.dataIndex != null) {
      return Array.isArray(column.dataIndex)
        ? column.dataIndex.map((entry) => String(entry)).join(".")
        : String(column.dataIndex)
    }
    return ""
  }
  const defaultColumnKeys = new Set(["name", "schedule_expr", "active", "actions"])
  const columns = showAdvancedColumns
    ? allColumns
    : allColumns.filter((column) => defaultColumnKeys.has(resolveColumnKey(column)))

  const renderFilterSummary = (job: WatchlistJob) => {
    const summary = summarizeFilters(job.job_filters?.filters, t)
    if (summary.count === 0) {
      return (
        <span className="text-text-subtle" data-testid={`job-filters-summary-${job.id}`}>
          {t("watchlists:jobs.noFilters", "No filters")}
        </span>
      )
    }
    return (
      <div className="flex items-center gap-2" data-testid={`job-filters-summary-${job.id}`}>
        <Badge variant="secondary" size="sm">{summary.count}</Badge>
        <span className="min-w-0 truncate text-sm text-text-muted">{summary.preview}</span>
      </div>
    )
  }

  const renderJobsEmptyState = () => (
    <div className="space-y-2.5 py-6 text-center" data-testid="watchlists-jobs-empty">
      <p className="m-0 text-sm text-text-muted">
        {(sourceCatalog?.total ?? 0) === 0 && !jobsSearch.trim() && jobsStatusFilter === "all"
          ? t(
              "watchlists:jobs.emptyNoFeeds",
              "Add feeds to this Watchlist first, then create a monitor to check them on a schedule."
            )
          : jobsSearch.trim() || jobsStatusFilter !== "all"
            ? t("watchlists:jobs.emptyFiltered", "No monitors match your current filter.")
            : t("watchlists:jobs.empty", "No monitors yet. Create one to check feeds on a schedule.")}
      </p>
      <div className="flex flex-wrap items-center justify-center gap-2">
        {(sourceCatalog?.total ?? 0) === 0 && !jobsSearch.trim() && jobsStatusFilter === "all" && (
          <Button type="primary" size="small" onClick={() => setActiveTab("sources")}>
            {t("watchlists:jobs.emptyGoToFeeds", "Add feeds")}
          </Button>
        )}
        {!jobsSearch.trim() && jobsStatusFilter === "all" ? (
          <Button
            type={(sourceCatalog?.total ?? 0) === 0 ? "default" : "primary"}
            size="small"
            onClick={() => openJobForm()}
          >
            {t("watchlists:jobs.addJob", "Add Monitor")}
          </Button>
        ) : (
          <Button
            size="small"
            onClick={() => {
              setJobsSearch("")
              setJobsStatusFilter("all")
              setJobsPage(1)
            }}
          >
            {t("watchlists:jobs.clearFilters", "Clear filters")}
          </Button>
        )}
      </div>
    </div>
  )

  const renderConstrainedJobList = () => (
    <div className="space-y-3" data-testid="watchlists-jobs-constrained-list">
      {!jobsLoading && (!Array.isArray(jobs) || jobs.length === 0) ? (
        <div className="rounded-lg border border-border bg-surface p-3">
          {renderJobsEmptyState()}
        </div>
      ) : null}
      {(Array.isArray(jobs) ? jobs : []).map((job) => {
        const runNowAria = job.active
          ? t("watchlists:jobs.runNowAria", "Run {{name}} now", { name: job.name })
          : t("watchlists:jobs.runNowDisabledAria", "Activate {{name}} to run it manually", { name: job.name })
        return (
          <article
            key={job.id}
            className="rounded-lg border border-border bg-surface p-3"
            data-testid={`watchlists-job-card-${job.id}`}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium text-text">{job.name}</span>
                  {isAudioBriefingEnabled(job.output_prefs) && (
                    <Badge variant="info" size="sm" data-testid={`job-audio-enabled-chip-${job.id}`}>
                      {t("watchlists:jobs.audioEnabledChip", "Audio on")}
                    </Badge>
                  )}
                </div>
                {job.description ? (
                  <div className="text-xs text-text-muted">{job.description}</div>
                ) : null}
              </div>
              <span className="inline-flex shrink-0 items-center gap-2">
                <Switch
                  checked={job.active}
                  size="small"
                  aria-label={t("watchlists:jobs.toggleActiveAria", "Toggle active for {{name}}", { name: job.name })}
                  onChange={() => handleToggleActive(job)}
                />
                <span className="text-xs text-text-muted">
                  {job.active ? t("common:enabled", "Enabled") : t("common:disabled", "Disabled")}
                </span>
              </span>
            </div>

            <div className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:jobs.columns.schedule", "Schedule")}
                </div>
                <CronDisplay expression={job.schedule_expr} />
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:jobs.columns.scope", "Feeds")}
                </div>
                <span className="text-sm text-text-muted" data-testid={`job-scope-summary-${job.id}`}>
                  {summarizeScopeCounts(job.scope, t)}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:jobs.columns.filters", "Filters")}
                </div>
                {renderFilterSummary(job)}
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:jobs.outputLinkage.label", "Output linkage")}
                </div>
                <div className="text-sm text-text-muted" data-testid={`job-output-linkage-${job.id}`}>
                  {summarizeOutputLinkage(job.output_prefs, t)}
                </div>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:jobs.columns.lastRun", "Last run")}
                </div>
                <span className="text-sm text-text-muted">
                  {job.last_run_at ? formatRelativeTime(job.last_run_at, t) : t("watchlists:jobs.never", "Never")}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:jobs.columns.nextRun", "Next run")}
                </div>
                <span className="text-sm text-text-muted">
                  {job.next_run_at
                    ? formatRelativeTime(job.next_run_at, t)
                    : job.schedule_expr
                      ? t("watchlists:jobs.pending", "Pending")
                      : t("watchlists:jobs.notScheduled", "Not scheduled")}
                </span>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap justify-end gap-2">
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={runNowAria}
                icon={<Play className="h-4 w-4" />}
                onClick={() => handleTriggerRun(job.id)}
                loading={triggeringJobId === job.id}
                disabled={!job.active}
              />
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:jobs.previewMonitorAria", "Preview {{name}}", { name: job.name })}
                icon={<Eye className="h-4 w-4" />}
                onClick={() => {
                  setPreviewJobId(job.id)
                }}
              />
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:jobs.editMonitorAria", "Edit {{name}}", { name: job.name })}
                icon={<Edit2 className="h-4 w-4" />}
                onClick={() => openJobForm(job.id)}
              />
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:jobs.cloneMonitorAria", "Clone {{name}}", { name: job.name })}
                icon={<Copy className="h-4 w-4" />}
                onClick={() => handleCloneJob(job)}
                loading={cloningJobIds.has(job.id)}
              />
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                danger
                aria-label={t("watchlists:jobs.deleteMonitorAria", "Delete {{name}}", { name: job.name })}
                icon={<Trash2 className="h-4 w-4" />}
                onClick={() => requestDeleteConfirmation(job)}
              />
            </div>
          </article>
        )
      })}
      <div className="text-xs text-text-subtle">
        {t("watchlists:jobs.totalItems", "{{total}} monitors", { total: jobsTotal, count: jobsTotal })}
      </div>
      {jobsTotal > jobsPageSize && (
        <Pagination
          current={jobsPage}
          pageSize={jobsPageSize}
          total={jobsTotal}
          showSizeChanger
          showTotal={(total) => t("watchlists:jobs.totalItems", "{{total}} monitors", { total, count: total })}
          onChange={(page, pageSize) => {
            setJobsPage(page)
            if (pageSize !== jobsPageSize) {
              setJobsPageSize(pageSize)
            }
          }}
        />
      )}
    </div>
  )

  return (
    <div className="space-y-4">
      <AcademicMonitors watchlistId={selectedWatchlistId}
        editId={jobFormOpen ? editingJob?.scope?.academic_monitor_id : undefined} closeEdit={closeJobForm} />
      {/* Toolbar */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="text-sm text-text-muted">
            {t("watchlists:jobs.description", "Create monitors that automatically fetch and process updates from your feeds.")}
          </div>
          <a
            href="#/scheduled-tasks"
            onClick={(event) => {
              if (navigate) {
                event.preventDefault()
                navigate("/scheduled-tasks")
              }
            }}
            className="inline-flex items-center gap-1 text-xs text-text-muted hover:text-primary hover:underline"
            data-testid="watchlists-jobs-scheduled-tasks-link"
          >
            <span>{t("watchlists:jobs.allScheduledTasks", "All scheduled tasks")}</span>
            <ExternalLink className="h-3 w-3" aria-hidden />
          </a>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="small"
            type={showAdvancedColumns ? "default" : "dashed"}
            data-testid="watchlists-jobs-advanced-toggle"
            onClick={() => setShowAdvancedColumns((previous) => !previous)}
          >
            {showAdvancedColumns
              ? t("watchlists:jobs.hideAdvancedDetails", "Hide advanced details")
              : t("watchlists:jobs.showAdvancedDetails", "Show advanced details")}
          </Button>
          <Button
            icon={<RefreshCw className="h-4 w-4" />}
            onClick={() => void loadJobs()}
            loading={jobsLoading}
          >
            {t("common:refresh", "Refresh")}
          </Button>
          <Button
            type="primary"
            icon={<Plus className="h-4 w-4" />}
            onClick={() => openJobForm()}
          >
            {t("watchlists:jobs.addJob", "Add Monitor")}
          </Button>
        </div>
      </div>

      {/* Search & status filter bar */}
      <div className="flex flex-wrap items-center gap-2" data-testid="watchlists-jobs-filter-bar">
        <input
          type="search"
          value={jobsSearch}
          onChange={(event) => {
            setJobsSearch(event.target.value)
            setJobsPage(1)
          }}
          placeholder={t("watchlists:jobs.searchPlaceholder", "Search monitors...")}
          aria-label={t("watchlists:jobs.searchAria", "Search monitors")}
          data-testid="watchlists-jobs-search"
          className="h-8 w-60 max-w-full rounded-md border border-border bg-surface px-2.5 text-sm text-text placeholder:text-text-subtle focus-visible:border-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
        />
        <select
          value={jobsStatusFilter}
          onChange={(event) => {
            setJobsStatusFilter(event.target.value as "all" | "active" | "inactive")
            setJobsPage(1)
          }}
          aria-label={t("watchlists:jobs.statusFilterAria", "Filter monitors by status")}
          data-testid="watchlists-jobs-status-filter"
          className="h-8 rounded-md border border-border bg-surface px-2.5 text-sm text-text focus-visible:border-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
        >
          <option value="all">{t("watchlists:jobs.statusFilterAll", "All statuses")}</option>
          <option value="active">{t("watchlists:jobs.statusActive", "Active")}</option>
          <option value="inactive">{t("watchlists:jobs.statusInactive", "Inactive")}</option>
        </select>
        {((typeof sourceCatalog?.total === "number" &&
          sourceCatalog.total > (sourceCatalog.items?.length ?? 0)) ||
          (typeof groupCatalog?.total === "number" &&
            groupCatalog.total > (groupCatalog.items?.length ?? 0))) && (
          <span
            className="text-xs text-text-muted"
            data-testid="jobs-catalog-truncation-notice"
          >
            {typeof sourceCatalog?.total === "number" &&
            sourceCatalog.total > (sourceCatalog.items?.length ?? 0)
              ? t(
                  "watchlists:jobs.scopeCatalogTruncated",
                  "Showing {{shown}} of {{total}} feed labels.",
                  {
                    shown: sourceCatalog.items.length,
                    total: sourceCatalog.total
                  }
                )
              : t(
                  "watchlists:jobs.groupCatalogTruncated",
                  "Showing {{shown}} of {{total}} group labels.",
                  {
                    shown: groupCatalog?.items?.length ?? 0,
                    total: groupCatalog?.total ?? 0
                  }
                )}
          </span>
        )}
      </div>

      {jobsLoadError && (
        <Alert
          variant={jobsLoadError.severity === "error" ? "error" : "warning"}
          title={jobsLoadError.title}
          action={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void loadJobs(),
            loading: jobsLoading
          }}
        >
          {jobsLoadError.description}
        </Alert>
      )}

      {needsJobDetail && !editingJob && (
        <Alert
          variant={editLoadError ? (editLoadError.severity === "error" ? "error" : "warning") : "info"}
          title={editLoadError?.title ?? t("common:loading.title", "Loading…")}
          action={
            editLoadError
              ? {
                  label: t("watchlists:errors.retry", "Retry"),
                  onClick: () => void editingJobQuery.refetch(),
                  loading: editingJobQuery.isFetching
                }
              : undefined
          }
          secondaryAction={{
            label: t("common:cancel", "Cancel"),
            onClick: closeJobForm
          }}
        >
          {editLoadError?.description}
        </Alert>
      )}

      {isConstrained ? (
        renderConstrainedJobList()
      ) : (
        <Table
          dataSource={Array.isArray(jobs) ? jobs : []}
          columns={columns}
          rowKey="id"
          aria-label={t("watchlists:jobs.tableAria", "Monitors table")}
          loading={jobsLoading}
          pagination={{
            current: jobsPage,
            pageSize: jobsPageSize,
            total: jobsTotal,
            showSizeChanger: true,
            showTotal: (total) =>
              t("watchlists:jobs.totalItems", "{{total}} monitors", { total, count: total }),
            onChange: (page, pageSize) => {
              setJobsPage(page)
              if (pageSize !== jobsPageSize) {
                setJobsPageSize(pageSize)
              }
            }
          }}
          size="middle"
          scroll={{ x: showAdvancedColumns ? 1150 : 900 }}
          locale={{ emptyText: renderJobsEmptyState() }}
        />
      )}

      {/* Job Form Modal */}
      <JobFormModal
        open={jobFormOpen && (jobFormEditId == null || Boolean(editingJob && !editingJob.scope?.academic_monitor_id))}
        onClose={closeJobForm}
        initialValues={editingJob}
        watchlistId={selectedWatchlistId}
        onSuccess={() => {
          closeJobForm()
          void invalidateWatchlists("jobs", "job-preview", "overview")
        }}
      />

      <JobPreviewModal
        job={previewJob}
        open={previewJob !== null}
        onClose={() => setPreviewJobId(null)}
        sourceNamesById={sourceNamesById}
      />
    </div>
  )
}
